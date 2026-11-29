"""Independent physical checks, expected outputs, and PyTorch GPU timing."""

from __future__ import annotations

import multiprocessing
from pathlib import Path
import statistics
import tempfile
import time

from ..config import L2_BYTES
from .cases import child_watchdog, full_scale, inputs, compare, timing_counts, tolerance
from .expected import TSIM_SPLITS, commit_outputs, save_outputs
from .modal_h200_oracle import checked_job, run_one, torch_reference


def _independent_child(job, send):
    with send:
        send.send(checked_job(job))


def verify_reference(job):
    # The forkserver imports PyTorch without creating a CUDA context. Each
    # child then initializes its own CUDA context within the standard watchdog.
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["torch", "experiments.inkling2_rl.env.modal_h200_oracle"])
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_independent_child, args=(job, send))
    start = time.monotonic()
    watchdog = child_watchdog(job["task"])
    with receive, send:
        try:
            process.start()
        except OSError:
            return run_one(job)
        send.close()
        try:
            if receive.poll(max(0, watchdog - (time.monotonic() - start))):
                row = receive.recv()
            else:
                process.kill()
                row = {"status": "timeout", "error": f"CUDA child exceeded {watchdog}s watchdog"}
        except EOFError:
            row = {"status": "infra_error", "error": "CUDA baseline child exited without a receipt"}
        finally:
            process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
    return {**row, "active_s": time.monotonic() - start, "ima_crash": row.get("ima_crash", 0)}


def time_torch(task, bank_key):
    import torch

    bank = inputs(task, task["dims"], 0, bank_key)
    args = [torch.from_numpy(bank[b["name"]]).cuda() for b in task["buffers"] if b["name"] != "out"]
    args.append(task["dims"])
    reference = torch_reference(task)
    flush = torch.empty(L2_BYTES, dtype=torch.uint8, device="cuda")
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    def timed(fn):
        flush.zero_()
        begin.record()
        result = fn(*args)
        end.record()
        end.synchronize()
        return result, 1000 * begin.elapsed_time(end)

    def measure(fn):
        probe = 0
        if full_scale(task):
            fn(*args)
            torch.cuda.synchronize()
            _, probe = timed(fn)
        warmups, launches = timing_counts(task, probe)
        for _ in range(warmups):
            fn(*args)
        torch.cuda.synchronize()
        times = []
        for _ in range(launches):
            result, us = timed(fn)
            times.append(us)
        return result.cpu().contiguous().numpy(), statistics.median(times)

    with torch.inference_mode():
        eager, eager_us = measure(reference)
        row = {"eager_us": eager_us, "torch_compile_us": None}
        for fullgraph in (True, False):
            try:
                # Independent operators and shapes share a warm container. A
                # prior operator's Dynamo guard limit must not make this one
                # fall back to running eagerly.
                torch._dynamo.reset()
                generated, compile_us = measure(torch.compile(reference, fullgraph=fullgraph))
                validation = compare(generated, eager, tolerance(task, task["dims"]))
                row.update(fullgraph=fullgraph, compiled_correctness=validation)
                if validation["passed"]:
                    row["torch_compile_us"] = compile_us
                    return row
            except Exception as exc:
                row.update(fullgraph=fullgraph, torch_error=f"{type(exc).__name__}: {str(exc)[:350]}")
    return row


def evaluate_batch(jobs):
    start = time.monotonic()
    rows = []
    wrote_outputs = False
    for job in jobs:
        task = job["task"]
        with tempfile.TemporaryDirectory() as directory:
            independent = {**job, "independent": True}
            if task["split"] in TSIM_SPLITS:
                independent["expected_staging"] = directory
            row = verify_reference(independent)
            if row["status"] == "ok" and "expected_staging" in independent:
                row["expected_sha256"] = save_outputs(Path(directory), job)
                wrote_outputs = True
        if row["status"] == "ok" and task["split"] in {"tier_a", "tier_b", "tier_c"}:
            try:
                row.update(time_torch(task, job["bank_key"]))
            except Exception as exc:
                row["torch_error"] = f"{type(exc).__name__}: {str(exc)[:350]}"
        rows.append(row)
    if wrote_outputs:
        commit_outputs()
    return {"rows": rows, "active_s": time.monotonic() - start}
