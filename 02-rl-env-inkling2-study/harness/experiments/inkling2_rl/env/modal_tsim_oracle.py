"""Resident TSim worker with a content-addressed blob cache."""

from __future__ import annotations

import atexit
import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Lock
import time
from urllib.error import URLError
from uuid import uuid4

from integrations.python_sdk.tsim_client import TSimClient

from ..config import POISON
from .cases import buffer_shapes, cases, inputs
from .contract import layout
from .expected import TSIM_SPLITS, load_output, refresh_volume

SERVER = None
PRIMARY_CASE_TIMEOUT_S = 30.0
SECONDARY_CASE_TIMEOUT_S = 20.0
CANDIDATE_DEADLINE_S = 75.0
BATCH_DEADLINE_S = 110.0


class BlobCache:
    def __init__(self):
        self.lock = Lock()
        self.refs = {}

    def upload(self, client, data):
        digest = sha256(data).hexdigest()
        with self.lock:
            if digest not in self.refs:
                ref = client.ensure_blob_bytes(data)["ref"]
                if ref != f"sha256:{digest}":
                    raise RuntimeError("unexpected TSim blob receipt")
                self.refs[digest] = ref
            return self.refs[digest]


def start_api():
    state = tempfile.TemporaryDirectory()
    root = Path(state.name)
    config = {
        **os.environ, "TSIM_HOST": "127.0.0.1", "TSIM_BLOB_DIR": str(root / "blobs"),
        "TSIM_AUTH_FILE": str(root / "auth.json"), "TSIM_REQUIRE_AUTH": "false",
        "TSIM_DEMAND_LOG": str(root / "demand.jsonl"), "TSIM_MAX_CONCURRENT_EVALS": "4",
        "TSIM_BLOB_RAM_CACHE_MB": "256",
    }
    with (root / "server.log").open("wb") as log:
        proc = subprocess.Popen(["tsim-api"], env=config, stdout=log, stderr=log)
    atexit.register(state.cleanup)
    atexit.register(proc.terminate)
    client = TSimClient(transport="http", timeout=2)
    start = time.monotonic()
    while time.monotonic() - start < 15:
        if proc.poll() is not None:
            raise RuntimeError("tsim-api exited before readiness")
        try:
            return client, client.readyz(authenticated=False), root, BlobCache(), proc
        except (URLError, TimeoutError):
            time.sleep(0.1)
    proc.terminate()
    raise RuntimeError("tsim-api readiness timeout")


def evaluate_one(client, job, cache=None, *, idle_executor=None, output_loader=None,
                 hosted=False):
    start = time.monotonic()
    deadline = start + min(CANDIDATE_DEADLINE_S, job.get("deadline_s", CANDIDATE_DEADLINE_S))
    task = job["task"]
    checks = []
    primary = None
    refusals = []
    cache = cache or BlobCache()
    output_loader = output_loader or load_output

    def result(status, **kw):
        return {"status": status, "checks": checks, "active_s": time.monotonic() - start,
                "refusals": refusals, **kw}

    if task["split"] not in TSIM_SPLITS:
        return result("skipped_h200_only")
    try:
        candidate = job["candidate"]
        data = base64.b64decode(candidate["binary"]["cubin"], validate=True)
        if sha256(data).hexdigest() != candidate["binary"]["sha256"]:
            raise ValueError("cubin SHA-256 mismatch")
        artifact = {"format": "cubin", "blob_ref": cache.upload(client, data), "entry": "kernel_entry",
                    "toolchain": {"compiler": "nvcc", "version": "12.9", "flags": ["-O3", "-arch=sm_90a"]}}

        def run_case(case, api):
            case_id, dims, seed = case
            expected = output_loader(job, case_id, dims)
            data = inputs(task, dims, seed, job["bank_key"])
            shapes = buffer_shapes(task, dims)
            buffers = {
                n: {"dtype": "fp32", "shape": list(shapes[n]), "access": "rw" if n == "out" else "ro",
                    "blob_ref": cache.upload(api, POISON.to_bytes(4, "little") * (len(expected) // 4)
                                             if n == "out" else data[n].tobytes())}
                for n in shapes
            }
            expected_ref = cache.upload(api, expected)
            grid, block, smem = layout(candidate["launch"], dims)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("TSim candidate deadline")
            case_cap = PRIMARY_CASE_TIMEOUT_S if seed == 0 else SECONDARY_CASE_TIMEOUT_S
            case_timeout = min(case_cap, remaining)
            if isinstance(api, TSimClient):
                api.timeout = case_timeout
            req = {
                "job_id": uuid4().hex, "target": "nvidia/h200_sxm", "artifact": artifact,
                "buffers": buffers, "cases": [{"case_id": case_id, "launches": [{
                    "grid": grid, "block": block, "shared_mem_bytes": smem,
                    "args": [f"buf:{b['name']}" for b in task["buffers"]]
                    + [{"i64": dims[n]} for n in task["dim_order"]],
                }]}],
                "protocol": {"mode": "verify_and_time", "cache_state": "cold_l2", "replay_count": 1},
                "verification": {"comparator": "allclose", "atol": 1e-4, "rtol": 1e-4,
                                 "return_output_refs": False, "expected_outputs": {"out": expected_ref}},
                "diagnostics": {"level": "instruction_hotspots" if seed == 0 and job.get("stalls") else "none",
                                "top_k": 3},
                "limits": {"timeout_ms": max(1, int(case_timeout * 1000))},
            }
            then = time.monotonic()
            response = api.evaluate(req, retries=1)
            row = (response.get("cases") or [response])[0]
            return case_id, seed, req["job_id"], row, row.get("status", response.get("status")), time.monotonic() - then

        def consume(receipt):
            nonlocal primary
            case_id, seed, request_id, row, status, wall_s = receipt
            check = row.get("correctness") or {}
            checks.append({"case": case_id, **check})
            if status != "ok":
                if status == "refused":
                    refusals.append({"job_id": request_id, "case_id": case_id, **(row.get("refusal") or {})})
                allowed = {"refused", "runtime_error", "timeout", "numerical_mismatch", "compile_error"}
                label = status if status in allowed else "infra_error"
                return label, row.get("refusal") or row.get("error_message") or row.get("error") or check
            if not check.get("passed", False):
                return "numerical_mismatch", check
            if seed == 0:
                primary = {**row["timing"], "cold_eval_s": wall_s,
                           "summary_counters": row.get("diagnostics")}

        first, *rest = cases(task)
        failure = consume(run_case(first, client))
        if failure:
            return result(failure[0], error=failure[1])

        if idle_executor is not None:
            # A one-candidate worker can use its remaining cores for the three
            # correctness cases. Four-candidate batches use one core per sample.
            futures = [idle_executor.submit(run_case, case, TSimClient(client.url, transport="http", timeout=SECONDARY_CASE_TIMEOUT_S))
                       for case in rest]
            secondary = (future.result() for future in futures)
        else:
            secondary = (run_case(case, client) for case in rest)
        for receipt in secondary:
            failed = consume(receipt)
            if failure is None:
                failure = failed
            if failure is not None and idle_executor is None:
                break
        if failure:
            return result(failure[0], error=failure[1])
        if not primary or not primary.get("latency_us"):
            return result("infra_error", error="TSim receipt omitted calibrated latency")
        return result("ok", timing_cv=0.0, **primary)
    except (TimeoutError, URLError) as exc:
        timeout = isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError)
        return result("timeout" if timeout and not hosted else "infra_error",
                      error=f"TSim transport {type(exc).__name__}", http_status=getattr(exc, "code", None))
    except (KeyError, ValueError, RuntimeError, OSError) as exc:
        return result("infra_error", error=f"TSim protocol: {str(exc)[:500]}")


def evaluate_batch(jobs):
    global SERVER
    start = time.monotonic()
    refresh_volume(jobs)
    if SERVER is None or SERVER[-1].poll() is not None:
        SERVER = start_api()
    client, ready, root, cache, _ = SERVER
    demand_path = root / "demand.jsonl"
    before = demand_path.stat().st_size if demand_path.exists() else 0
    deadline = start + BATCH_DEADLINE_S

    def evaluate(job, idle_executor=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {"status": "timeout", "error": "TSim batch deadline",
                    "checks": [], "active_s": 0.0, "refusals": []}
        bounded = {**job, "deadline_s": min(remaining, job.get("deadline_s", CANDIDATE_DEADLINE_S))}
        return evaluate_one(TSimClient(client.url, transport="http", timeout=PRIMARY_CASE_TIMEOUT_S),
                            bounded, cache, idle_executor=idle_executor)

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [evaluate(jobs[0], pool)] if len(jobs) == 1 else list(pool.map(evaluate, jobs))
    demand = []
    if demand_path.exists():
        with demand_path.open() as file:
            file.seek(before)
            demand = [json.loads(line) for line in file]
    return {"rows": rows, "active_s": time.monotonic() - start, "readyz": ready, "demand": demand}
