"""Subprocess-isolated physical H200 timing through the CUDA Driver API."""

from __future__ import annotations

import base64
from contextlib import ExitStack
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

from ..config import L2_BYTES, POISON, TIMING_CV_LIMIT
from .cases import buffer_shapes, cases, child_watchdog, compare, full_scale, inputs, timing_counts, tolerance
from .expected import load_output, refresh_volume
from .contract import layout

P = ct.c_void_p
U = ct.c_uint
I = ct.c_int
D = ct.c_uint64
Z = ct.c_size_t
PP = ct.POINTER(P)


class CUDAError(RuntimeError):
    def __init__(self, code, operation):
        self.code = code
        super().__init__(f"CUDA driver error {code} in {operation}")


class Driver:
    def __init__(self):
        self.lib = ct.CDLL("libcuda.so.1")
        signature = {
            "cuInit": [U], "cuDeviceGet": [ct.POINTER(I), I],
            "cuDeviceGetName": [P, I, I], "cuDevicePrimaryCtxRetain": [PP, I],
            "cuCtxSetCurrent": [P], "cuCtxSynchronize": [],
            "cuMemAlloc_v2": [ct.POINTER(D), Z], "cuMemFree_v2": [D],
            "cuMemcpyHtoD_v2": [D, P, Z], "cuMemcpyDtoH_v2": [P, D, Z],
            "cuMemsetD32_v2": [D, U, Z],
            "cuMemsetD32Async": [D, U, Z, P],
            "cuModuleLoad": [PP, ct.c_char_p], "cuModuleUnload": [P],
            "cuModuleGetFunction": [PP, P, ct.c_char_p], "cuFuncSetAttribute": [P, I, I],
            "cuLaunchKernel": [P, U, U, U, U, U, U, U, P, PP, P],
            "cuEventCreate": [PP, U], "cuEventRecord": [P, P],
            "cuEventSynchronize": [P], "cuEventElapsedTime": [ct.POINTER(ct.c_float), P, P],
            "cuEventDestroy_v2": [P], "cuStreamCreate": [PP, U], "cuStreamDestroy_v2": [P],
        }
        for name, args in signature.items():
            entry = getattr(self.lib, name)
            entry.argtypes = args
            entry.restype = I
        dev = I()
        self.call("cuInit", 0)
        self.call("cuDeviceGet", ct.byref(dev), 0)
        dev_name = ct.create_string_buffer(256)
        self.call("cuDeviceGetName", dev_name, len(dev_name), dev)
        self.device_name = dev_name.value.decode()
        if "H200" not in self.device_name:
            raise RuntimeError(f"unexpected GPU model {self.device_name}")
        ctx = P()
        self.call("cuDevicePrimaryCtxRetain", ct.byref(ctx), dev)
        self.call("cuCtxSetCurrent", ctx)

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            raise CUDAError(code, name)

    def allocate(self, stack, size):
        pointer = D()
        self.call("cuMemAlloc_v2", ct.byref(pointer), size)
        stack.callback(self.lib.cuMemFree_v2, pointer)
        return pointer

    def handle(self, stack, create, destroy, *args):
        handle = P()
        self.call(create, ct.byref(handle), *args)
        stack.callback(getattr(self.lib, destroy), handle)
        return handle

    def load(self, stack, cubin, directory, name):
        data = base64.b64decode(cubin["cubin"], validate=True)
        if hashlib.sha256(data).hexdigest() != cubin["sha256"]:
            raise ValueError("cubin SHA-256 mismatch")
        path = Path(directory, name + ".cubin")
        path.write_bytes(data)
        module = self.handle(stack, "cuModuleLoad", "cuModuleUnload", os.fsencode(path))
        function = P()
        self.call("cuModuleGetFunction", ct.byref(function), module, b"kernel_entry")
        return function

    def copy_in(self, pointer, tensor):
        self.call("cuMemcpyHtoD_v2", pointer, tensor.ctypes.data, tensor.nbytes)

    def copy_out(self, pointer, shape):
        result = np.empty(shape, dtype="<f4")
        self.call("cuMemcpyDtoH_v2", result.ctypes.data, pointer, result.nbytes)
        return result


def torch_reference(task):
    import torch
    import torch.nn.functional as F

    # Only the frozen, local reference is executed here. Candidate text gets
    # compiled in a different CPU container and goes through the CUDA driver.
    scope = {"torch": torch, "F": F}
    exec(compile(task["forward"], f"<reference:{task['id']}>", "exec"), scope)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return scope["reference"]


def evaluate_child(job):
    driver = Driver()
    task = job["task"]
    candidate = job["candidate"]
    reference = job["reference"]
    timings = []
    checks = []
    independent = job.get("independent", False)
    precomputed = job.get("expected_sha256")
    expected_staging = job.get("expected_staging")
    if independent:
        import torch
        tensor_reference = torch_reference(task)
    with ExitStack() as stack, tempfile.TemporaryDirectory() as directory:
        f_candidate = driver.load(stack, candidate["binary"], directory, "candidate")
        f_reference = (None if independent or precomputed else
                       driver.load(stack, reference["binary"], directory, "reference"))
        stream = driver.handle(stack, "cuStreamCreate", "cuStreamDestroy_v2", 0)
        l2 = driver.allocate(stack, L2_BYTES)
        begin = driver.handle(stack, "cuEventCreate", "cuEventDestroy_v2", 0)
        end = driver.handle(stack, "cuEventCreate", "cuEventDestroy_v2", 0)
        for case, dims, seed in cases(task):
            with ExitStack() as allocations:
                bank = inputs(task, dims, seed, job["bank_key"])
                precise_reference = independent and (job.get("independent_fp64", False) or (
                    task["id"] == "kb1-016/tier_b" and dims["K"] >= 2048))
                if independent:
                    reference_dtype = torch.float64 if precise_reference else torch.float32
                    tensor_args = [torch.from_numpy(bank[b["name"]]).to(device="cuda", dtype=reference_dtype)
                                   for b in task["buffers"] if b["name"] != "out"]
                    with torch.inference_mode():
                        expected = tensor_reference(*tensor_args, dims).to(dtype=torch.float32).cpu().contiguous().numpy()
                    del tensor_args
                shapes = buffer_shapes(task, dims)
                ptrs = {n: driver.allocate(allocations, math.prod(shape) * 4)
                        for n, shape in shapes.items()}
                for name, tensor in bank.items():
                    driver.copy_in(ptrs[name], tensor)
                output_count = math.prod(shapes["out"])
                holders = [ptrs[b["name"]] for b in task["buffers"]]
                holders.extend(I(dims[n]) for n in task["dim_order"])
                argv = (P * len(holders))(*(ct.addressof(h) for h in holders))

                def run(func, spec, *, timed=False):
                    grid, block, smem = layout(spec, dims)
                    if smem > 48 * 1024:
                        driver.call("cuFuncSetAttribute", func, 8, smem)
                    driver.call("cuMemsetD32Async", ptrs["out"], POISON, output_count, stream)
                    if timed:
                        driver.call("cuMemsetD32Async", l2, 0, L2_BYTES // 4, stream)
                        driver.call("cuEventRecord", begin, stream)
                    driver.call("cuLaunchKernel", func, *grid, *block, smem, stream, argv, None)
                    if timed:
                        driver.call("cuEventRecord", end, stream)
                    driver.call("cuCtxSynchronize")
                    if timed:
                        ms = ct.c_float()
                        driver.call("cuEventSynchronize", end)
                        driver.call("cuEventElapsedTime", ct.byref(ms), begin, end)
                        timings.append(float(ms.value) * 1000)

                if not independent:
                    if precomputed:
                        expected = np.frombuffer(load_output(job, case, dims), dtype="<f4").reshape(shapes["out"])
                    else:
                        run(f_reference, reference["launch"])
                        expected = driver.copy_out(ptrs["out"], shapes["out"])
                run(f_candidate, candidate["launch"])
                observed = driver.copy_out(ptrs["out"], shapes["out"])
                check = compare(observed, expected, tolerance(task, dims))
                if precise_reference:
                    check["independent_accumulation"] = "fp64"
                check["inputs_unchanged"] = all(
                    np.array_equal(tensor, driver.copy_out(ptrs[name], tensor.shape))
                    for name, tensor in bank.items()
                )
                check["passed"] &= check["inputs_unchanged"]
                checks.append({"case": case, **check})
                if not check["passed"]:
                    return {"status": "numerical_mismatch", "checks": checks, "error": check}
                if expected_staging:
                    np.ascontiguousarray(expected, dtype="<f4").tofile(Path(expected_staging, f"{case}.f32"))
                if seed == 0:
                    probe_us = None
                    if full_scale(task):
                        run(f_candidate, candidate["launch"], timed=True)
                        probe_us = timings.pop()
                    warmups, launches = timing_counts(task, probe_us or 0)
                    for _ in range(warmups):
                        run(f_candidate, candidate["launch"])
                    for _ in range(launches):
                        run(f_candidate, candidate["launch"], timed=True)
                    timed_check = compare(driver.copy_out(ptrs["out"], shapes["out"]), expected,
                                          tolerance(task, dims))
                    if not timed_check["passed"]:
                        checks.append({"case": "timed_replay", **timed_check})
                        return {"status": "numerical_mismatch", "checks": checks, "error": timed_check}
    cv = statistics.pstdev(timings) / statistics.mean(timings)
    return {"status": "ok", "latency_us": statistics.median(timings), "timing_cv": cv,
            "timing_cv_flagged": cv > TIMING_CV_LIMIT, "checks": checks, "gpu": driver.device_name,
            "probe_us": probe_us, "warmups": warmups, "timed_launches": launches}


def run_one(job):
    start = time.monotonic()
    command = [sys.executable, "-m", "experiments.inkling2_rl.env.modal_h200_oracle"]
    watchdog = child_watchdog(job["task"])
    try:
        proc = subprocess.run(command, input=json.dumps(job), capture_output=True, text=True,
                              timeout=watchdog)
        if proc.returncode:
            result = {"status": "infra_error", "error": f"CUDA child exit {proc.returncode}", "ima_crash": 1}
        else:
            result = json.loads(proc.stdout)
    except subprocess.TimeoutExpired:
        result = {"status": "timeout", "error": f"CUDA child exceeded {watchdog}s watchdog"}
    except json.JSONDecodeError:
        result = {"status": "infra_error", "error": "CUDA child returned invalid JSON"}
    return {**result, "active_s": time.monotonic() - start, "ima_crash": result.get("ima_crash", 0)}


def evaluate_batch(jobs):
    start = time.monotonic()
    refresh_volume(jobs)
    rows = [run_one(job) for job in jobs]
    return {"rows": rows, "active_s": time.monotonic() - start, "ima_crash": sum(r["ima_crash"] for r in rows)}


def checked_job(job):
    try:
        return evaluate_child(job)
    except CUDAError as exc:
        return {"status": "runtime_error", "error": str(exc), "ima_crash": int(exc.code in (700, 716))}
    except (ValueError, RuntimeError, OSError) as exc:
        return {"status": "infra_error", "error": str(exc)[:500]}


if __name__ == "__main__":
    print(json.dumps(checked_job(json.load(sys.stdin)), allow_nan=False))
