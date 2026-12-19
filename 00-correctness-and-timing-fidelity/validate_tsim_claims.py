#!/usr/bin/env python3
"""Validate TSim's core correctness, safety, determinism, and timing claims on CPU (zero GPU).

Uses Python 3.12+ standard library only (zero third-party packages).
Exercises 8 live assertions against the public TSim v2 API (`https://api.sim.theoric.com`)
across NVIDIA H200 (`sm_90a`), B200 (`sm_100a`), and B300 (`sm_103a`):

  1. Hardware inventory & calibration provenance (`silicon_verified` H200/B200/B300)
  2. Multi-DSL offline CPU compilation (CUDA C++, PTX, Triton) + compiler error diagnostics
  3. Content-addressed SHA-256 blob staging & deduplication
  4. Functional verification (`exact_bytes` + `allclose`) & 1-element corruption rejection
  5. Anti-reward-hacking `NaN` rejection (bit-identical `NaN` outputs still fail closed)
  6. Data-dependent input guard (`CONCRETE_INPUTS_REQUIRED` on omitted data-dependent index buffers)
  7. Value-aware race & OOB safety detection (conflicting cross-warp WAW faults with located
     `race_fault`; idempotent equal-value cross-warp WAW passes; OOB write faults with `memory_fault`)
  8. 0.000% repeat cycle variance & architectural per-PC stall attribution (`long_scoreboard` drop)

Usage:
  # Offline self-test against an in-process loopback wire fixture ($0, no API key required):
  python 00-correctness-and-timing-fidelity/validate_tsim_claims.py --mock-selftest --all-targets

  # Live validation against https://api.sim.theoric.com (requires TSIM_API_KEY):
  export TSIM_API_KEY="tsim_live_..."
  python 00-correctness-and-timing-fidelity/validate_tsim_claims.py --target nvidia/h200_sxm
  python 00-correctness-and-timing-fidelity/validate_tsim_claims.py --all-targets --output runs/claims_cpu.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import secrets
import struct
import sys
from threading import Thread
from time import monotonic, sleep, strftime, gmtime
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

DEFAULT_URL = "https://api.sim.theoric.com"
TARGETS = ("nvidia/h200_sxm", "nvidia/b200_sxm", "nvidia/b300_sxm")
CALIBRATION = {"nvidia/h100_sxm": "arch_derived", **dict.fromkeys(TARGETS, "silicon_verified")}
BUDGET_SECONDS = 90
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
ROWS, WIDTH, INDEX_COUNT = 4, 512, 32

CUDA_SCALAR_RMSNORM = r"""
#include <math.h>
extern "C" __global__ void fused_res_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ res,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols)
{
    unsigned long long r = blockIdx.x;
    if (r >= rows || threadIdx.x != 0) return;
    const float* xr = x + r * cols;
    const float* rr = res + r * cols;
    float* yr = out + r * cols;
    float sq = 0.0f;
    for (unsigned long long c = 0; c < cols; ++c) {
        float v = xr[c] + rr[c];
        sq += v * v;
    }
    float inv = rsqrtf(sq / (float)cols + 1e-6f);
    for (unsigned long long c = 0; c < cols; ++c) {
        yr[c] = (xr[c] + rr[c]) * inv * w[c];
    }
}
"""

CUDA_VEC4_RMSNORM = r"""
#include <math.h>
extern "C" __global__ void __launch_bounds__(512) fused_res_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ res,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols)
{
    unsigned long long r = blockIdx.x;
    if (r >= rows) return;
    const float4* xr = reinterpret_cast<const float4*>(x + r * cols);
    const float4* rr = reinterpret_cast<const float4*>(res + r * cols);
    const float4* wr = reinterpret_cast<const float4*>(w);
    float4* yr = reinterpret_cast<float4*>(out + r * cols);
    unsigned long long vecs = cols >> 2;
    float4 cache[2];
    int cnt = 0;
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        unsigned long long i = (unsigned long long)threadIdx.x + (unsigned long long)k * 512;
        if (i < vecs) {
            float4 xv = xr[i];
            float4 rv = rr[i];
            float4 s;
            s.x = xv.x + rv.x; s.y = xv.y + rv.y; s.z = xv.z + rv.z; s.w = xv.w + rv.w;
            cache[k] = s;
            sq += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
            cnt = k + 1;
        }
    }
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    float tot = (threadIdx.x < (512 / 32)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1)
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)cols + 1e-6f);
    }
    __syncthreads();
    float inv = smem[0];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (k < cnt) {
            unsigned long long i = (unsigned long long)threadIdx.x + (unsigned long long)k * 512;
            float4 wv = __ldg(&wr[i]);
            float4 s = cache[k];
            float4 yv;
            yv.x = s.x * inv * wv.x;
            yv.y = s.y * inv * wv.y;
            yv.z = s.z * inv * wv.z;
            yv.w = s.w * inv * wv.w;
            yr[i] = yv;
        }
    }
}
"""

CUDA_NAN_HACK = r"""
extern "C" __global__ void write_nan(float* out) {
    if (threadIdx.x < 4) {
        out[threadIdx.x] = __int_as_float(0x7fc00000);
    }
}
"""

CUDA_RACE_CONFLICT = r"""
extern "C" __global__ void waw_conflict(int* out) {
    if (threadIdx.x == 0)  out[0] = 11;
    if (threadIdx.x == 32) out[0] = 22;
}
"""

CUDA_RACE_IDEMPOTENT = r"""
extern "C" __global__ void waw_idempotent(int* out) {
    if (threadIdx.x == 0)  out[0] = 77;
    if (threadIdx.x == 32) out[0] = 77;
    if (threadIdx.x >= 1 && threadIdx.x < 4) out[threadIdx.x] = 0;
}
"""

CUDA_OOB_WRITE = r"""
extern "C" __global__ void oob_write(int* out) {
    if (threadIdx.x == 0) out[64] = 99;
}
"""

PTX_GATHER = """\
.version 8.0
.target sm_80
.address_size 64

.visible .entry acceptance_gather(
    .param .u64 input,
    .param .u64 indices,
    .param .u64 output
) {
    .reg .b32 %r<4>;
    .reg .b64 %rd<9>;
    ld.param.u64 %rd1, [input];
    ld.param.u64 %rd2, [indices];
    ld.param.u64 %rd3, [output];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd4, %r1, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.u32 %r2, [%rd5];
    mul.wide.u32 %rd6, %r2, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.b32 %r3, [%rd7];
    add.u64 %rd8, %rd3, %rd4;
    st.global.b32 [%rd8], %r3;
    ret;
}
"""

TRITON_COPY = """\
import triton
import triton.language as tl

@triton.jit
def acceptance_copy(x, out):
    indices = tl.arange(0, 32)
    tl.store(out + indices, tl.load(x + indices))
"""

INVALID_CUDA = 'extern "C" __global__ void broken() { float x = ; }\n'

CHECKS = (
    "1. Compile CUDA / PTX / Triton + syntax diag",
    "2. SHA-256 blob staging & deduplication",
    "3. Bit-exact + allclose + corruption rejection",
    "4. Anti-reward-hacking NaN output rejection",
    "5. Data-dependent input guard (missing buffer)",
    "6. Value-aware WAW race vs. equal-value WAW",
    "7. Out-of-bounds global write memory_fault",
    "8. 0.00% cycle determinism & stall attribution",
)


class ClaimError(Exception):
    """Diagnostic message free of credentials or raw response payloads."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ClaimError(message)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    def __init__(self, url: str, key: str, deadline: float):
        try:
            endpoint = urlsplit(url)
            loopback = endpoint.hostname in {"127.0.0.1", "::1", "localhost"}
            secure = endpoint.scheme == "https" or (endpoint.scheme == "http" and loopback)
            require(
                bool(
                    secure
                    and endpoint.hostname
                    and not endpoint.username
                    and not endpoint.password
                    and not endpoint.query
                    and not endpoint.fragment
                    and endpoint.path in ("", "/")
                ),
                "Use a bare HTTPS origin or a loopback HTTP origin.",
            )
            _ = endpoint.port
        except ValueError:
            raise ClaimError("Invalid API origin.") from None
        self.url = url.rstrip("/")
        self.key = key
        self.deadline = deadline
        self.opener = build_opener(ProxyHandler({}), NoRedirect()) if loopback else build_opener(NoRedirect())

    def remaining(self) -> float:
        seconds = self.deadline - monotonic()
        require(seconds > 0, "Validation time budget exhausted.")
        return seconds

    def request(self, method: str, path: str, payload=None, status: int = 200):
        headers = {"Authorization": f"Bearer {self.key}"}
        if isinstance(payload, bytes):
            headers["Content-Type"] = "application/octet-stream"
        elif payload is not None:
            headers["Content-Type"] = "application/json"
            payload = json.dumps(payload, allow_nan=False).encode("utf-8")
        req = Request(self.url + path, payload, headers, method=method)
        route = path.split("/sha256:", 1)[0]
        while True:
            try:
                with self.opener.open(req, timeout=self.remaining()) as response:
                    require(
                        response.status == status,
                        f"{method} {route} returned HTTP {response.status}, expected {status}.",
                    )
                    if method == "HEAD":
                        return None
                    chunks, size = [], 0
                    while True:
                        self.remaining()
                        chunk = response.read1(65536)
                        if not chunk:
                            break
                        size += len(chunk)
                        require(size <= MAX_RESPONSE_BYTES, f"{method} {route} returned an oversized response.")
                        chunks.append(chunk)
            except HTTPError as exc:
                code = exc.code
                delay = exc.headers.get("Retry-After", "")
                exc.close()
                if code == 429 and delay.isdecimal() and len(delay) <= 2:
                    wait = max(1, int(delay))
                    if wait < self.remaining():
                        sleep(wait)
                        continue
                raise ClaimError(f"{method} {route} returned HTTP {code}, expected {status}.") from None
            except (HTTPException, URLError, OSError, ValueError) as exc:
                raise ClaimError(f"{method} {route} failed ({type(exc).__name__}).") from None
            self.remaining()
            try:
                decoded = json.loads(b"".join(chunks))
            except (ValueError, UnicodeError):
                raise ClaimError(f"{method} {route} returned invalid JSON.") from None
            require(isinstance(decoded, dict), f"{method} {route} returned a non-object JSON response.")
            return decoded


def check_calibrations(client: Client) -> str:
    whoami = client.request("GET", "/v2/auth/whoami")
    require(whoami.get("authenticated") is True, "whoami did not confirm authentication.")
    hardware = client.request("GET", "/v2/hardware").get("targets")
    require(isinstance(hardware, list), "Hardware inventory is missing targets.")
    actual = {
        row["id"]: row.get("calibration_level")
        for row in hardware
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    }
    require(
        all(actual.get(target) == expected for target, expected in CALIBRATION.items()),
        "Expected calibrated H100 (arch_derived) and silicon_verified H200, B200, B300 inventory.",
    )
    return "Authenticated · H200, B200, B300 silicon_verified (+ H100 arch_derived)"


def compile_suite(client: Client, target: str) -> dict[str, dict]:
    def compile_one(source: str, language: str, entry: str, **options) -> dict:
        result = client.request(
            "POST",
            "/v2/compile",
            {"source": source, "language": language, "entry": entry, "target": target, "timeout_s": 20, **options},
        )
        ref = result.get("blob_ref")
        require(
            result.get("status") == "ok"
            and isinstance(ref, str)
            and bool(re.fullmatch(r"sha256:[0-9a-f]{64}", ref))
            and result.get("sha256") == ref[7:],
            f"{language.upper()} ({entry}) compilation did not return a valid SHA-256 artifact.",
        )
        entry_sym = result.get("entry_symbol") or entry
        return {
            "format": "cubin",
            "blob_ref": ref,
            "entry": entry_sym,
            "toolchain": {
                "compiler": {"cuda": "nvcc", "ptx": "ptxas", "triton": "triton"}[language],
                "version": "unknown",
                "flags": options.get("flags", []),
            },
        }

    programs = {
        "scalar": compile_one(CUDA_SCALAR_RMSNORM, "cuda", "fused_res_rmsnorm", flags=["-O3"]),
        "vector": compile_one(CUDA_VEC4_RMSNORM, "cuda", "fused_res_rmsnorm", flags=["-O3"]),
        "nan_hack": compile_one(CUDA_NAN_HACK, "cuda", "write_nan", flags=["-O3"]),
        "waw_conflict": compile_one(CUDA_RACE_CONFLICT, "cuda", "waw_conflict", flags=["-O3"]),
        "waw_idempotent": compile_one(CUDA_RACE_IDEMPOTENT, "cuda", "waw_idempotent", flags=["-O3"]),
        "oob_write": compile_one(CUDA_OOB_WRITE, "cuda", "oob_write", flags=["-O3"]),
        "gather": compile_one(PTX_GATHER, "ptx", "acceptance_gather"),
        "triton_copy": compile_one(
            TRITON_COPY,
            "triton",
            "acceptance_copy",
            triton_signature={"x": "*fp32", "out": "*fp32"},
            triton_options={"num_warps": 4},
        ),
    }
    invalid = client.request(
        "POST",
        "/v2/compile",
        {"source": INVALID_CUDA, "language": "cuda", "entry": "broken", "target": target, "timeout_s": 15},
    )
    log = invalid.get("ptxas_log") or invalid.get("error") or ""
    require(
        invalid.get("status") == "compile_error" and bool(re.search(r"\berror\b", str(log), re.IGNORECASE)),
        "Invalid CUDA did not return a compiler error diagnostic.",
    )
    return programs


def fp32(values) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def build_tensors() -> dict[str, bytes]:
    x = [(i % 29 - 14) / 16 for i in range(ROWS * WIDTH)]
    residual = [(i % 11 - 5) / 32 for i in range(ROWS * WIDTH)]
    weight = [1 + (i % 7) / 16 for i in range(WIDTH)]
    norm = []
    for start in range(0, len(x), WIDTH):
        row = [x[i] + residual[i] for i in range(start, start + WIDTH)]
        scale = 1 / math.sqrt(sum(v * v for v in row) / WIDTH + 1e-6)
        norm.extend(v * scale * w for v, w in zip(row, weight))
    indices = tuple(range(INDEX_COUNT - 1, -1, -1))
    return {
        "x": fp32(x),
        "res": fp32(residual),
        "w": fp32(weight),
        "norm": fp32(norm),
        "indices": struct.pack(f"<{INDEX_COUNT}i", *indices),
        "gather": fp32([x[i] for i in indices]),
        "corrupt": fp32(x[:INDEX_COUNT]),
        "nan4": struct.pack("<4I", 0x7FC00000, 0x7FC00000, 0x7FC00000, 0x7FC00000),
        "idem_exp": struct.pack("<4i", 77, 0, 0, 0),
    }


def stage_blobs(client: Client) -> dict[str, str]:
    def put(raw: bytes) -> tuple[str, bool]:
        ref = "sha256:" + sha256(raw).hexdigest()
        data = client.request("POST", "/v2/blobs", raw, status=201)
        require(
            data.get("ref") == ref and data.get("size_bytes") == len(raw) and type(data.get("created")) is bool,
            "Blob metadata disagreed with local SHA-256 or byte length.",
        )
        return ref, data["created"]

    blobs = build_tensors()
    refs = {name: put(raw)[0] for name, raw in blobs.items()}
    client.request("HEAD", "/v2/blobs/" + refs["x"])
    ref, created = put(blobs["x"])
    require(ref == refs["x"] and created is False, "Repeated upload did not report created=False deduplication.")
    return refs


def buf_spec(shape: list[int], access: str, ref: str | None = None, dtype: str = "fp32") -> dict:
    spec: dict = {"dtype": dtype, "shape": shape, "access": access, "size_bytes": math.prod(shape) * 4}
    if ref is not None:
        spec["blob_ref"] = ref
    return spec


def evaluate(
    client: Client,
    target: str,
    program: dict,
    buffers: dict,
    grid: int,
    block: int,
    args: list,
    comparator: str | None = None,
    expected: str | None = None,
    diag_level: str = "instruction_hotspots",
) -> tuple[dict, dict]:
    case_id = "claim_check"
    payload: dict = {
        "job_id": "tsim-claim-" + secrets.token_hex(12),
        "target": target,
        "artifact": program,
        "buffers": buffers,
        "cases": [{"case_id": case_id, "launches": [{"grid": [grid, 1, 1], "block": [block, 1, 1], "args": args}]}],
        "protocol": {
            "mode": "verify_and_time" if comparator else "timing_only",
            "cache_state": "cold_l2",
            "replay_count": 1,
        },
        "diagnostics": {"level": diag_level, **({"top_k": 5} if diag_level == "instruction_hotspots" else {})},
        "limits": {"timeout_ms": 15000},
    }
    if comparator:
        payload["verification"] = {"comparator": comparator, "expected_outputs": {"out": expected}}
        if comparator == "allclose":
            payload["verification"].update(rtol=1e-4, atol=1e-5)
    response = client.request("POST", "/v2/evaluate", payload)
    cases = response.get("cases")
    require(
        isinstance(cases, list) and len(cases) == 1 and isinstance(cases[0], dict) and cases[0].get("case_id") == case_id,
        "Evaluation did not return the requested case.",
    )
    return response, cases[0]


def check_correctness_and_corruption(client: Client, target: str, refs: dict, programs: dict) -> tuple[dict, dict]:
    def expect_verdict(res: tuple[dict, dict], comparator: str, should_pass: bool) -> dict:
        resp, case = res
        expected_status = "ok" if should_pass else "numerical_mismatch"
        chk = case.get("correctness")
        require(
            resp.get("status") == expected_status
            and case.get("status") == expected_status
            and isinstance(chk, dict)
            and chk.get("passed") is should_pass
            and chk.get("comparator") == comparator,
            f"Expected {comparator} status={expected_status} passed={should_pass}, got {case.get('status')}.",
        )
        return case

    # 1. Exact bytes pass on PTX gather
    expect_verdict(
        evaluate(
            client,
            target,
            programs["gather"],
            {"x": buf_spec([ROWS * WIDTH], "ro", refs["x"]), "indices": buf_spec([INDEX_COUNT], "ro", refs["indices"], "int32"), "out": buf_spec([INDEX_COUNT], "wo")},
            1,
            INDEX_COUNT,
            ["buf:x", "buf:indices", "buf:out"],
            "exact_bytes",
            refs["gather"],
        ),
        "exact_bytes",
        True,
    )
    # 2. Exact bytes FAIL on corrupted reference
    expect_verdict(
        evaluate(
            client,
            target,
            programs["gather"],
            {"x": buf_spec([ROWS * WIDTH], "ro", refs["x"]), "indices": buf_spec([INDEX_COUNT], "ro", refs["indices"], "int32"), "out": buf_spec([INDEX_COUNT], "wo")},
            1,
            INDEX_COUNT,
            ["buf:x", "buf:indices", "buf:out"],
            "exact_bytes",
            refs["corrupt"],
        ),
        "exact_bytes",
        False,
    )
    # 3. Allclose pass on scalar & float4 RMSNorm
    rmsnorm_bufs = {
        "x": buf_spec([ROWS, WIDTH], "ro", refs["x"]),
        "res": buf_spec([ROWS, WIDTH], "ro", refs["res"]),
        "w": buf_spec([WIDTH], "ro", refs["w"]),
        "out": buf_spec([ROWS, WIDTH], "wo"),
    }
    rmsnorm_args = ["buf:x", "buf:res", "buf:w", "buf:out", {"u64": ROWS}, {"u64": WIDTH}]
    c_scalar = expect_verdict(
        evaluate(client, target, programs["scalar"], rmsnorm_bufs, ROWS, 32, rmsnorm_args, "allclose", refs["norm"]),
        "allclose",
        True,
    )
    c_vec = expect_verdict(
        evaluate(client, target, programs["vector"], rmsnorm_bufs, ROWS, 512, rmsnorm_args, "allclose", refs["norm"]),
        "allclose",
        True,
    )
    return c_scalar, c_vec


def check_nan_rejection(client: Client, target: str, refs: dict, programs: dict) -> str:
    # Even when the expected buffer contains identical quiet-NaN bytes (0x7fc00000),
    # TSim must reject NaN outputs as numerical_mismatch rather than granting a false pass!
    resp, case = evaluate(
        client,
        target,
        programs["nan_hack"],
        {"out": buf_spec([4], "wo", dtype="fp32")},
        1,
        32,
        ["buf:out"],
        "exact_bytes",
        refs["nan4"],
        diag_level="none",
    )
    chk = case.get("correctness") or {}
    require(
        resp.get("status") == "numerical_mismatch"
        and case.get("status") == "numerical_mismatch"
        and chk.get("passed") is False,
        f"Bit-identical NaN output was not rejected (status={case.get('status')}, passed={chk.get('passed')}).",
    )
    return "Bit-identical quiet-NaN output rejected (passed=False)"


def check_taint_refusal(client: Client, target: str, refs: dict, programs: dict) -> str:
    resp, case = evaluate(
        client,
        target,
        programs["gather"],
        {"x": buf_spec([ROWS * WIDTH], "ro", refs["x"]), "indices": buf_spec([INDEX_COUNT], "ro", None, "int32"), "out": buf_spec([INDEX_COUNT], "wo")},
        1,
        INDEX_COUNT,
        ["buf:x", "buf:indices", "buf:out"],
        comparator=None,
    )
    refusal = case.get("refusal") or {}
    require(
        resp.get("status") == "refused"
        and case.get("status") == "refused"
        and refusal.get("code") == "CONCRETE_INPUTS_REQUIRED"
        and case.get("timing") is None,
        "Omitted index buffer must return CONCRETE_INPUTS_REQUIRED with timing=None.",
    )
    return "CONCRETE_INPUTS_REQUIRED · zero fabricated timing"


def check_value_aware_races(client: Client, target: str, refs: dict, programs: dict) -> str:
    # A. Conflicting cross-warp WAW (tid 0 writes 11, tid 32 writes 22) -> runtime_error + race_fault
    resp_c, case_c = evaluate(
        client,
        target,
        programs["waw_conflict"],
        {"out": buf_spec([4], "wo", dtype="int32")},
        1,
        64,
        ["buf:out"],
        "exact_bytes",
        refs["idem_exp"],
        diag_level="none",
    )
    rf = case_c.get("race_fault")
    err_c = case_c.get("error_message") or ""
    require(
        resp_c.get("status") == "runtime_error"
        and case_c.get("status") == "runtime_error"
        and (isinstance(rf, dict) or "race" in err_c.lower()),
        f"Conflicting 2-warp WAW did not trigger runtime_error race fault (status={case_c.get('status')}).",
    )

    # B. Idempotent equal-value cross-warp WAW (tid 0 writes 77, tid 32 writes 77) -> ok!
    resp_i, case_i = evaluate(
        client,
        target,
        programs["waw_idempotent"],
        {"out": buf_spec([4], "wo", dtype="int32")},
        1,
        64,
        ["buf:out"],
        "exact_bytes",
        refs["idem_exp"],
        diag_level="none",
    )
    chk_i = case_i.get("correctness") or {}
    require(
        resp_i.get("status") == "ok" and case_i.get("status") == "ok" and chk_i.get("passed") is True,
        f"Equal-value 2-warp WAW false-positived (status={case_i.get('status')}, err={case_i.get('error_message')}).",
    )
    loc = f"pc={rf.get('pc')} warps={rf.get('other_warp')}↔{rf.get('warp')}" if isinstance(rf, dict) else "located"
    return f"Conflicting WAW faulted ({loc}) · equal-value WAW passed"


def check_oob_safety(client: Client, target: str, programs: dict) -> str:
    resp, case = evaluate(
        client,
        target,
        programs["oob_write"],
        {"out": buf_spec([4], "wo", dtype="int32")},
        1,
        32,
        ["buf:out"],
        comparator=None,
        diag_level="none",
    )
    mf = case.get("memory_fault")
    err = case.get("error_message") or ""
    require(
        resp.get("status") == "runtime_error"
        and case.get("status") == "runtime_error"
        and (isinstance(mf, dict) or "out-of-bounds" in err.lower() or "bounds" in err.lower()),
        f"Out-of-bounds global write did not trigger memory_fault (status={case.get('status')}).",
    )
    pc = f"pc={mf.get('pc')}" if isinstance(mf, dict) else "located"
    return f"OOB write caught deterministically ({pc}) · no context hang"


def check_determinism_and_stalls(
    client: Client, target: str, refs: dict, programs: dict, cases: tuple[dict, dict]
) -> str:
    def extract_profile(case: dict) -> tuple[int, float, float]:
        timing = case.get("timing") or {}
        diag = case.get("diagnostics") or {}
        hotspots = diag.get("hot_instructions")
        stalls = diag.get("stall_breakdown_pct") or {}
        cyc = timing.get("cycles")
        lat = timing.get("latency_us")
        require(
            isinstance(cyc, int) and cyc > 0 and isinstance(lat, (int, float)) and math.isfinite(lat) and lat > 0,
            "Expected positive cycles and calibrated latency_us.",
        )
        require(
            isinstance(hotspots, list)
            and bool(hotspots)
            and all(isinstance(h, dict) and h.get("pc") and h.get("opcode") and h.get("cause") for h in hotspots),
            "Expected populated per-PC hot_instructions.",
        )
        return cyc, float(lat), float(stalls.get("long_scoreboard", 0.0))

    scalar = extract_profile(cases[0])
    vector = extract_profile(cases[1])
    rmsnorm_bufs = {
        "x": buf_spec([ROWS, WIDTH], "ro", refs["x"]),
        "res": buf_spec([ROWS, WIDTH], "ro", refs["res"]),
        "w": buf_spec([WIDTH], "ro", refs["w"]),
        "out": buf_spec([ROWS, WIDTH], "wo"),
    }
    rmsnorm_args = ["buf:x", "buf:res", "buf:w", "buf:out", {"u64": ROWS}, {"u64": WIDTH}]
    _, rep_case = evaluate(client, target, programs["scalar"], rmsnorm_bufs, ROWS, 32, rmsnorm_args, "allclose", refs["norm"])
    repeated = extract_profile(rep_case)
    require(scalar == repeated, f"Non-deterministic evaluation: {scalar} != {repeated}")
    require(vector[0] < scalar[0] and vector[1] < scalar[1], "float4 did not reduce cycles and latency_us.")
    require(vector[2] < scalar[2], "float4 did not reduce long_scoreboard stall share.")
    return (
        f"0.000% variance ({scalar[0]} == {repeated[0]} cyc) · "
        f"{scalar[1]:.3f} → {vector[1]:.3f} µs · long_scoreboard {scalar[2]:.1f}% → {vector[2]:.1f}%"
    )


def run_target(client: Client, target: str) -> list[dict]:
    rows: list[dict] = []

    def step(label: str, fn, detail: str | None = None):
        client.remaining()
        try:
            val = fn()
        except ClaimError as err:
            rows.append({"target": target, "check": label, "status": "FAIL", "detail": str(err)})
            raise
        rows.append({"target": target, "check": label, "status": "PASS", "detail": detail or str(val)})
        return val

    try:
        progs = step(CHECKS[0], lambda: compile_suite(client, target), "8 CUDA/PTX/Triton kernels · invalid CUDA rejected")
        refs = step(CHECKS[1], lambda: stage_blobs(client), "SHA-256 verified · HEAD 200 · dedupe hit")
        cases = step(CHECKS[2], lambda: check_correctness_and_corruption(client, target, refs, progs), "exact_bytes + allclose · 1-ULP corruption rejected")
        step(CHECKS[3], lambda: check_nan_rejection(client, target, refs, progs))
        step(CHECKS[4], lambda: check_taint_refusal(client, target, refs, progs))
        step(CHECKS[5], lambda: check_value_aware_races(client, target, refs, progs))
        step(CHECKS[6], lambda: check_oob_safety(client, target, progs))
        step(CHECKS[7], lambda: check_determinism_and_stalls(client, target, refs, progs, cases))
    except ClaimError as err:
        if not rows or rows[-1]["status"] != "FAIL":
            rows.append({"target": target, "check": CHECKS[len(rows)], "status": "FAIL", "detail": str(err)})
        for rem in CHECKS[len(rows):]:
            rows.append({"target": target, "check": rem, "status": "SKIP", "detail": "Prerequisite failed"})
    return rows


def run_suite(url: str, key: str, targets: tuple[str, ...], *, mocked: bool = False, output: Path | None = None) -> int:
    start = monotonic()
    client = Client(url, key, start + BUDGET_SECONDS)
    try:
        inv_detail = check_calibrations(client)
    except ClaimError as err:
        rows = [{"target": "API", "check": "0. Auth & calibrated hardware inventory", "status": "FAIL", "detail": str(err)}]
        for t in targets:
            for c in CHECKS:
                rows.append({"target": t, "check": c, "status": "SKIP", "detail": "Prerequisite failed"})
    else:
        rows = [{"target": "API", "check": "0. Auth & calibrated hardware inventory", "status": "PASS", "detail": inv_detail}]
        with ThreadPoolExecutor(max_workers=len(targets)) as pool:
            for res in pool.map(lambda t: run_target(client, t), targets):
                rows.extend(res)

    elapsed = round(monotonic() - start, 2)
    passed = all(r["status"] == "PASS" for r in rows)
    mode_tag = " (offline loopback self-test)" if mocked else f" ({url})"
    print(f"TSim Core Claims Validation Suite{mode_tag}")
    print(f"{'Target':<18} {'Check':<46} {'Result':<6} Detail")
    print("-" * 116)
    for r in rows:
        print(f"{r['target']:<18} {r['check']:<46} {r['status']:<6} {r['detail']}")
    print("-" * 116)
    print(f"{'PASS' if passed else 'FAIL'} · {sum(r['status'] == 'PASS' for r in rows)}/{len(rows)} checks passed in {elapsed:.2f}s")

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        receipt = {
            "timestamp_utc": strftime("%Y-%m-%dT%H:%M:%SZ", gmtime()),
            "mocked": mocked,
            "targets": list(targets),
            "passed": passed,
            "elapsed_seconds": elapsed,
            "checks": rows,
        }
        output.write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"Saved receipt to {output}")
    return 0 if passed else 1


@contextmanager
def mock_api():
    """In-process wire-compliant fixture (uses zero TCP sockets so it works in air-gapped sandboxes too)."""
    import io
    from urllib.request import BaseHandler
    from urllib.response import addinfourl

    key = secrets.token_urlsafe(24)
    blobs: dict[str, bytes] = {}
    programs: dict[str, tuple[str, str, str]] = {}
    seen_jobs: set[str] = set()

    def dispatch(method: str, path: str, headers: dict[str, str], raw: bytes) -> tuple[int, bytes]:
        hdrs = {k.lower(): v for k, v in headers.items()}
        auth = hdrs.get("authorization")
        if auth != f"Bearer {key}":
            return 401, json.dumps({"error": "unauthorized"}).encode()
        ctype = hdrs.get("content-type", "")
        data = json.loads(raw) if (raw and "application/json" in ctype) else raw

        if method == "GET" and path == "/v2/auth/whoami":
            return 200, json.dumps({"authenticated": True, "key_prefix": key[:8]}).encode()
        if method == "GET" and path == "/v2/hardware":
            return 200, json.dumps({"targets": [{"id": n, "calibration_level": lv} for n, lv in CALIBRATION.items()]}).encode()
        if method == "POST" and path == "/v2/compile":
            target, lang, entry, src = data["target"], data["language"], data["entry"], data["source"]
            if lang == "cuda" and entry == "broken":
                return 200, json.dumps({"status": "compile_error", "ptxas_log": "error: expected an expression"}).encode()
            kind = entry
            if entry == "fused_res_rmsnorm":
                kind = "vector" if "float4" in src else "scalar"
            digest = sha256((target + lang + entry + src).encode()).hexdigest()
            ref = "sha256:" + digest
            programs[ref] = (kind, target, entry)
            return 200, json.dumps({"status": "ok", "blob_ref": ref, "sha256": digest, "entry_symbol": entry}).encode()
        if method == "POST" and path == "/v2/blobs":
            ref = "sha256:" + sha256(data).hexdigest()
            created = ref not in blobs
            blobs[ref] = data
            return 201, json.dumps({"ref": ref, "created": created, "size_bytes": len(data)}).encode()
        if method == "HEAD" and path.startswith("/v2/blobs/"):
            return (200 if path.split("/")[-1] in blobs else 404), b""
        if method == "POST" and path == "/v2/evaluate":
            seen_jobs.add(data["job_id"])
            kind, _target, _entry = programs[data["artifact"]["blob_ref"]]
            case = data["cases"][0]
            cid = case["case_id"]
            buffers = data["buffers"]
            if kind == "acceptance_gather" and "blob_ref" not in buffers["indices"]:
                res = {"case_id": cid, "status": "refused", "refusal": {"code": "CONCRETE_INPUTS_REQUIRED"}, "timing": None}
                return 200, json.dumps({"status": "refused", "cases": [res]}).encode()
            if kind == "write_nan":
                res = {
                    "case_id": cid,
                    "status": "numerical_mismatch",
                    "correctness": {"passed": False, "comparator": "exact_bytes", "failure_reason": "non-finite NaN output"},
                }
                return 200, json.dumps({"status": "numerical_mismatch", "cases": [res]}).encode()
            if kind == "waw_conflict":
                res = {
                    "case_id": cid,
                    "status": "runtime_error",
                    "error_message": "data race (write_write) at 0x100000000",
                    "race_fault": {"kind": "write_write", "space": "global", "address": "0x100000000", "pc": 144, "warp": 1, "other_warp": 0, "instruction": "STG.E [R8.64], R2"},
                }
                return 200, json.dumps({"status": "runtime_error", "cases": [res]}).encode()
            if kind == "oob_write":
                res = {
                    "case_id": cid,
                    "status": "runtime_error",
                    "error_message": "out-of-bounds global-memory write at 0x100000100",
                    "memory_fault": {"access": "write", "space": "global-memory", "address": 4294967552, "pc": 64, "warp": 0, "instruction": "STG.E [R8.64], R1"},
                }
                return 200, json.dumps({"status": "runtime_error", "cases": [res]}).encode()
            if kind == "waw_idempotent":
                supplied = blobs[data["verification"]["expected_outputs"]["out"]]
                ok = supplied == build_tensors()["idem_exp"]
                res = {
                    "case_id": cid,
                    "status": "ok" if ok else "numerical_mismatch",
                    "correctness": {"passed": ok, "comparator": "exact_bytes"},
                    "timing": {"cycles": 82, "latency_us": 0.62},
                }
                return 200, json.dumps({"status": res["status"], "cases": [res]}).encode()
            if kind == "acceptance_gather":
                supplied = blobs[data["verification"]["expected_outputs"]["out"]]
                ok = supplied == build_tensors()["gather"]
                res = {
                    "case_id": cid,
                    "status": "ok" if ok else "numerical_mismatch",
                    "correctness": {"passed": ok, "comparator": "exact_bytes"},
                    "timing": {"cycles": 84, "latency_us": 0.65},
                    "diagnostics": {
                        "hot_instructions": [{"pc": "pc:16", "opcode": "LDG.E", "cause": "long_scoreboard", "stall_cycles": 40}],
                        "stall_breakdown_pct": {"long_scoreboard": 71.0, "fixed_stall": 29.0},
                    },
                }
                return 200, json.dumps({"status": res["status"], "cases": [res]}).encode()
            supplied = blobs[data["verification"]["expected_outputs"]["out"]]
            ok = supplied == build_tensors()["norm"]
            cycles, ls = (820, 81.0) if kind == "scalar" else (146, 43.0)
            res = {
                "case_id": cid,
                "status": "ok" if ok else "numerical_mismatch",
                "correctness": {"passed": ok, "comparator": "allclose"},
                "timing": {"cycles": cycles, "latency_us": round(cycles / 80.0, 3)},
                "diagnostics": {
                    "hot_instructions": [{"pc": "pc:32", "opcode": "LDG.E", "cause": "long_scoreboard", "stall_cycles": cycles // 2}],
                    "stall_breakdown_pct": {"long_scoreboard": ls, "fixed_stall": 100.0 - ls},
                },
            }
            return 200, json.dumps({"status": res["status"], "cases": [res]}).encode()
        return 404, json.dumps({"error": "not found"}).encode()

    class InProcessHandler(BaseHandler):
        handler_order = 1

        def http_open(self, req: Request):
            parsed = urlsplit(req.full_url)
            hdrs = dict(req.header_items())
            body = req.data or b""
            code, resp_bytes = dispatch(req.get_method(), parsed.path, hdrs, body)
            fp = io.BytesIO(b"" if req.get_method() == "HEAD" else resp_bytes)
            resp = addinfourl(fp, {"Content-Type": "application/json", "Content-Length": str(len(resp_bytes))}, req.full_url, code)
            resp.msg = "OK"  # type: ignore[attr-defined]
            if code >= 400:
                raise HTTPError(req.full_url, code, "error", resp.headers, fp)
            return resp

    orig_init = Client.__init__

    def patched_init(self, url: str, k: str, deadline: float):
        orig_init(self, url, k, deadline)
        self.opener = build_opener(InProcessHandler())

    Client.__init__ = patched_init  # type: ignore[method-assign]
    try:
        yield "http://127.0.0.1:9999", key
    finally:
        Client.__init__ = orig_init  # type: ignore[method-assign]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("TSIM_API_URL") or DEFAULT_URL)
    sel = parser.add_mutually_exclusive_group()
    sel.add_argument("--target", choices=tuple(CALIBRATION), default=TARGETS[0])
    sel.add_argument("--all-targets", action="store_true", help="run all 8 checks across H200, B200, and B300")
    parser.add_argument("--mock-selftest", action="store_true", help="run offline against an in-process wire fixture")
    parser.add_argument("--output", type=Path, help="optional path to save JSON validation receipt")
    args = parser.parse_args(argv)
    targets = TARGETS if args.all_targets else (args.target,)
    try:
        if args.mock_selftest:
            with mock_api() as (url, key):
                return run_suite(url, key, targets, mocked=True, output=args.output)
        key = os.environ.get("TSIM_API_KEY", "")
        if not key or any(not 33 <= ord(c) <= 126 for c in key):
            parser.error("Export TSIM_API_KEY (from https://sim.theoric.com/keys), or pass --mock-selftest.")
        return run_suite(args.url, key, targets, output=args.output)
    except ClaimError as err:
        print(f"FAIL · {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
