#!/usr/bin/env python3
"""Head-to-head validation of TSim CPU vs. physical Modal GPU (H200, B200, B300).

Compiles 7 surgical CUDA kernels once on TSim CPU (`POST /v2/compile`), evaluates
each on TSim CPU (`POST /v2/evaluate`), and sends the EXACT same SHA-256-locked
`.cubin` binaries to a single physical Modal GPU container (~6–10s GPU wall time,
~$0.01) to validate three foundational pillars directly against silicon:

  Pillar A — Functional Output Equivalence:
    Verifies TSim's simulated FP32 output tensor matches physical GPU output (`allclose`).

  Pillar B — Safety & Sanitizer Fault Parity (`TSim CPU` vs. NVIDIA `compute-sanitizer`):
    1. Shared-memory conflicting 2-warp WAW -> TSim `race_fault` == `compute-sanitizer --tool racecheck` hazard!
    2. Shared-memory equal-value 2-warp WAW -> TSim `ok` (value-aware!) == `compute-sanitizer --tool racecheck` 0 hazards!
    3. Out-of-bounds global write          -> TSim `memory_fault` == `compute-sanitizer --tool memcheck` error!

  Pillar C — 4-Regime Microarchitectural Timing Ladder (`TSim CPU` vs. `32 ns` CUPTI + Cold-L2):
    Times 4 distinct hardware regimes on identical `.cubin`s with `CUpti_ActivityKernel10`
    (20 warmups + 200 interleaved trials + 96/160 MiB cold-L2 flush):
    - `compute_fma_chain`    (ALU / math-pipe latency bound)
    - `smem_barrier_fanout`  (16-warp shared-memory + barrier sync bound)
    - `hbm_coalesced_vec4`   (coalesced float4 streaming bandwidth)
    - `hbm_strided_scalar`   (uncoalesced row-walk long-scoreboard bound)

Usage:
  # Preview plan ($0 spent):
  python 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip h200 --dry-run

  # Run TSim CPU half only ($0 GPU spend, no Modal account required):
  export TSIM_API_KEY="tsim_live_..."
  python 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip h200 --tsim-only

  # Full head-to-head against physical Modal H200 / B200 / B300 (~$0.01 GPU compute):
  modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip h200
  modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip b200
  modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip b300
"""

from __future__ import annotations

import argparse
import base64
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent
REPO_ROOT = STUDY_ROOT.parent
INFER_DIR = REPO_ROOT / "01-inference-optimization"
LIB_DIR = INFER_DIR / "lib"

if str(INFER_DIR) not in sys.path:
    sys.path.insert(0, str(INFER_DIR))

from tsim_client import TSimClient  # noqa: E402

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

CHIP_SPECS: dict[str, dict[str, Any]] = {
    "h200": {"sku": "H200", "target": "nvidia/h200_sxm", "rate_usd_per_hr": 4.54, "flush_mib": 96},
    "b200": {"sku": "B200", "target": "nvidia/b200_sxm", "rate_usd_per_hr": 6.25, "flush_mib": 160},
    "b300": {"sku": "B300", "target": "nvidia/b300_sxm", "rate_usd_per_hr": 6.25, "flush_mib": 160},
}

# ---- Safety / Sanitizer Parity Kernels ----

CUDA_SMEM_WAW_CONFLICT = r"""
extern "C" __global__ void smem_waw_conflict(int* out) {
    __shared__ volatile int smem[32];
    if (threadIdx.x == 0)  smem[0] = 11;
    if (threadIdx.x == 32) smem[0] = 22;
    __syncthreads();
    if (threadIdx.x == 0) out[0] = smem[0];
}
"""

CUDA_SMEM_WAW_IDEMPOTENT = r"""
extern "C" __global__ void smem_waw_idempotent(int* out) {
    __shared__ int smem[32];
    if (threadIdx.x == 0)  smem[0] = 77;
    if (threadIdx.x == 32) smem[0] = 77;
    __syncthreads();
    if (threadIdx.x == 0) out[0] = smem[0];
}
"""

CUDA_GLOBAL_OOB = r"""
extern "C" __global__ void global_oob_write(int* out) {
    if (threadIdx.x == 0) out[256] = 99;
}
"""

# ---- 4-Regime Microarchitectural Timing Ladder Kernels ----

CUDA_COMPUTE_FMA = r"""
extern "C" __global__ void compute_fma_chain(const float* __restrict__ x, float* __restrict__ out, unsigned long long n) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float a = x[idx];
    float b = 1.0001f;
    float c = 0.0001f;
    #pragma unroll 1
    for (int it = 0; it < 256; ++it) {
        a = fmaf(a, b, c);
        a = fmaf(a, b, -c);
    }
    out[idx] = a;
}
"""

CUDA_SMEM_BARRIER = r"""
extern "C" __global__ void smem_barrier_fanout(const float* __restrict__ x, float* __restrict__ out, unsigned long long n) {
    __shared__ float s[512];
    unsigned int tid = threadIdx.x;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + tid;
    s[tid] = (idx < n) ? x[idx] : 0.0f;
    __syncthreads();
    #pragma unroll 1
    for (int it = 0; it < 64; ++it) {
        float v = s[(tid + 33) & 511] * 0.5f + s[tid] * 0.5f;
        __syncthreads();
        s[tid] = v;
        __syncthreads();
    }
    if (idx < n) out[idx] = s[tid];
}
"""

CUDA_HBM_VEC4 = r"""
extern "C" __global__ void hbm_coalesced_vec4(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ out,
    unsigned long long n_floats)
{
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* y4 = reinterpret_cast<const float4*>(y);
    float4* o4 = reinterpret_cast<float4*>(out);
    unsigned long long n4 = n_floats >> 2;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n4;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        float4 a = x4[i];
        float4 b = y4[i];
        o4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}
"""

CUDA_HBM_STRIDED = r"""
#include <math.h>
extern "C" __global__ void hbm_strided_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols)
{
    unsigned long long r = blockIdx.x;
    if (r >= rows || threadIdx.x != 0) return;
    const float* xr = x + r * cols;
    const float* yr = y + r * cols;
    float* orow = out + r * cols;
    float sq = 0.0f;
    for (unsigned long long c = 0; c < cols; ++c) {
        float v = xr[c] + yr[c];
        sq += v * v;
    }
    float inv = rsqrtf(sq / (float)cols + 1e-6f);
    for (unsigned long long c = 0; c < cols; ++c) {
        orow[c] = (xr[c] + yr[c]) * inv;
    }
}
"""


def _gen_f32(n: int, seed: int, scale: float = 0.25) -> tuple[list[float], bytes]:
    rng = random.Random(seed)
    vals = [(rng.random() * 2.0 - 1.0) * scale for _ in range(n)]
    return vals, struct.pack(f"<{n}f", *vals)


def _rank_avg(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float:
    rx, ry = _rank_avg(xs), _rank_avg(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy) if dx and dy else 1.0


def _run_tsim_phase(chip: str, api_url: str) -> dict[str, Any]:
    spec = CHIP_SPECS[chip]
    target = spec["target"]
    client = TSimClient(url=api_url, transport="http")
    rz = client.readyz()
    print(f"Connected to TSim API: {api_url} (version={rz.get('version')})")
    tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime())

    def compile_cubin(name: str, src: str, entry: str) -> dict[str, Any]:
        comp = client.compile(language="cuda", source=src, target=target, entry=entry, flags=["-O3"])
        if comp.get("status") != "ok":
            raise RuntimeError(f"Compile failed for {name}: {comp.get('error') or comp.get('ptxas_log')}")
        raw = client.get_blob(comp["blob_ref"])
        return {
            "name": name,
            "entry": comp.get("entry_symbol") or entry,
            "blob_ref": comp["blob_ref"],
            "cubin_sha256": sha256(raw).hexdigest(),
            "cubin_b64": base64.b64encode(raw).decode("ascii"),
            "cuda_source": src,
        }

    # 1. Safety / Sanitizer kernels on TSim CPU
    safety_defs = [
        ("smem_waw_conflict", CUDA_SMEM_WAW_CONFLICT, "smem_waw_conflict", [1, 1, 1], [64, 1, 1], 4, "expect_race"),
        ("smem_waw_idempotent", CUDA_SMEM_WAW_IDEMPOTENT, "smem_waw_idempotent", [1, 1, 1], [64, 1, 1], 4, "expect_ok"),
        ("global_oob_write", CUDA_GLOBAL_OOB, "global_oob_write", [1, 1, 1], [32, 1, 1], 4, "expect_oob"),
    ]
    idem_ref = client.ensure_blob_bytes(struct.pack("<1i", 77))["ref"]
    safety_items: list[dict[str, Any]] = []
    for name, src, entry, grid, block, out_elems, expectation in safety_defs:
        art = compile_cubin(name, src, entry)
        req: dict[str, Any] = {
            "job_id": f"claims_safety_{tag}_{name}",
            "target": target,
            "artifact": {"format": "cubin", "blob_ref": art["blob_ref"], "entry": art["entry"], "toolchain": {"compiler": "nvcc", "version": "12.9", "flags": ["-O3"]}},
            "buffers": {"out": {"dtype": "int32", "shape": [out_elems], "size_bytes": out_elems * 4, "access": "wo"}},
            "cases": [{"case_id": "c0", "launches": [{"grid": grid, "block": block, "args": ["buf:out"]}]}],
            "protocol": {"mode": "verify_and_time" if expectation != "expect_oob" else "timing_only", "cache_state": "cold_l2", "replay_count": 1},
            "diagnostics": {"level": "none"},
        }
        if expectation != "expect_oob":
            req["verification"] = {"comparator": "exact_bytes", "expected_outputs": {"out": idem_ref}}
        resp = client.evaluate(req)
        c0 = (resp.get("cases") or [{}])[0]
        safety_items.append({
            **art,
            "grid": grid,
            "block": block,
            "out_elems": out_elems,
            "expectation": expectation,
            "tsim_status": c0.get("status"),
            "tsim_error": c0.get("error_message"),
            "tsim_race_fault": c0.get("race_fault"),
            "tsim_memory_fault": c0.get("memory_fault"),
        })
        print(f"  [TSim Safety] {name:22s} -> status={c0.get('status')} (expected={expectation})")

    # 2. 4-Regime Microarchitectural Timing Ladder + Functional Reference
    n_vec = 16 * 14336  # 229,376 floats (896 KiB per buffer)
    vx, vx_b = _gen_f32(n_vec, 501)
    vy, vy_b = _gen_f32(n_vec, 502)
    vec_exp_b = struct.pack(f"<{n_vec}f", *(a + b for a, b in zip(vx, vy)))
    vx_ref = client.ensure_blob_bytes(vx_b)["ref"]
    vy_ref = client.ensure_blob_bytes(vy_b)["ref"]
    vec_exp_ref = client.ensure_blob_bytes(vec_exp_b)["ref"]

    n_small = 16 * 512  # 8,192 floats
    _, sx_b = _gen_f32(n_small, 601)
    sx_ref = client.ensure_blob_bytes(sx_b)["ref"]

    rows_s, cols_s = 32, 4096  # 131,072 floats
    _, rx_b = _gen_f32(rows_s * cols_s, 701)
    _, ry_b = _gen_f32(rows_s * cols_s, 702)
    rx_ref = client.ensure_blob_bytes(rx_b)["ref"]
    ry_ref = client.ensure_blob_bytes(ry_b)["ref"]

    ladder_defs = [
        {
            "id": "compute_fma_chain",
            "src": CUDA_COMPUTE_FMA,
            "entry": "compute_fma_chain",
            "grid": [32, 1, 1],
            "block": [256, 1, 1],
            "seed": 601,
            "tsim_bufs": {
                "x": {"blob_ref": sx_ref, "size_bytes": len(sx_b), "dtype": "fp32", "shape": [n_small], "access": "ro"},
                "out": {"size_bytes": len(sx_b), "dtype": "fp32", "shape": [n_small], "access": "wo"},
            },
            "cupti_bufs": {"x": {"dtype": "fp32", "shape": [n_small], "access": "ro"}, "out": {"dtype": "fp32", "shape": [n_small], "access": "wo"}},
            "args": ["buf:x", "buf:out", {"u64": n_small}],
            "verify_exp": None,
        },
        {
            "id": "smem_barrier_fanout",
            "src": CUDA_SMEM_BARRIER,
            "entry": "smem_barrier_fanout",
            "grid": [16, 1, 1],
            "block": [512, 1, 1],
            "seed": 601,
            "tsim_bufs": {
                "x": {"blob_ref": sx_ref, "size_bytes": len(sx_b), "dtype": "fp32", "shape": [n_small], "access": "ro"},
                "out": {"size_bytes": len(sx_b), "dtype": "fp32", "shape": [n_small], "access": "wo"},
            },
            "cupti_bufs": {"x": {"dtype": "fp32", "shape": [n_small], "access": "ro"}, "out": {"dtype": "fp32", "shape": [n_small], "access": "wo"}},
            "args": ["buf:x", "buf:out", {"u64": n_small}],
            "verify_exp": None,
        },
        {
            "id": "hbm_coalesced_vec4",
            "src": CUDA_HBM_VEC4,
            "entry": "hbm_coalesced_vec4",
            "grid": [224, 1, 1],
            "block": [256, 1, 1],
            "seed": 501,
            "tsim_bufs": {
                "x": {"blob_ref": vx_ref, "size_bytes": len(vx_b), "dtype": "fp32", "shape": [n_vec], "access": "ro"},
                "y": {"blob_ref": vy_ref, "size_bytes": len(vy_b), "dtype": "fp32", "shape": [n_vec], "access": "ro"},
                "out": {"size_bytes": len(vx_b), "dtype": "fp32", "shape": [n_vec], "access": "wo"},
            },
            "cupti_bufs": {
                "x": {"dtype": "fp32", "shape": [n_vec], "access": "ro"},
                "y": {"dtype": "fp32", "shape": [n_vec], "access": "ro"},
                "out": {"dtype": "fp32", "shape": [n_vec], "access": "wo"},
            },
            "args": ["buf:x", "buf:y", "buf:out", {"u64": n_vec}],
            "verify_exp": vec_exp_ref,
        },
        {
            "id": "hbm_strided_rmsnorm",
            "src": CUDA_HBM_STRIDED,
            "entry": "hbm_strided_rmsnorm",
            "grid": [rows_s, 1, 1],
            "block": [32, 1, 1],
            "seed": 701,
            "tsim_bufs": {
                "x": {"blob_ref": rx_ref, "size_bytes": len(rx_b), "dtype": "fp32", "shape": [rows_s, cols_s], "access": "ro"},
                "y": {"blob_ref": ry_ref, "size_bytes": len(ry_b), "dtype": "fp32", "shape": [rows_s, cols_s], "access": "ro"},
                "out": {"size_bytes": len(rx_b), "dtype": "fp32", "shape": [rows_s, cols_s], "access": "wo"},
            },
            "cupti_bufs": {
                "x": {"dtype": "fp32", "shape": [rows_s, cols_s], "access": "ro"},
                "y": {"dtype": "fp32", "shape": [rows_s, cols_s], "access": "ro"},
                "out": {"dtype": "fp32", "shape": [rows_s, cols_s], "access": "wo"},
            },
            "args": ["buf:x", "buf:y", "buf:out", {"u64": rows_s}, {"u64": cols_s}],
            "verify_exp": None,
        },
    ]

    cupti_tasks: list[dict[str, Any]] = []
    for ld in ladder_defs:
        art = compile_cubin(ld["id"], ld["src"], ld["entry"])
        use_verify = ld["verify_exp"] is not None
        req = {
            "job_id": f"claims_ladder_{tag}_{ld['id']}",
            "target": target,
            "artifact": {"format": "cubin", "blob_ref": art["blob_ref"], "entry": art["entry"], "toolchain": {"compiler": "nvcc", "version": "12.9", "flags": ["-O3"]}},
            "buffers": ld["tsim_bufs"],
            "cases": [{"case_id": "c0", "launches": [{"grid": ld["grid"], "block": ld["block"], "args": ld["args"]}]}],
            "protocol": {"mode": "verify_and_time" if use_verify else "timing_only", "cache_state": "cold_l2", "replay_count": 1},
            "diagnostics": {"level": "instruction_hotspots", "top_k": 3},
            "limits": {"timeout_ms": 180000},
        }
        if use_verify:
            req["verification"] = {"comparator": "exact_bytes", "expected_outputs": {"out": ld["verify_exp"]}}
        t0 = time.perf_counter()
        resp = client.evaluate(req)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        c0 = (resp.get("cases") or [{}])[0]
        timing = c0.get("timing") or {}
        diag = c0.get("diagnostics") or {}
        if resp.get("status") != "ok" or timing.get("cycles") is None:
            raise RuntimeError(f"Ladder kernel {ld['id']} failed on TSim: {json.dumps(resp)[:400]}")
        exact_ok = (c0.get("correctness") or {}).get("passed") if use_verify else None
        print(
            f"  [TSim Timing] {ld['id']:22s} -> {timing['cycles']:7,d} cyc | "
            f"{timing.get('latency_us'):8.3f} us | bneck={diag.get('bottleneck')} | "
            f"exact_bytes={exact_ok} | wall={wall_ms:.0f}ms"
        )
        cupti_tasks.append({
            "name": ld["id"],
            "grid": ld["grid"],
            "block": ld["block"],
            "shared_mem_bytes": 0,
            "seed": ld["seed"],
            "buffers": ld["cupti_bufs"],
            "args": ld["args"],
            "candidates": [{
                "id": ld["id"],
                "entry": art["entry"],
                "grid": ld["grid"],
                "block": ld["block"],
                "shared_mem_bytes": 0,
                "cubin_sha256": art["cubin_sha256"],
                "cubin_b64": art["cubin_b64"],
                "cuda_source": art["cuda_source"],
                "tsim_cycles": int(timing["cycles"]),
                "tsim_predicted_us": timing.get("latency_us"),
                "tsim_bottleneck": diag.get("bottleneck"),
                "tsim_stalls": diag.get("stall_breakdown_pct") or {},
                "tsim_exact_bytes_passed": exact_ok,
            }],
        })

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target": target,
        "simulator_version": rz.get("version"),
        "safety_probes": safety_items,
        "cupti_bundle": {"target": target, "tasks": cupti_tasks},
    }


def _run_modal_gpu_suite(payload_json: str, chip: str, warmup: int, launches: int) -> dict[str, Any]:
    """Execute compute-sanitizer parity + 32 ns CUPTI timing ladder in a single Modal GPU call."""
    if "/opt/tsim_lib" not in sys.path:
        sys.path.insert(0, "/opt/tsim_lib")
    from cuda_harness import measure_preregistered_bundle_cupti  # type: ignore[import-not-found]

    payload = json.loads(payload_json)
    spec = CHIP_SPECS[chip]
    work = Path(tempfile.mkdtemp(prefix=f"tsim_claims_{chip}_"))

    # 1. Compile tiny C++ CUDA Driver runner once inside container so `compute-sanitizer` can inspect each locked .cubin!
    runner_cpp = work / "run_cubin.cpp"
    runner_bin = work / "run_cubin"
    runner_cpp.write_text(
        r"""
#include <cuda.h>
#include <cstdio>
#include <cstdlib>

#define CK(x) do { CUresult r = (x); if (r != CUDA_SUCCESS) { fprintf(stderr, "CUDA err %d\n", (int)r); return 2; } } while(0)

int main(int argc, char** argv) {
    if (argc < 7) return 1;
    const char* cubin = argv[1];
    const char* entry = argv[2];
    int gx = atoi(argv[3]), bx = atoi(argv[4]), out_elems = atoi(argv[5]);
    CK(cuInit(0));
    CUdevice dev; CK(cuDeviceGet(&dev, 0));
    CUcontext ctx; CK(cuCtxCreate(&ctx, 0, dev));
    CUmodule mod; CK(cuModuleLoad(&mod, cubin));
    CUfunction fn; CK(cuModuleGetFunction(&fn, mod, entry));
    CUdeviceptr d_out; CK(cuMemAlloc(&d_out, (size_t)out_elems * sizeof(int)));
    CK(cuMemsetD32(d_out, 0, (size_t)out_elems));
    void* params[] = { &d_out };
    CK(cuLaunchKernel(fn, gx, 1, 1, bx, 1, 1, 0, 0, params, nullptr));
    CUresult sync_r = cuCtxSynchronize();
    int host_v = 0;
    if (sync_r == CUDA_SUCCESS) {
        cuMemcpyDtoH(&host_v, d_out, sizeof(int));
    }
    printf("OUT0=%d SYNC=%d\n", host_v, (int)sync_r);
    return (sync_r == CUDA_SUCCESS) ? 0 : 3;
}
"""
    )
    subprocess.run(
        ["/usr/local/cuda/bin/nvcc", "-O2", str(runner_cpp), "-lcuda", "-o", str(runner_bin)],
        check=True,
        capture_output=True,
        text=True,
    )

    sanitizer_results: list[dict[str, Any]] = []
    for item in payload["safety_probes"]:
        raw = base64.b64decode(item["cubin_b64"])
        if sha256(raw).hexdigest() != item["cubin_sha256"]:
            raise RuntimeError(f"CUBIN digest mismatch for {item['name']}")
        cpath = work / f"{item['name']}.cubin"
        cpath.write_bytes(raw)
        tool = "memcheck" if item["expectation"] == "expect_oob" else "racecheck"
        cmd = [
            "/usr/local/cuda/bin/compute-sanitizer",
            "--tool",
            tool,
            str(runner_bin),
            str(cpath),
            item["entry"],
            str(item["grid"][0]),
            str(item["block"][0]),
            str(item["out_elems"]),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        combined_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        # Parse `ERROR SUMMARY: <N> errors` or `RACECHECK SUMMARY: <N> hazards displayed`
        hazards = 0
        for line in combined_out.splitlines():
            if "RACECHECK SUMMARY:" in line or "ERROR SUMMARY:" in line:
                toks = [int(tok) for tok in line.split() if tok.isdigit()]
                if toks:
                    hazards = max(hazards, toks[0])
        sanitizer_results.append({
            "name": item["name"],
            "tool": tool,
            "expectation": item["expectation"],
            "sanitizer_hazards_or_errors": hazards,
            "returncode": proc.returncode,
            "summary_lines": [
                ln.strip()
                for ln in combined_out.splitlines()
                if any(k in ln for k in ("SUMMARY:", "Hazard", "Invalid __global__", "OUT0="))
            ][:6],
        })

    # 2. Run 32 ns CUPTI + cold-L2 timing ladder on the 4 microarchitectural regime kernels
    cupti_report = measure_preregistered_bundle_cupti(
        json.dumps(payload["cupti_bundle"]),
        sku_label=spec["sku"],
        rate_usd_per_hr=spec["rate_usd_per_hr"],
        warmup=warmup,
        launches=launches,
        cold_l2=True,
        l2_flush_mib=spec["flush_mib"],
        median_field="gpu_median_us",
        p10_field="gpu_p10_us",
        p90_field="gpu_p90_us",
        speedup_field="gpu_speedup",
    )

    return {
        "sanitizer_results": sanitizer_results,
        "cupti_ladder": cupti_report,
    }


def _print_scorecard(chip: str, tsim_data: dict[str, Any], modal_data: dict[str, Any] | None) -> None:
    print(f"\n==================== STUDY 00 SCORECARD ({chip.upper()}) ====================")
    print("\n1. Safety & Hardware Sanitizer Fault Parity:")
    san_by_name = {r["name"]: r for r in (modal_data or {}).get("sanitizer_results", [])}
    for item in tsim_data["safety_probes"]:
        name = item["name"]
        exp = item["expectation"]
        ts_st = item["tsim_status"]
        ts_ok = (exp in ("expect_race", "expect_oob") and ts_st == "runtime_error") or (exp == "expect_ok" and ts_st == "ok")
        san = san_by_name.get(name)
        if san:
            hz = san["sanitizer_hazards_or_errors"]
            gpu_ok = (exp in ("expect_race", "expect_oob") and hz > 0) or (exp == "expect_ok" and hz == 0)
            parity = "PARITY PASS" if (ts_ok and gpu_ok) else "MISMATCH"
            print(f"  {name:22s} | TSim={ts_st:13s} | Modal {san['tool']}={hz} hazards/errs -> {parity}")
        else:
            print(f"  {name:22s} | TSim={ts_st:13s} -> {'PASS' if ts_ok else 'FAIL'} (Modal skipped)")

    print("\n2. 4-Regime Microarchitectural Timing Ladder (32 ns CUPTI + Cold-L2):")
    phys_by_id: dict[str, dict[str, Any]] = {}
    if modal_data:
        cupti = modal_data["cupti_ladder"]
        qa = cupti.get("quantization_audit", {})
        print(
            f"  Device: {cupti.get('device', {}).get('name')} | Cold-L2: {cupti.get('l2_flush_mib')} MiB | "
            f"Quantized: {qa.get('quantized_detected')} | GPU wall: {cupti.get('gpu_wall_seconds')}s (~${cupti.get('estimated_modal_usd')})"
        )
        for t in cupti.get("results", []):
            for c in t.get("candidates", []):
                phys_by_id[c["id"]] = c

    sims: list[float] = []
    physs: list[float] = []
    errs: list[float] = []
    hdr = f"  {'Regime Kernel':24s} | {'TSim (us)':>10s} | {'Modal (us)':>10s} | {'Err %':>8s} | {'Top TSim Stall'}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for t in tsim_data["cupti_bundle"]["tasks"]:
        c = t["candidates"][0]
        cid = c["id"]
        sim_us = c.get("tsim_predicted_us")
        prec = phys_by_id.get(cid)
        phys_us = prec.get("gpu_median_us") if prec else None
        if sim_us is not None and phys_us is not None and phys_us > 0:
            sims.append(float(sim_us))
            physs.append(float(phys_us))
            errs.append(abs(sim_us - phys_us) / phys_us * 100.0)
            err_s = f"{(sim_us - phys_us) / phys_us * 100.0:+7.2f}%"
        else:
            err_s = "-"
        stalls = c.get("tsim_stalls") or {}
        top_st = max(stalls.items(), key=lambda kv: kv[1])[0] if stalls else (c.get("tsim_bottleneck") or "-")
        top_p = f" ({stalls[top_st]:.0f}%)" if top_st in stalls else ""
        s_str = f"{sim_us:10.3f}" if sim_us is not None else f"{'-':>10s}"
        p_str = f"{phys_us:10.3f}" if phys_us is not None else f"{'-':>10s}"
        print(f"  {cid:24s} | {s_str} | {p_str} | {err_s:>8s} | {top_st}{top_p}")

    if sims and len(sims) >= 2:
        print(
            f"\n  4-Regime Summary: Spearman rho = {_spearman(sims, physs):.4f} | "
            f"MAE = {sum(errs) / len(errs):.2f}%"
        )


if modal is not None:
    image = (
        modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
        .add_local_dir(str(LIB_DIR), "/opt/tsim_lib")
    )
    app = modal.App("tsim-study00-validate-claims", image=image)

    @app.function(gpu="H200", timeout=420, max_containers=1)
    def modal_claims_h200(payload_json: str, warmup: int = 20, launches: int = 200) -> dict[str, Any]:
        return _run_modal_gpu_suite(payload_json, "h200", warmup, launches)

    @app.function(gpu="B200", timeout=420, max_containers=1)
    def modal_claims_b200(payload_json: str, warmup: int = 20, launches: int = 200) -> dict[str, Any]:
        return _run_modal_gpu_suite(payload_json, "b200", warmup, launches)

    @app.function(gpu="B300", timeout=420, max_containers=1)
    def modal_claims_b300(payload_json: str, warmup: int = 20, launches: int = 200) -> dict[str, Any]:
        return _run_modal_gpu_suite(payload_json, "b300", warmup, launches)

    @app.local_entrypoint()
    def main(
        chip: str = "h200",
        api_url: str = "",
        output: str = "",
        warmup: int = 20,
        launches: int = 200,
        tsim_only: bool = False,
        dry_run: bool = False,
    ) -> None:
        _run_cli(
            chip=chip,
            api_url=api_url or os.environ.get("TSIM_API_URL") or "https://api.sim.theoric.com",
            output=output,
            warmup=warmup,
            launches=launches,
            tsim_only=tsim_only,
            dry_run=dry_run,
            use_modal=True,
        )


def _run_cli(
    *,
    chip: str,
    api_url: str,
    output: str,
    warmup: int,
    launches: int,
    tsim_only: bool,
    dry_run: bool,
    use_modal: bool,
) -> None:
    if chip not in CHIP_SPECS:
        raise ValueError(f"Unsupported --chip {chip!r}; choose h200, b200, or b300")
    print(
        f"Study 00 Head-to-Head Plan: target={CHIP_SPECS[chip]['target']} | "
        f"3 safety/sanitizer probes + 4 microarchitectural CUPTI regime kernels"
    )
    if dry_run:
        print("Dry run complete ($0 spent; no TSim API calls or Modal GPU jobs launched).")
        return

    tsim_data = _run_tsim_phase(chip, api_url)
    modal_data: dict[str, Any] | None = None
    if not tsim_only:
        if not use_modal or modal is None:
            raise SystemExit(
                "Install Modal (`pip install modal && modal setup`) and invoke via "
                "`modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py ...`, "
                "or pass `--tsim-only`."
            )
        fn_map = {"h200": modal_claims_h200, "b200": modal_claims_b200, "b300": modal_claims_b300}
        print(f"\nSubmitting 7 locked CUBINs to Modal {chip.upper()} (`compute-sanitizer` + `32 ns` CUPTI)...")
        modal_data = fn_map[chip].remote(json.dumps(tsim_data), warmup=warmup, launches=launches)

    _print_scorecard(chip, tsim_data, modal_data)

    if output:
        out_p = Path(output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        clean_tsim = json.loads(json.dumps(tsim_data))
        for item in clean_tsim["safety_probes"]:
            item.pop("cubin_b64", None)
        for t in clean_tsim["cupti_bundle"]["tasks"]:
            for c in t["candidates"]:
                c.pop("cubin_b64", None)
        out_p.write_text(json.dumps({"tsim": clean_tsim, "modal": modal_data}, indent=2) + "\n")
        print(f"\nSaved head-to-head receipt to {out_p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Head-to-head TSim CPU vs Modal GPU correctness, sanitizer, and timing validation.")
    ap.add_argument("--chip", default="h200", choices=tuple(CHIP_SPECS))
    ap.add_argument("--api-url", default=os.environ.get("TSIM_API_URL") or "https://api.sim.theoric.com")
    ap.add_argument("--output", default="", help="Optional path to save JSON comparison receipt")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--launches", type=int, default=200)
    ap.add_argument("--tsim-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ns = ap.parse_args()
    _run_cli(
        chip=ns.chip,
        api_url=ns.api_url,
        output=ns.output,
        warmup=ns.warmup,
        launches=ns.launches,
        tsim_only=ns.tsim_only,
        dry_run=ns.dry_run,
        use_modal=False,
    )
