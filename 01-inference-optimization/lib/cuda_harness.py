#!/usr/bin/env python3
"""Shared CUDA Driver (`libcuda.so.1`), CUPTI Activity (`libcupti.so`), Nsight Compute
(`ncu`), and ranking/quantization-audit harness for TSim silicon verification.

Consolidates the previously duplicated `ctypes` CUDA drivers across
`scripts/modal_blackwell_verify.py`, `scripts/modal_h200_verify.py`, and
`scripts/compute_h200_verify.py`, and enforces **CUPTI device-timestamp timing**
(`32 ns` GPU hardware clock resolution via `CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL`)
instead of CUDA host events (`cuEventElapsedTime`), which exhibit `2.048 us`
quantization on Blackwell drivers and distort short-kernel launch floors.
"""

from __future__ import annotations

import base64
import csv
import ctypes
import hashlib
import io
import json
import math
import os
import pathlib
import random
import re
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Constants: CUDA Driver & CUPTI Activity ABI
# ---------------------------------------------------------------------------

CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8

CUPTI_SUCCESS = 0
CUPTI_ERROR_MAX_LIMIT_REACHED = 26
CUPTI_ACTIVITY_KIND_KERNEL = 3
CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL = 10

DTYPE_BYTES: dict[str, int] = {
    "fp32": 4,
    "fp64": 8,
    "bf16": 2,
    "fp16": 2,
    "int32": 4,
    "int64": 8,
    "uint8": 1,
    "int8": 1,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
}

# Canonical 8 Nsight Compute (`ncu`) metrics required for stall-profile shape validation (THE-201).
NCU_PROFILE_METRICS: tuple[str, ...] = (
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
)

# ---------------------------------------------------------------------------
# Pure Statistical, Ranking & Quantization Audit Helpers (CPU-runnable / tested)
# ---------------------------------------------------------------------------


def _average_ranks(vals: list[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    """Tie-aware Spearman rank correlation coefficient."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return None
    return num / (dx * dy)


def kendall_tau_b(xs: list[float], ys: list[float]) -> float | None:
    """Tie-corrected Kendall's tau-b rank correlation coefficient."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0.0 and dy == 0.0:
                continue
            elif dx == 0.0:
                ties_x += 1
            elif dy == 0.0:
                ties_y += 1
            elif (dx > 0.0 and dy > 0.0) or (dx < 0.0 and dy < 0.0):
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom == 0.0:
        return None
    return (concordant - discordant) / denom


def compute_ranking_metrics(
    predicted: list[float],
    actual: list[float],
    *,
    rel_gap_threshold: float = 0.10,
) -> dict[str, Any]:
    """Compute within-task ranking & error metrics without cherry-picking.

    Returns Spearman rho, Kendall tau-b, total pairwise inversions, `>10%`
    pairwise inversions (pairs where actual values differ by >10%), exact tie
    counts on the physical side, and full relative MAE / signed bias (when
    predicted values are in the same microsecond units as actual).
    """
    n = len(predicted)
    if n != len(actual):
        raise ValueError(f"predicted ({n}) and actual ({len(actual)}) length mismatch")

    total_pairs = 0
    inv_all = 0
    gt10_pairs = 0
    inv_gt10 = 0
    actual_ties = 0
    for i in range(n):
        for j in range(i + 1, n):
            a_i, a_j = actual[i], actual[j]
            p_i, p_j = predicted[i], predicted[j]
            if a_i == a_j:
                actual_ties += 1
                continue
            total_pairs += 1
            inverted = (a_i < a_j and p_i > p_j) or (a_i > a_j and p_i < p_j)
            if inverted:
                inv_all += 1
            lo = min(abs(a_i), abs(a_j))
            rel_gap = abs(a_i - a_j) / lo if lo > 0.0 else 0.0
            if rel_gap > rel_gap_threshold:
                gt10_pairs += 1
                if inverted:
                    inv_gt10 += 1

    abs_rel_errs = [
        abs(p - a) / a * 100.0 for p, a in zip(predicted, actual) if a > 0.0
    ]
    signed_rel_errs = [
        (p - a) / a * 100.0 for p, a in zip(predicted, actual) if a > 0.0
    ]
    rho = spearman_rho(predicted, actual)
    tau = kendall_tau_b(predicted, actual)
    top1_pred = min(range(n), key=lambda i: predicted[i]) if n else None
    min_actual = min(actual) if n else None
    top1_match = bool(n and actual[top1_pred] == min_actual)  # type: ignore[index]

    return {
        "n": n,
        "spearman_rho": round(rho, 4) if rho is not None else None,
        "kendall_tau_b": round(tau, 4) if tau is not None else None,
        "inversions_all": inv_all,
        "pairs_nontied": total_pairs,
        "inversions_gt10pct": inv_gt10,
        "pairs_gt10pct": gt10_pairs,
        "actual_ties": actual_ties,
        "mae_pct": round(sum(abs_rel_errs) / len(abs_rel_errs), 2) if abs_rel_errs else None,
        "mean_signed_err_pct": round(sum(signed_rel_errs) / len(signed_rel_errs), 2) if signed_rel_errs else None,
        "max_abs_err_pct": round(max(abs_rel_errs), 2) if abs_rel_errs else None,
        "top1_match": top1_match,
    }


def detect_quantization_artifacts(
    samples_us: list[float],
    *,
    quantum_us: float = 2.048,
    tol_us: float = 0.064,
) -> dict[str, Any]:
    """Detect `2.048 us` CUDA host-event quantization in measured GPU timings.

    On Blackwell (B200/B300) drivers, `cuEventElapsedTime` quantizes elapsed
    times to multiples of `2.048 us` (e.g., `6.144`, `8.192`, `10.240`, `14.336 us`),
    causing artificial ties on fast kernels (`4/6` B300 SwiGLU candidates tied at
    `6.144 us`). CUPTI device timestamps have `32 ns` (`0.032 us`) resolution and
    do not exhibit this artifact.
    """
    if not samples_us:
        return {
            "sample_count": 0,
            "quantum_us": quantum_us,
            "near_quantum_count": 0,
            "near_quantum_fraction": 0.0,
            "distinct_values": 0,
            "quantized_detected": False,
        }
    near = 0
    for s in samples_us:
        nearest_k = round(s / quantum_us)
        if nearest_k >= 1 and abs(s - nearest_k * quantum_us) <= tol_us:
            near += 1
    frac = near / len(samples_us)
    distinct = len({round(s, 4) for s in samples_us})
    # Flag quantization when >= 75% of samples sit on a 2.048 us grid multiple
    quantized = len(samples_us) >= 4 and frac >= 0.75
    return {
        "sample_count": len(samples_us),
        "quantum_us": quantum_us,
        "near_quantum_count": near,
        "near_quantum_fraction": round(frac, 4),
        "distinct_values": distinct,
        "quantized_detected": quantized,
    }


def interleaved_schedule(
    candidate_ids: list[str],
    launches: int,
    *,
    seed: int = 20261127,
) -> list[tuple[int, str]]:
    """Generate a deterministic randomized interleaved trial order `(round_idx, cand_id)`.

    Interleaving candidates inside each round prevents thermal or clock drift
    across sequential blocks from biasing relative candidate rankings.
    """
    rng = random.Random(seed)
    schedule: list[tuple[int, str]] = []
    for r in range(launches):
        perm = list(candidate_ids)
        rng.shuffle(perm)
        for cid in perm:
            schedule.append((r, cid))
    return schedule


def compare_f32_outputs(
    ref_outputs: dict[str, tuple[float, ...]],
    cur_outputs: dict[str, tuple[float, ...]],
    *,
    rtol: float = 1e-2,
    atol: float = 1e-2,
) -> tuple[bool, float, float]:
    """Compare candidate FP32 outputs against reference outputs (`allclose` + rel-L2)."""
    correct = True
    max_abs_err = 0.0
    max_rel_l2 = 0.0
    for k, ref_v in ref_outputs.items():
        got_v = cur_outputs[k]
        if len(got_v) != len(ref_v):
            return False, float("inf"), float("inf")
        diff_sq = 0.0
        ref_sq = 0.0
        for g_i, r_i in zip(got_v, ref_v):
            if math.isnan(g_i) or math.isinf(g_i):
                correct = False
                continue
            d = abs(g_i - r_i)
            if d > max_abs_err:
                max_abs_err = d
            if d > atol + rtol * abs(r_i):
                correct = False
            diff_sq += d * d
            ref_sq += r_i * r_i
        rel = math.sqrt(diff_sq) / (math.sqrt(ref_sq) + 1e-12)
        if rel > max_rel_l2:
            max_rel_l2 = rel
    return correct, max_abs_err, max_rel_l2


def parse_ncu_csv(csv_text: str) -> dict[str, Any]:
    """Parse `ncu --csv --metrics ...` stdout into canonical profile-shape metrics."""
    # Skip any leading `==PROF==` diagnostic lines before the CSV header.
    lines = [
        ln for ln in csv_text.splitlines()
        if ln.strip() and not ln.startswith("==PROF==") and not ln.startswith("==WARNING==")
    ]
    if not lines:
        return {"kernels": [], "metrics": {}}
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    by_kernel: dict[str, dict[str, float]] = {}
    for row in reader:
        kname = (row.get("Kernel Name") or row.get("Name") or "kernel").strip()
        mname = (row.get("Metric Name") or "").strip()
        mval_raw = (row.get("Metric Value") or "").replace(",", "").strip()
        if not mname or not mval_raw:
            continue
        try:
            mval = float(mval_raw)
        except ValueError:
            continue
        by_kernel.setdefault(kname, {})[mname] = mval

    # Classify dominant bottleneck from the first kernel's stall breakdown
    primary_metrics = next(iter(by_kernel.values()), {})
    return {
        "kernels": [
            {
                "kernel": k,
                "metrics": m,
                "dominant_bottleneck": classify_ncu_bottleneck(m),
            }
            for k, m in by_kernel.items()
        ],
        "metrics": primary_metrics,
        "dominant_bottleneck": classify_ncu_bottleneck(primary_metrics),
    }


def classify_ncu_bottleneck(metrics: dict[str, float]) -> str:
    """Map Nsight Compute hardware counters to TSim's bottleneck taxonomy."""
    long_sb = metrics.get("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct", 0.0)
    short_sb = metrics.get("smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct", 0.0)
    barrier = metrics.get("smsp__warp_issue_stalled_barrier_per_warp_active.pct", 0.0)
    wait = metrics.get("smsp__warp_issue_stalled_wait_per_warp_active.pct", 0.0)
    mio = metrics.get("smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct", 0.0)
    math_pipe = metrics.get("smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct", 0.0)
    dram_pct = metrics.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", 0.0)
    l2_hit = metrics.get("lts__t_sector_hit_rate.pct", 0.0)

    if barrier >= max(long_sb, short_sb, math_pipe, mio, 25.0):
        return "sync"
    if math_pipe >= max(long_sb, barrier, 20.0) and dram_pct < 50.0:
        return "compute"
    if dram_pct >= 55.0 or (long_sb >= max(short_sb, barrier, math_pipe, 25.0) and l2_hit < 70.0):
        return "memory_bw"
    if long_sb >= 20.0 and l2_hit >= 70.0:
        return "l2_cache"
    if short_sb + mio >= max(long_sb, barrier, math_pipe, 20.0):
        return "smem_or_mio"
    if wait >= 25.0:
        return "latency"
    return "compute"


# ---------------------------------------------------------------------------
# CUPTI Activity Device-Timestamp Timer (`libcupti.so`, 32 ns resolution)
# ---------------------------------------------------------------------------


class _CuptiActivityHeader(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_int)]


class CuptiKernelTimer:
    """Device-side kernel timer using CUPTI Activity API (`libcupti.so`).

    Measures true GPU execution duration (`end - start` in nanoseconds, `32 ns`
    hardware timestamp resolution on Hopper & Blackwell) via
    `CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL`, avoiding the `2.048 us` host-event
    quantization of `cuEventElapsedTime`.

    Because CUPTI `CUpti_ActivityKernel*` struct layouts evolve subtly across
    CUDA 12.x / 13.x headers, we compile a tiny ~70-line C helper shared library
    (`libtsim_cupti_timer.so`) on first use against the container's own
    `<cupti.h>` when available (guaranteed exact ABI match on CUDA 12.8/12.9/13.x!),
    with zero pip installs required.
    """

    _HELPER_C_SRC = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cupti.h>

#define TSIM_CUPTI_BUF_SIZE (2 * 1024 * 1024)
#define TSIM_CUPTI_ALIGN 8
#define TSIM_MAX_RECORDS 262144

typedef struct {
    uint64_t start_ns;
    uint64_t end_ns;
    uint32_t correlation_id;
} TsimKernelSpan;

static TsimKernelSpan g_spans[TSIM_MAX_RECORDS];
static size_t g_span_count = 0;
static int g_enabled = 0;
static char g_last_err[256] = {0};

static void tsim_set_err(const char *stage, CUptiResult r) {
    const char *s = NULL;
    cuptiGetResultString(r, &s);
    snprintf(g_last_err, sizeof(g_last_err), "%s: CUptiResult=%d (%s)", stage, (int)r, s ? s : "unknown");
}

const char *tsim_cupti_last_error(void) {
    return g_last_err;
}

static void CUPTIAPI tsim_buf_requested(uint8_t **buffer, size_t *size, size_t *maxNumRecords) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, TSIM_CUPTI_ALIGN, TSIM_CUPTI_BUF_SIZE) != 0) {
        *buffer = NULL;
        *size = 0;
        *maxNumRecords = 0;
        return;
    }
    *buffer = (uint8_t *)ptr;
    *size = TSIM_CUPTI_BUF_SIZE;
    *maxNumRecords = 0;
}

static void CUPTIAPI tsim_buf_completed(CUcontext ctx, uint32_t streamId, uint8_t *buffer, size_t size, size_t validSize) {
    (void)ctx;
    (void)streamId;
    (void)size;
    CUpti_Activity *record = NULL;
    while (cuptiActivityGetNextRecord(buffer, validSize, &record) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL ||
            record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
            if (g_span_count < TSIM_MAX_RECORDS) {
#if defined(TSIM_CUPTI_KERNEL_STRUCT)
                TSIM_CUPTI_KERNEL_STRUCT *k = (TSIM_CUPTI_KERNEL_STRUCT *)record;
#elif defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 22
                CUpti_ActivityKernel9 *k = (CUpti_ActivityKernel9 *)record;
#elif defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 19
                CUpti_ActivityKernel8 *k = (CUpti_ActivityKernel8 *)record;
#else
                CUpti_ActivityKernel4 *k = (CUpti_ActivityKernel4 *)record;
#endif
                g_spans[g_span_count].start_ns = k->start;
                g_spans[g_span_count].end_ns = k->end;
                g_spans[g_span_count].correlation_id = k->correlationId;
                g_span_count++;
            }
        }
    }
    free(buffer);
}

int tsim_cupti_init(void) {
    if (g_enabled) return 0;
    CUptiResult r = cuptiActivityRegisterCallbacks(tsim_buf_requested, tsim_buf_completed);
    if (r != CUPTI_SUCCESS) {
        tsim_set_err("cuptiActivityRegisterCallbacks", r);
        return (int)r;
    }
    r = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if (r != CUPTI_SUCCESS) {
        CUptiResult r2 = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL);
        if (r2 != CUPTI_SUCCESS) {
            tsim_set_err("cuptiActivityEnable(CONCURRENT_KERNEL|KERNEL)", r2);
            return (int)r2;
        }
    }
    g_enabled = 1;
    g_span_count = 0;
    return 0;
}

void tsim_cupti_reset(void) {
    cuptiActivityFlushAll(1);
    g_span_count = 0;
}

int tsim_cupti_flush_and_drain(uint64_t *out_durations_ns, uint64_t *out_starts_ns, uint64_t *out_ends_ns, int max_n) {
    cuptiActivityFlushAll(1);
    size_t n = g_span_count < (size_t)max_n ? g_span_count : (size_t)max_n;
    for (size_t i = 0; i < n; i++) {
        uint64_t s = g_spans[i].start_ns;
        uint64_t e = g_spans[i].end_ns;
        if (out_starts_ns) out_starts_ns[i] = s;
        if (out_ends_ns) out_ends_ns[i] = e;
        if (out_durations_ns) out_durations_ns[i] = (e >= s) ? (e - s) : 0;
    }
    g_span_count = 0;
    return (int)n;
}

void tsim_cupti_shutdown(void) {
    if (!g_enabled) return;
    cuptiActivityFlushAll(1);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_KERNEL);
    g_enabled = 0;
    g_span_count = 0;
}
"""

    def __init__(self, work_dir: pathlib.Path | None = None) -> None:
        self._work_dir = work_dir or pathlib.Path(tempfile.mkdtemp(prefix="tsim_cupti_"))
        self._lib = self._compile_and_load_helper()
        rc = self._lib.tsim_cupti_init()
        if rc != 0:
            err_msg = self._lib.tsim_cupti_last_error().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"tsim_cupti_init failed ({err_msg}; struct={getattr(self, 'kernel_struct_name', 'unknown')}). "
                "CUPTI device timing is mandatory (cuEventElapsedTime is banned due to 2.048 us quantization)."
            )

    @staticmethod
    def _detect_latest_kernel_struct(inc_dirs: list[pathlib.Path]) -> str | None:
        """Read `cupti_activity.h` in the container to match the exact ABI struct (`CUpti_ActivityKernel<N>`)."""
        best_ver = 0
        for inc in inc_dirs:
            hdr = inc / "cupti_activity.h"
            if hdr.exists():
                txt = hdr.read_text(errors="ignore")
                for m in re.finditer(r"\bCUpti_ActivityKernel(\d+)\b", txt):
                    ver = int(m.group(1))
                    if ver > best_ver:
                        best_ver = ver
        return f"CUpti_ActivityKernel{best_ver}" if best_ver > 0 else None

    def _compile_and_load_helper(self) -> ctypes.CDLL:
        so_path = self._work_dir / "libtsim_cupti_timer.so"
        cuda_root = pathlib.Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
        inc_candidates = [
            cuda_root / "extras" / "CUPTI" / "include",
            cuda_root / "include",
            pathlib.Path("/usr/include"),
        ]
        lib_candidates = [
            cuda_root / "extras" / "CUPTI" / "lib64",
            cuda_root / "lib64",
            pathlib.Path("/usr/lib/x86_64-linux-gnu"),
        ]
        detected_struct = self._detect_latest_kernel_struct(inc_candidates)
        self.kernel_struct_name = detected_struct or "CUpti_ActivityKernel9"
        if not so_path.exists():
            c_path = self._work_dir / "tsim_cupti_timer.c"
            c_path.write_text(self._HELPER_C_SRC)
            cc = shutil.which("gcc") or shutil.which("cc") or "gcc"
            cmd = [cc, "-O2", "-shared", "-fPIC", str(c_path), "-o", str(so_path)]
            if detected_struct:
                cmd += [f"-DTSIM_CUPTI_KERNEL_STRUCT={detected_struct}"]
            for inc in inc_candidates:
                if inc.exists():
                    cmd += [f"-I{inc}"]
            for libd in lib_candidates:
                if libd.exists():
                    cmd += [f"-L{libd}", f"-Wl,-rpath,{libd}"]
            cmd += ["-lcupti"]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to build CUPTI helper ({' '.join(cmd)}): {proc.stderr[-800:]}"
                )
        lib = ctypes.CDLL(str(so_path))
        lib.tsim_cupti_init.argtypes = []
        lib.tsim_cupti_init.restype = ctypes.c_int
        lib.tsim_cupti_last_error.argtypes = []
        lib.tsim_cupti_last_error.restype = ctypes.c_char_p
        lib.tsim_cupti_reset.argtypes = []
        lib.tsim_cupti_reset.restype = None
        lib.tsim_cupti_flush_and_drain.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
        ]
        lib.tsim_cupti_flush_and_drain.restype = ctypes.c_int
        lib.tsim_cupti_shutdown.argtypes = []
        lib.tsim_cupti_shutdown.restype = None
        return lib

    def reset(self) -> None:
        self._lib.tsim_cupti_reset()

    def drain_spans_ns(self, max_records: int = 4096) -> list[tuple[int, int, int]]:
        """Flush CUPTI buffers and return exact integer `[(start_ns, end_ns, dur_ns), ...]`."""
        durs = (ctypes.c_uint64 * max_records)()
        starts = (ctypes.c_uint64 * max_records)()
        ends = (ctypes.c_uint64 * max_records)()
        n = int(self._lib.tsim_cupti_flush_and_drain(durs, starts, ends, max_records))
        return [(int(starts[i]), int(ends[i]), int(durs[i])) for i in range(n)]

    def drain_spans_us(self, max_records: int = 4096) -> list[tuple[float, float, float]]:
        """Flush CUPTI buffers and return `[(start_us, end_us, dur_us), ...]`."""
        return [(s / 1000.0, e / 1000.0, d / 1000.0) for s, e, d in self.drain_spans_ns(max_records=max_records)]

    def drain_durations_us(self, max_records: int = 4096) -> list[float]:
        return [d / 1000.0 for _, _, d in self.drain_spans_ns(max_records=max_records)]

    def shutdown(self) -> None:
        self._lib.tsim_cupti_shutdown()


# ---------------------------------------------------------------------------
# Unified CUDA Driver API (`libcuda.so.1`) Wrapper
# ---------------------------------------------------------------------------


@dataclass
class DeviceInfo:
    name: str
    compute_capability: str
    sm_count: int
    l2_cache_bytes: int


class CudaDriver:
    """Single shared `ctypes` wrapper around `libcuda.so.1` (zero pip/PyTorch overhead).

    Intentionally omits `cuEventElapsedTime` so verification scripts cannot silently
    regress onto quantized `2.048 us` host-event timers; all timing goes through
    `CuptiKernelTimer` (`32 ns` hardware timestamps).
    """

    def __init__(self, device_ordinal: int = 0) -> None:
        lib = None
        for name in ("libcuda.so.1", "libcuda.so"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("Could not load libcuda.so.1 / libcuda.so")
        self.lib = lib
        self._bind_signatures()
        self.check(lib.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        self.check(lib.cuDeviceGet(ctypes.byref(dev), device_ordinal), "cuDeviceGet")
        self.dev = dev
        ctx = ctypes.c_void_p()
        self.check(lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
        self.check(lib.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
        self.ctx = ctx

    def _bind_signatures(self) -> None:
        lib = self.lib
        lib.cuInit.argtypes = [ctypes.c_uint]
        lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        lib.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        lib.cuCtxSynchronize.argtypes = []
        lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        lib.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        lib.cuMemsetD32_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint, ctypes.c_size_t]
        lib.cuModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
        lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]

    @staticmethod
    def check(code: int, op: str) -> None:
        if code != 0:
            raise RuntimeError(f"CUDA driver error {code} in {op}")

    def device_info(self) -> DeviceInfo:
        name_buf = ctypes.create_string_buffer(256)
        self.check(self.lib.cuDeviceGetName(name_buf, 256, self.dev), "cuDeviceGetName")
        sm = ctypes.c_int(0)
        l2 = ctypes.c_int(0)
        maj = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        self.check(self.lib.cuDeviceGetAttribute(ctypes.byref(sm), CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, self.dev), "attr(SM)")
        self.check(self.lib.cuDeviceGetAttribute(ctypes.byref(l2), CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, self.dev), "attr(L2)")
        self.check(self.lib.cuDeviceGetAttribute(ctypes.byref(maj), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, self.dev), "attr(CC_MAJ)")
        self.check(self.lib.cuDeviceGetAttribute(ctypes.byref(minor), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, self.dev), "attr(CC_MIN)")
        return DeviceInfo(
            name=name_buf.value.decode("utf-8"),
            compute_capability=f"{maj.value}.{minor.value}",
            sm_count=int(sm.value),
            l2_cache_bytes=int(l2.value),
        )

    def alloc(self, nbytes: int) -> ctypes.c_uint64:
        dptr = ctypes.c_uint64(0)
        self.check(self.lib.cuMemAlloc_v2(ctypes.byref(dptr), nbytes), "cuMemAlloc_v2")
        return dptr

    def free(self, dptr: ctypes.c_uint64) -> None:
        self.lib.cuMemFree_v2(dptr)

    def htod(self, dptr: ctypes.c_uint64, raw: bytes) -> None:
        hbuf = ctypes.create_string_buffer(raw, len(raw))
        self.check(self.lib.cuMemcpyHtoD_v2(dptr, hbuf, len(raw)), "cuMemcpyHtoD_v2")

    def dtoh(self, dptr: ctypes.c_uint64, nbytes: int) -> bytes:
        hbuf = ctypes.create_string_buffer(nbytes)
        self.check(self.lib.cuMemcpyDtoH_v2(hbuf, dptr, nbytes), "cuMemcpyDtoH_v2")
        return hbuf.raw

    def memset_u32(self, dptr: ctypes.c_uint64, value: int, count_u32: int) -> None:
        self.check(self.lib.cuMemsetD32_v2(dptr, value, count_u32), "cuMemsetD32_v2")

    def sync(self) -> None:
        self.check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def load_module(self, cubin_path: pathlib.Path) -> ctypes.c_void_p:
        mod = ctypes.c_void_p()
        self.check(self.lib.cuModuleLoad(ctypes.byref(mod), str(cubin_path).encode("utf-8")), f"cuModuleLoad({cubin_path.name})")
        return mod

    def unload_module(self, mod: ctypes.c_void_p) -> None:
        self.lib.cuModuleUnload(mod)

    def get_function(self, mod: ctypes.c_void_p, entry: str, smem_bytes: int = 0) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        self.check(self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, entry.encode("utf-8")), f"cuModuleGetFunction({entry})")
        if smem_bytes > 48 * 1024:
            self.check(
                self.lib.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes),
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED)",
            )
        return fn

    def launch(
        self,
        fn: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        smem: int,
        param_arr: Any,
    ) -> None:
        self.check(
            self.lib.cuLaunchKernel(
                fn,
                grid[0], grid[1], grid[2],
                block[0], block[1], block[2],
                smem, None, param_arr, None,
            ),
            "cuLaunchKernel",
        )

    def alloc_task_buffers(
        self, buf_specs: dict[str, Any], seed: int
    ) -> dict[str, tuple[ctypes.c_uint64, int, str]]:
        rng = random.Random(seed)
        dev_bufs: dict[str, tuple[ctypes.c_uint64, int, str]] = {}
        for bname, spec in buf_specs.items():
            dt = spec["dtype"]
            numel = 1
            for d in spec["shape"]:
                numel *= int(d)
            nbytes = numel * DTYPE_BYTES[dt]
            if spec["access"] == "ro" and dt == "fp32":
                vals = [(rng.random() * 2.0 - 1.0) * 0.25 for _ in range(numel)]
                hbytes = struct.pack(f"<{numel}f", *vals)
            else:
                hbytes = b"\x00" * nbytes
            dptr = self.alloc(nbytes)
            self.htod(dptr, hbytes)
            dev_bufs[bname] = (dptr, nbytes, dt)
        return dev_bufs

    def free_task_buffers(self, dev_bufs: dict[str, tuple[ctypes.c_uint64, int, str]]) -> None:
        for dptr, _, _ in dev_bufs.values():
            self.free(dptr)

    def reset_outputs(
        self, dev_bufs: dict[str, tuple[ctypes.c_uint64, int, str]], buf_specs: dict[str, Any]
    ) -> None:
        for bname, spec in buf_specs.items():
            if spec["access"] != "ro":
                dptr, nbytes, _ = dev_bufs[bname]
                self.memset_u32(dptr, 0, nbytes // 4)

    def download_f32(self, dptr: ctypes.c_uint64, nbytes: int) -> tuple[float, ...]:
        raw = self.dtoh(dptr, nbytes)
        return struct.unpack(f"<{nbytes // 4}f", raw)

    @staticmethod
    def build_params(
        args_spec: list[Any], dev_bufs: dict[str, tuple[ctypes.c_uint64, int, str]]
    ) -> tuple[list[Any], Any]:
        holders: list[Any] = []
        for a in args_spec:
            if isinstance(a, str) and a.startswith("buf:"):
                holders.append(ctypes.c_uint64(dev_bufs[a[4:]][0].value))
            elif isinstance(a, dict) and "u64" in a:
                holders.append(ctypes.c_uint64(int(a["u64"])))
            elif isinstance(a, dict) and "i64" in a:
                holders.append(ctypes.c_int64(int(a["i64"])))
            elif isinstance(a, dict) and "i32" in a:
                holders.append(ctypes.c_int32(int(a["i32"])))
            elif isinstance(a, dict) and "f32" in a:
                holders.append(ctypes.c_float(float(a["f32"])))
            else:
                raise ValueError(f"unsupported arg spec: {a!r}")
        arr = (ctypes.c_void_p * len(holders))(*[ctypes.addressof(h) for h in holders])
        return holders, arr


def query_nvidia_smi(fields: str) -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
    except OSError:
        return ""


def run_ncu_profile(
    cmd: list[str],
    *,
    metrics: tuple[str, ...] = NCU_PROFILE_METRICS,
    ncu_bin: str | None = None,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Run Nsight Compute (`ncu`) on a single launch command and parse profile-shape metrics."""
    ncu = ncu_bin or shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    full_cmd = [
        ncu,
        "--clock-control", "none",
        "--csv",
        "--target-processes", "all",
        "--metrics", ",".join(metrics),
        *cmd,
    ]
    proc = subprocess.run(full_cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        return {
            "ok": False,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-1000:],
            "stderr": proc.stderr[-1000:],
            "cmd": full_cmd,
        }
    parsed = parse_ncu_csv(proc.stdout)
    parsed["ok"] = True
    parsed["cmd"] = full_cmd
    return parsed


# ---------------------------------------------------------------------------
# End-to-End CUPTI Bundle Verification Runner (Shared by H200 / B200 / B300)
# ---------------------------------------------------------------------------


def measure_preregistered_bundle_cupti(
    payload_json: str,
    *,
    sku_label: str,
    rate_usd_per_hr: float,
    warmup: int = 20,
    launches: int = 200,
    cold_l2: bool = True,
    l2_flush_mib: int | None = None,
    interleave_seed: int = 20261127,
    median_field: str = "gpu_median_us",
    p10_field: str = "gpu_p10_us",
    p90_field: str = "gpu_p90_us",
    speedup_field: str = "gpu_speedup",
) -> dict[str, Any]:
    """Verify & time a SHA-256-locked pre-registered `.cubin` bundle using CUPTI (`32 ns`).

    Protocol invariants:
      1. Zero `cuEventElapsedTime` usage (CUPTI Activity `start`/`end` ns timestamps only).
      2. Explicit cold-L2 flush sized strictly `>= 1.25x` physical device L2 capacity
         (e.g., `96 MiB` on `60 MiB` H200, `160 MiB` on `126.5 MiB` B200/B300).
      3. Randomized interleaved trial order across candidates within each task so
         clock/thermal drift cannot systematically bias rankings.
      4. Automatic quantization audit (`detect_quantization_artifacts`) & full per-task
         ranking metrics (`compute_ranking_metrics`: Spearman rho, Kendall tau-b, `>10%`
         inversions, full MAE).
    """
    t_start = time.perf_counter()
    work = pathlib.Path(tempfile.mkdtemp(prefix=f"tsim_cupti_{sku_label}_"))
    drv = CudaDriver()
    dev = drv.device_info()
    cupti = CuptiKernelTimer(work_dir=work)

    # Auto-size cold-L2 flush buffer to >= 1.25x physical L2 (minimum 96 MiB)
    eff_flush_mib = l2_flush_mib or max(96, int(math.ceil((dev.l2_cache_bytes * 1.26) / (1024 * 1024))))
    l2_flush_n_u32 = (eff_flush_mib * 1024 * 1024) // 4
    d_l2_flush = drv.alloc(l2_flush_n_u32 * 4)

    bundle = json.loads(payload_json)
    prereg_sha = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
    smi_before = query_nvidia_smi(
        "name,driver_version,clocks.current.sm,clocks.max.sm,memory.total,temperature.gpu,power.draw"
    )

    # Warm GPU clock out of P8 idle before timing
    for _ in range(10):
        drv.memset_u32(d_l2_flush, 0, l2_flush_n_u32)
    drv.sync()
    cupti.reset()
    smi_warm = query_nvidia_smi("clocks.current.sm,clocks.max.sm,pstate")

    results: list[dict[str, Any]] = []
    all_medians_us: list[float] = []

    try:
        for task in bundle.get("tasks", []):
            task_name = task["name"]
            grid = tuple(task["grid"])
            block = tuple(task["block"])
            smem = int(task.get("shared_mem_bytes", 0))
            buf_specs = task["buffers"]
            dev_bufs = drv.alloc_task_buffers(buf_specs, int(task.get("seed", 42)))

            loaded: dict[str, dict[str, Any]] = {}
            cand_order: list[str] = []
            ref_outputs: dict[str, tuple[float, ...]] | None = None
            meta_by_id: dict[str, dict[str, Any]] = {}

            try:
                # 1. Load, verify SHA-256, and check numerical correctness against round-0 baseline
                for cand in task["candidates"]:
                    cid = cand["id"]
                    entry = cand["entry"]
                    raw = base64.b64decode(cand["cubin_b64"])
                    got_sha = hashlib.sha256(raw).hexdigest()
                    if cand.get("cubin_sha256") and got_sha != cand["cubin_sha256"]:
                        meta_by_id[cid] = {"id": cid, "error": f"sha256 mismatch: {got_sha}"}
                        cand_order.append(cid)
                        continue
                    cubin_path = work / f"{task_name}_{cid}.cubin"
                    cubin_path.write_bytes(raw)
                    c_grid = tuple(cand.get("grid") or grid)
                    c_block = tuple(cand.get("block") or block)
                    c_smem = int(cand.get("shared_mem_bytes", smem))
                    mod = drv.load_module(cubin_path)
                    fn = drv.get_function(mod, entry, c_smem)
                    holders, param_arr = drv.build_params(cand.get("args") or task["args"], dev_bufs)

                    drv.reset_outputs(dev_bufs, buf_specs)
                    drv.launch(fn, c_grid, c_block, c_smem, param_arr)
                    drv.sync()
                    cupti.reset()

                    cur_out = {
                        k: drv.download_f32(dev_bufs[k][0], dev_bufs[k][1])
                        for k, s in buf_specs.items()
                        if s["access"] != "ro" and dev_bufs[k][2] == "fp32"
                    }
                    if ref_outputs is None:
                        ref_outputs = cur_out
                        correct, max_abs_err, max_rel_l2 = True, 0.0, 0.0
                    else:
                        correct, max_abs_err, max_rel_l2 = compare_f32_outputs(ref_outputs, cur_out)

                    loaded[cid] = {
                        "mod": mod,
                        "fn": fn,
                        "grid": c_grid,
                        "block": c_block,
                        "smem": c_smem,
                        "holders": holders,
                        "param_arr": param_arr,
                        "times_us": [],
                    }
                    meta_by_id[cid] = {
                        "id": cid,
                        "entry": entry,
                        "cubin_sha256": got_sha,
                        "tsim_cycles": cand.get("tsim_cycles"),
                        "tsim_predicted_us": cand.get("tsim_predicted_us"),
                        "correct": correct,
                        "max_abs_err": round(max_abs_err, 6),
                        "max_rel_l2_err": round(max_rel_l2, 6),
                    }
                    cand_order.append(cid)

                # 2. Warmup every loaded candidate
                valid_ids = [cid for cid in cand_order if cid in loaded]
                for _ in range(warmup):
                    for cid in valid_ids:
                        st = loaded[cid]
                        drv.launch(st["fn"], st["grid"], st["block"], st["smem"], st["param_arr"])
                drv.sync()
                cupti.reset()

                # 3. Randomized interleaved CUPTI measurement rounds (32 ns device timer)
                sched = interleaved_schedule(valid_ids, launches, seed=interleave_seed)
                for _round_idx, cid in sched:
                    st = loaded[cid]
                    if cold_l2:
                        # Queue cold-L2 flush asynchronously on default stream before launch (MEMSET is filtered out by CUPTI kernel callback)
                        drv.memset_u32(d_l2_flush, 0, l2_flush_n_u32)
                    drv.launch(st["fn"], st["grid"], st["block"], st["smem"], st["param_arr"])
                    drv.sync()
                    durs = cupti.drain_durations_us(max_records=16)
                    if not durs:
                        raise RuntimeError(f"CUPTI returned 0 kernel spans for {task_name}/{cid}")
                    st["times_us"].append(durs[-1])

                cand_rows: list[dict[str, Any]] = []
                preds: list[float] = []
                actuals: list[float] = []
                for cid in cand_order:
                    row = dict(meta_by_id[cid])
                    if cid in loaded:
                        ts = sorted(loaded[cid]["times_us"])
                        med = round(statistics.median(ts), 3)
                        row[median_field] = med
                        row[p10_field] = round(ts[len(ts) // 10], 3)
                        row[p90_field] = round(ts[(9 * len(ts)) // 10], 3)
                        all_medians_us.append(med)
                        pred_val = row.get("tsim_predicted_us")
                        if pred_val is None and row.get("tsim_cycles") is not None:
                            pred_val = float(row["tsim_cycles"])
                        if pred_val is not None:
                            preds.append(float(pred_val))
                            actuals.append(med)
                        print(
                            f"  [{sku_label}:{task_name}] {cid:28s} cyc={str(row['tsim_cycles']):>7s} "
                            f"cupti={med:8.3f}us (p10={row[p10_field]:7.3f}, p90={row[p90_field]:7.3f}) "
                            f"correct={row['correct']}"
                        )
                    cand_rows.append(row)

                task_metrics = compute_ranking_metrics(preds, actuals) if len(preds) >= 2 else None
                results.append({
                    "task": task_name,
                    "candidates": cand_rows,
                    "ranking_metrics": task_metrics,
                })
            finally:
                for st in loaded.values():
                    drv.unload_module(st["mod"])
                drv.free_task_buffers(dev_bufs)

        # End-to-end 3-op multi-launch forward layer chain (CUPTI span = last_end - first_start)
        multilaunch_gpu: dict[str, Any] | None = None
        tasks_list = bundle.get("tasks", [])
        if len(tasks_list) == 3:
            def time_chain(pick_winner: bool) -> dict[str, Any]:
                ops = []
                try:
                    for task in tasks_list:
                        cands = task["candidates"]
                        if pick_winner:
                            key_fn: Callable[[dict[str, Any]], float] = (
                                (lambda c: float(c["tsim_predicted_us"]))
                                if all(c.get("tsim_predicted_us") is not None for c in cands)
                                else (lambda c: float(c["tsim_cycles"]))
                            )
                            cand = min(cands, key=key_fn)
                        else:
                            cand = cands[0]
                        raw = base64.b64decode(cand["cubin_b64"])
                        cp_path = work / f"ml_{'win' if pick_winner else 'base'}_{task['name']}_{cand['id']}.cubin"
                        cp_path.write_bytes(raw)
                        c_smem = int(cand.get("shared_mem_bytes", task.get("shared_mem_bytes", 0)))
                        mod = drv.load_module(cp_path)
                        fn = drv.get_function(mod, cand["entry"], c_smem)
                        dev_bufs = drv.alloc_task_buffers(task["buffers"], int(task.get("seed", 42)))
                        holders, param_arr = drv.build_params(cand.get("args") or task["args"], dev_bufs)
                        ops.append((
                            mod, fn,
                            tuple(cand.get("grid") or task["grid"]),
                            tuple(cand.get("block") or task["block"]),
                            c_smem, dev_bufs, holders, param_arr, cand["id"],
                        ))
                    for _ in range(warmup):
                        for _, fn, g, b, sm, _, _, pa, _ in ops:
                            drv.launch(fn, g, b, sm, pa)
                    drv.sync()
                    cupti.reset()
                    ts: list[float] = []
                    ksums: list[float] = []
                    for _ in range(launches):
                        if cold_l2:
                            # Queue flush async so all 3 launches enter the GPU pushbuffer back-to-back without host gap
                            drv.memset_u32(d_l2_flush, 0, l2_flush_n_u32)
                        for _, fn, g, b, sm, _, _, pa, _ in ops:
                            drv.launch(fn, g, b, sm, pa)
                        drv.sync()
                        spans_ns = cupti.drain_spans_ns(max_records=32)
                        if len(spans_ns) < len(ops):
                            raise RuntimeError(f"CUPTI chain expected {len(ops)} spans, got {len(spans_ns)}")
                        chain_spans = spans_ns[-len(ops):]
                        span_us = (max(e for _, e, _ in chain_spans) - min(s for s, _, _ in chain_spans)) / 1000.0
                        ksum_us = sum(d for _, _, d in chain_spans) / 1000.0
                        ts.append(span_us)
                        ksums.append(ksum_us)
                    ts.sort()
                    ksums.sort()
                    return {
                        "ids": [op[8] for op in ops],
                        median_field: round(statistics.median(ts), 3),
                        p10_field: round(ts[len(ts) // 10], 3),
                        p90_field: round(ts[(9 * len(ts)) // 10], 3),
                        "kernel_sum_median_us": round(statistics.median(ksums), 3),
                    }
                finally:
                    for op in ops:
                        drv.free_task_buffers(op[5])
                        drv.unload_module(op[0])

            base_ml = time_chain(False)
            win_ml = time_chain(True)
            multilaunch_gpu = {
                "baseline": base_ml,
                "winner": win_ml,
                speedup_field: round(base_ml[median_field] / win_ml[median_field], 3) if win_ml[median_field] > 0 else None,
            }

        smi_after = query_nvidia_smi("clocks.current.sm,temperature.gpu,power.draw")
    finally:
        cupti.shutdown()
        drv.free(d_l2_flush)

    gpu_wall_s = round(time.perf_counter() - t_start, 2)
    return {
        "platform": f"modal/{sku_label}",
        "timer_backend": "cupti_concurrent_kernel_32ns",
        "cupti_kernel_struct": getattr(cupti, "kernel_struct_name", "unknown"),
        "interleaved_trials": True,
        "interleave_seed": interleave_seed,
        "device": {
            "name": dev.name,
            "compute_capability": dev.compute_capability,
            "sm_count": dev.sm_count,
            "l2_cache_bytes": dev.l2_cache_bytes,
            "nvidia_smi_before": smi_before,
            "nvidia_smi_warm": smi_warm,
            "nvidia_smi_after": smi_after,
        },
        "gpu_wall_seconds": gpu_wall_s,
        "estimated_modal_usd": round(gpu_wall_s * (rate_usd_per_hr / 3600.0), 4),
        "cold_l2": cold_l2,
        "l2_flush_mib": eff_flush_mib,
        "warmup": warmup,
        "launches": launches,
        "preregistered_sha256": prereg_sha,
        "quantization_audit": detect_quantization_artifacts(all_medians_us),
        "results": results,
        "multilaunch_layer": multilaunch_gpu,
    }
