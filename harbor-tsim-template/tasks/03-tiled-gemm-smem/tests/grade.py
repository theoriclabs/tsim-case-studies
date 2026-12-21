#!/usr/bin/env python3
"""Zero-GPU Harbor RL verifier for Shared-Memory Tiled GEMM using TSim 2-stage + symbolic_verification."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import sys
from typing import Any

ENTRY = "tiled_gemm_f32"
STAGE1_SHAPES = ((19, 23, 37), (35, 33, 65))
STAGE2_SHAPE = (1024, 1024, 64)


def parse_macro(src: str, name: str, default: int, lo: int, hi: int) -> int:
    m = re.search(rf"^\s*#\s*define\s+{name}\s+(\d+)\b", src, re.MULTILINE)
    val = int(m.group(1)) if m else default
    if not (lo <= val <= hi):
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {val}")
    return val


def parse_cfg(src: str) -> tuple[int, int, int, int]:
    tm = parse_macro(src, "TSIM_TILE_M", 16, 1, 128)
    tn = parse_macro(src, "TSIM_TILE_N", 16, 1, 128)
    bx = parse_macro(src, "TSIM_BLOCK_X", 16, 1, 1024)
    by = parse_macro(src, "TSIM_BLOCK_Y", 16, 1, 1024)
    if bx * by > 1024 or (bx * by) % 32 != 0:
        raise ValueError(f"block ({bx}, {by}) must be a multiple of 32 and <= 1024 threads")
    return tm, tn, bx, by


def make_inputs(m: int, n: int, k: int, seed: int) -> tuple[list[float], list[float]]:
    rng = random.Random(seed)
    a = [round(rng.uniform(-1.0, 1.0), 3) for _ in range(m * k)]
    b = [round(rng.uniform(-1.0, 1.0), 3) for _ in range(k * n)]
    return a, b


def reference_gemm(a: list[float], b: list[float], m: int, n: int, k: int) -> list[float]:
    c = [0.0] * (m * n)
    for r in range(m):
        rb = r * k
        cb = r * n
        for col in range(n):
            acc = 0.0
            for kk in range(k):
                acc += a[rb + kk] * b[kk * n + col]
            c[cb + col] = acc
    return c


def pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _artifact(blob_ref: str, entry: str, target: str) -> dict[str, Any]:
    arch = {
        "nvidia/h100_sxm": "sm_90a",
        "nvidia/h200_sxm": "sm_90a",
        "nvidia/b200_sxm": "sm_100a",
        "nvidia/b300_sxm": "sm_103a",
    }.get(target, "sm_100a")
    return {
        "format": "cubin",
        "blob_ref": blob_ref,
        "entry": entry,
        "toolchain": {"compiler": "nvcc", "version": "13.2", "flags": ["-O3", f"-arch={arch}"]},
    }


def _launch(m: int, n: int, k: int, cfg: tuple[int, int, int, int]) -> dict[str, Any]:
    tm, tn, bx, by = cfg
    return {
        "grid": [(n + tn - 1) // tn, (m + tm - 1) // tm, 1],
        "block": [bx, by, 1],
        "args": ["buf:A", "buf:B", "buf:C", {"i64": m}, {"i64": n}, {"i64": k}],
    }


def run_offline_selftest() -> int:
    here = Path(__file__).resolve().parent.parent
    assert parse_cfg((here / "starter" / "kernel.cu").read_text(encoding="utf-8")) == (32, 32, 16, 16)
    assert parse_cfg((here / "solution" / "kernel.cu").read_text(encoding="utf-8")) == (32, 32, 16, 16)
    a, b = make_inputs(5, 7, 9, seed=42)
    c = reference_gemm(a, b, 5, 7, 9)
    assert len(c) == 35 and all(math.isfinite(v) for v in c)
    print("Task 03 (tiled-gemm-smem) offline self-test PASSED.")
    return 0


def _import_tsim_client():
    try:
        import tsim_client  # type: ignore
        return tsim_client
    except ImportError:
        raise SystemExit(
            "tsim_client not installed. Run: pip install https://sim.theoric.com/sdk/tsim_client-0.1.0-py3-none-any.whl"
        )


def grade_live(args: argparse.Namespace) -> int:
    tc = _import_tsim_client()
    client = tc.TSimClient(url=args.url, transport=args.transport, api_key=args.api_key)
    cand_src = Path(args.candidate).read_text(encoding="utf-8")
    base_src = Path(args.baseline).read_text(encoding="utf-8")
    cand_cfg = parse_cfg(cand_src)
    base_cfg = parse_cfg(base_src)

    report: dict[str, Any] = {
        "task": "03-tiled-gemm-smem",
        "target": args.target,
        "stage1": [],
        "stage2_symbolic": None,
        "stage2_timing": None,
        "passed": False,
        "speedup": 0.0,
        "reward": 0.0,
    }

    def finish(rc: int) -> int:
        if args.reward_out:
            Path(args.reward_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.reward_out).write_text(f"{report['reward']:.6f}\n", encoding="utf-8")
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return rc

    cand_comp = client.compile(language="cuda", source=cand_src, target=args.target, entry=ENTRY, flags=["-O3"])
    if cand_comp.get("status") != "ok":
        report["error"] = f"candidate compile failed: {cand_comp}"
        return finish(1)
    base_comp = client.compile(language="cuda", source=base_src, target=args.target, entry=ENTRY, flags=["-O3"])
    if base_comp.get("status") != "ok":
        report["error"] = f"baseline compile failed: {base_comp}"
        return finish(1)

    for m, n, k in STAGE1_SHAPES:
        a, b = make_inputs(m, n, k, seed=m * 10000 + n * 100 + k)
        exp = reference_gemm(a, b, m, n, k)
        req1 = {
            "job_id": f"harbor-gemm-s1-{m}x{n}x{k}",
            "target": args.target,
            "artifact": _artifact(cand_comp["blob_ref"], cand_comp["entry_symbol"], args.target),
            "buffers": {
                "A": {"blob_ref": client.ensure_blob_bytes(pack_f32(a))["ref"], "dtype": "fp32", "shape": [m, k], "access": "ro"},
                "B": {"blob_ref": client.ensure_blob_bytes(pack_f32(b))["ref"], "dtype": "fp32", "shape": [k, n], "access": "ro"},
                "C": {"dtype": "fp32", "shape": [m, n], "access": "wo"},
            },
            "cases": [{"case_id": f"{m}x{n}x{k}", "launches": [_launch(m, n, k, cand_cfg)]}],
            "protocol": {"mode": "verify_and_time", "cache_state": "cold_l2", "replay_count": 1},
            "verification": {
                "comparator": "allclose",
                "rtol": 1e-3,
                "atol": 1e-3,
                "expected_outputs": {"C": client.ensure_blob_bytes(pack_f32(exp))["ref"]},
                "required_outputs": ["C"],
            },
            "diagnostics": {"level": "summary", "top_k": 3},
            "limits": {"timeout_ms": 30000},
        }
        resp1 = client.evaluate(req1)
        c0 = (resp1.get("cases") or [{}])[0]
        corr = c0.get("correctness") or {}
        ok = resp1.get("status") == "ok" and c0.get("status") == "ok" and bool(corr.get("passed"))
        report["stage1"].append({"shape": [m, n, k], "status": c0.get("status"), "passed": ok, "max_abs_err": corr.get("max_abs_err")})
        if not ok:
            report["error"] = f"Stage 1 failed on {(m, n, k)}"
            return finish(1)

    m2, n2, k2 = STAGE2_SHAPE

    def make_s2(comp, cfg, tag):
        return {
            "job_id": f"harbor-gemm-s2-{tag}",
            "target": args.target,
            "artifact": _artifact(comp["blob_ref"], comp["entry_symbol"], args.target),
            "buffers": {
                "A": {"dtype": "fp32", "shape": [m2, k2], "access": "ro"},
                "B": {"dtype": "fp32", "shape": [k2, n2], "access": "ro"},
                "C": {"dtype": "fp32", "shape": [m2, n2], "access": "wo"},
            },
            "cases": [{"case_id": f"{m2}x{n2}x{k2}", "launches": [_launch(m2, n2, k2, cfg)]}],
            "protocol": {"mode": "timing_only", "cache_state": "cold_l2", "replay_count": 1},
            "diagnostics": {"level": "instruction_hotspots", "top_k": 3},
            "limits": {"timeout_ms": 60000},
        }

    cand_s2 = make_s2(cand_comp, cand_cfg, "cand")
    base_s2 = make_s2(base_comp, base_cfg, "base")

    sym_resp = client.evaluate_symbolic(
        cand_s2,
        mode=args.symbolic_mode,
        sampled_cta_budget=args.sampled_cta_budget,
        input_ranges=[tc.input_range("A", -1.0, 1.0), tc.input_range("B", -1.0, 1.0)],
        reference=tc.symbolic_reference(
            ref_artifact=_artifact(base_comp["blob_ref"], base_comp["entry_symbol"], args.target),
            ref_launch=_launch(m2, n2, k2, base_cfg),
        ),
    )
    sym_summary = tc.summarize_symbolic_verdict(sym_resp)[0]
    report["stage2_symbolic"] = sym_summary
    if args.symbolic_mode == "safety_only":
        sym_ok = sym_resp.get("status") == "ok" and sym_summary.get("status") == "ok" and bool(sym_summary.get("safety_proved"))
    elif args.symbolic_mode == "sampled_cta":
        sym_ok = sym_resp.get("status") == "ok" and sym_summary.get("status") == "ok" and bool(sym_summary.get("passed")) and int(sym_summary.get("sampled_ctas_verified") or 0) > 0
    else:
        sym_ok = sym_resp.get("status") == "ok" and sym_summary.get("status") == "ok" and bool(sym_summary.get("safety_proved")) and bool(sym_summary.get("passed"))
    if not sym_ok:
        report["error"] = f"Stage 2 symbolic verification ({args.symbolic_mode}) failed"
        return finish(1)

    cand_t = client.evaluate(cand_s2)
    base_t = client.evaluate(base_s2)
    cand_c = (cand_t.get("cases") or [{}])[0]
    base_c = (base_t.get("cases") or [{}])[0]
    if cand_t.get("status") != "ok" or cand_c.get("status") != "ok":
        report["error"] = f"Stage 2 candidate timing failed: {cand_c}"
        return finish(1)
    if base_t.get("status") != "ok" or base_c.get("status") != "ok":
        report["error"] = f"Stage 2 baseline timing failed: {base_c}"
        return finish(1)

    cand_us = float(cand_c["timing"]["latency_us"] or cand_c["timing"]["cycles"])
    base_us = float(base_c["timing"]["latency_us"] or base_c["timing"]["cycles"])
    speedup = base_us / cand_us if cand_us > 0 else 0.0
    report["stage2_timing"] = {
        "shape": [m2, n2, k2],
        "baseline_us": base_us,
        "candidate_us": cand_us,
        "speedup": round(speedup, 4),
        "candidate_bottleneck": (cand_c.get("diagnostics") or {}).get("bottleneck"),
    }
    report["passed"] = True
    report["speedup"] = round(speedup, 4)
    report["reward"] = round(speedup, 6) if speedup >= args.min_speedup else 0.0
    return finish(0)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Harbor zero-GPU TSim verifier for Tiled GEMM.")
    p.add_argument("--offline-selftest", action="store_true")
    p.add_argument("--candidate", default="/workspace/kernel.cu")
    p.add_argument("--baseline", default="/opt/baseline/kernel.cu")
    p.add_argument("--target", default=os.environ.get("TSIM_TARGET", "nvidia/b200_sxm"))
    p.add_argument("--url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--transport", default=os.environ.get("TSIM_TRANSPORT", "http"), choices=["http", "cli", "auto"])
    p.add_argument("--symbolic-mode", default="sampled_cta", choices=["safety_only", "sampled_cta", "full_symbolic"])
    p.add_argument("--sampled-cta-budget", type=int, default=4)
    p.add_argument("--min-speedup", type=float, default=1.0)
    p.add_argument("--reward-out", default=None)
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)
    if args.offline_selftest:
        return run_offline_selftest()
    return grade_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
