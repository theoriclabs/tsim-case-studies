#!/usr/bin/env python3
"""Zero-GPU Harbor RL verifier for Triton 3.x Row Softmax (CPU AOT-compiled via TSim)."""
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

ENTRY = "row_softmax"
STAGE1_CASES = ((5, 77, 128), (8, 257, 512))
STAGE2_CASE = (1024, 4096, 4096)


def parse_num_warps(src: str, default: int = 4) -> int:
    m = re.search(r"^\s*TSIM_NUM_WARPS\s*=\s*(\d+)\b", src, re.MULTILINE)
    val = int(m.group(1)) if m else default
    if val not in (1, 2, 4, 8, 16):
        raise ValueError(f"TSIM_NUM_WARPS must be one of (1, 2, 4, 8, 16), got {val}")
    return val


def make_input(rows: int, cols: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [round(rng.uniform(-4.0, 4.0), 4) for _ in range(rows * cols)]


def reference_softmax(x: list[float], rows: int, cols: int) -> list[float]:
    out = [0.0] * (rows * cols)
    for r in range(rows):
        base = r * cols
        m = max(x[base : base + cols])
        exps = [math.exp(x[base + c] - m) for c in range(cols)]
        s = sum(exps)
        for c in range(cols):
            out[base + c] = exps[c] / s
    return out


def pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _triton_artifact(comp: dict[str, Any]) -> dict[str, Any]:
    return {
        "format": "cubin",
        "blob_ref": comp["blob_ref"],
        "entry": comp["entry_symbol"],
        "toolchain": {"compiler": "triton", "version": "3.9", "flags": []},
    }


def _triton_launch(rows: int, cols: int, num_warps: int, comp: dict[str, Any]) -> dict[str, Any]:
    # Triton 3.9 ABI appends 2 trailing 64-bit scratch pointers (global_scratch, profile_scratch)
    args: list[Any] = ["buf:x", "buf:out", {"i64": cols}, {"u64": 0}, {"u64": 0}]
    launch: dict[str, Any] = {
        "grid": [rows, 1, 1],
        "block": [num_warps * 32, 1, 1],
        "args": args,
    }
    smem = int(comp.get("smem_bytes") or 0)
    if smem > 0:
        launch["shared_mem_bytes"] = smem
    return launch


def run_offline_selftest() -> int:
    here = Path(__file__).resolve().parent.parent
    assert parse_num_warps((here / "starter" / "kernel.py").read_text(encoding="utf-8")) == 1
    assert parse_num_warps((here / "solution" / "kernel.py").read_text(encoding="utf-8")) == 8
    for rows, cols, _ in STAGE1_CASES:
        x = make_input(rows, cols, seed=rows * 1000 + cols)
        y = reference_softmax(x, rows, cols)
        for r in range(rows):
            row_sum = sum(y[r * cols : (r + 1) * cols])
            assert abs(row_sum - 1.0) < 1e-6
    print("Task 04 (triton-row-softmax) offline self-test PASSED.")
    return 0


def _import_tsim_client():
    try:
        import tsim_client  # type: ignore
        return tsim_client
    except ImportError:
        raise SystemExit(
            "tsim_client not installed. Run: pip install https://sim.theoric.com/sdk/tsim_client-0.1.0-py3-none-any.whl"
        )


def _compile_triton(client, src: str, target: str, block_size: int, num_warps: int) -> dict[str, Any]:
    return client.compile(
        language="triton",
        source=src,
        target=target,
        entry=ENTRY,
        triton_signature={"x_ptr": "*fp32", "out_ptr": "*fp32", "n_cols": "i64"},
        triton_constants={"BLOCK_SIZE": block_size},
        triton_options={"num_warps": num_warps},
    )


def grade_live(args: argparse.Namespace) -> int:
    tc = _import_tsim_client()
    client = tc.TSimClient(url=args.url, transport=args.transport, api_key=args.api_key)
    cand_src = Path(args.candidate).read_text(encoding="utf-8")
    base_src = Path(args.baseline).read_text(encoding="utf-8")
    cand_nw = parse_num_warps(cand_src)
    base_nw = parse_num_warps(base_src)

    report: dict[str, Any] = {
        "task": "04-triton-row-softmax",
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

    for rows, cols, block_size in STAGE1_CASES:
        comp = _compile_triton(client, cand_src, args.target, block_size, cand_nw)
        if comp.get("status") != "ok":
            report["error"] = f"Stage 1 Triton compile failed (BLOCK_SIZE={block_size}): {comp}"
            return finish(1)
        x = make_input(rows, cols, seed=rows * 1000 + cols)
        exp = reference_softmax(x, rows, cols)
        req1 = {
            "job_id": f"harbor-triton-s1-{rows}x{cols}",
            "target": args.target,
            "artifact": _triton_artifact(comp),
            "buffers": {
                "x": {"blob_ref": client.ensure_blob_bytes(pack_f32(x))["ref"], "dtype": "fp32", "shape": [rows, cols], "access": "ro"},
                "out": {"dtype": "fp32", "shape": [rows, cols], "access": "wo"},
            },
            "cases": [{"case_id": f"{rows}x{cols}", "launches": [_triton_launch(rows, cols, cand_nw, comp)]}],
            "protocol": {"mode": "verify_and_time", "cache_state": "cold_l2", "replay_count": 1},
            "verification": {
                "comparator": "allclose",
                "rtol": 1e-4,
                "atol": 1e-4,
                "expected_outputs": {"out": client.ensure_blob_bytes(pack_f32(exp))["ref"]},
                "required_outputs": ["out"],
            },
            "diagnostics": {"level": "summary", "top_k": 3},
            "limits": {"timeout_ms": 30000},
        }
        resp1 = client.evaluate(req1)
        c0 = (resp1.get("cases") or [{}])[0]
        corr = c0.get("correctness") or {}
        ok = resp1.get("status") == "ok" and c0.get("status") == "ok" and bool(corr.get("passed"))
        report["stage1"].append({"shape": [rows, cols], "block_size": block_size, "status": c0.get("status"), "passed": ok, "max_abs_err": corr.get("max_abs_err")})
        if not ok:
            report["error"] = f"Stage 1 failed on {(rows, cols)}: {c0}"
            return finish(1)

    rows2, cols2, bs2 = STAGE2_CASE
    cand_comp2 = _compile_triton(client, cand_src, args.target, bs2, cand_nw)
    if cand_comp2.get("status") != "ok":
        report["error"] = f"Stage 2 candidate Triton compile failed: {cand_comp2}"
        return finish(1)
    base_comp2 = _compile_triton(client, base_src, args.target, bs2, base_nw)
    if base_comp2.get("status") != "ok":
        report["error"] = f"Stage 2 baseline Triton compile failed: {base_comp2}"
        return finish(1)

    def make_s2(comp, nw, tag):
        return {
            "job_id": f"harbor-triton-s2-{tag}",
            "target": args.target,
            "artifact": _triton_artifact(comp),
            "buffers": {
                "x": {"dtype": "fp32", "shape": [rows2, cols2], "access": "ro"},
                "out": {"dtype": "fp32", "shape": [rows2, cols2], "access": "wo"},
            },
            "cases": [{"case_id": f"{rows2}x{cols2}", "launches": [_triton_launch(rows2, cols2, nw, comp)]}],
            "protocol": {"mode": "timing_only", "cache_state": "cold_l2", "replay_count": 1},
            "diagnostics": {"level": "instruction_hotspots", "top_k": 3},
            "limits": {"timeout_ms": 60000},
        }

    cand_s2 = make_s2(cand_comp2, cand_nw, "cand")
    base_s2 = make_s2(base_comp2, base_nw, "base")

    sym_resp = client.evaluate_symbolic(
        cand_s2,
        mode=args.symbolic_mode,
        sampled_cta_budget=args.sampled_cta_budget,
        input_ranges=[tc.input_range("x", -4.0, 4.0)],
        reference=tc.symbolic_reference(
            ref_artifact=_triton_artifact(base_comp2),
            ref_launch=_triton_launch(rows2, cols2, base_nw, base_comp2),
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
        "shape": [rows2, cols2],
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
    p = argparse.ArgumentParser(description="Harbor zero-GPU TSim verifier for Triton Row Softmax.")
    p.add_argument("--offline-selftest", action="store_true")
    p.add_argument("--candidate", default="/workspace/kernel.py")
    p.add_argument("--baseline", default="/opt/baseline/kernel.py")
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
