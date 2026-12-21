#!/usr/bin/env python3
"""Zero-GPU Harbor RL verifier using TSim's 2-stage + symbolic_verification grading pattern.

Stage 1: Concrete `verify_and_time` on small + odd/tail shapes ((4, 77), (8, 257)).
Stage 2: Full-scale `timing_only` + `symbolic_verification` (sampled_cta) at (4096, 4096).

Uses Python 3.9+ stdlib + `tsim_client` only (zero CUDA, PyTorch, or NumPy dependencies).
"""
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

ENTRY = "fused_residual_rmsnorm"
EPS = 1e-5
STAGE1_SHAPES = ((4, 77), (8, 257))
STAGE2_SHAPE = (4096, 4096)


def parse_block_x(cuda_source: str, default: int = 256) -> int:
    m = re.search(r"^\s*#\s*define\s+TSIM_BLOCK_X\s+(\d+)\b", cuda_source, re.MULTILINE)
    if not m:
        return default
    val = int(m.group(1))
    if val < 32 or val > 1024 or (val % 32) != 0:
        raise ValueError(f"TSIM_BLOCK_X must be a multiple of 32 in [32, 1024], got {val}")
    return val


def make_inputs(rows: int, hidden: int, seed: int) -> tuple[list[float], list[float], list[float]]:
    rng = random.Random(seed)
    x = [round(rng.uniform(-1.5, 1.5), 4) for _ in range(rows * hidden)]
    residual = [round(rng.uniform(-1.5, 1.5), 4) for _ in range(rows * hidden)]
    weight = [round(rng.uniform(0.5, 1.5), 4) for _ in range(hidden)]
    return x, residual, weight


def reference_fused_residual_rmsnorm(
    x: list[float],
    residual: list[float],
    weight: list[float],
    rows: int,
    hidden: int,
    eps: float = EPS,
) -> tuple[list[float], list[float]]:
    out = [0.0] * (rows * hidden)
    res_out = [0.0] * (rows * hidden)
    for r in range(rows):
        base = r * hidden
        sq = 0.0
        for c in range(hidden):
            h = x[base + c] + residual[base + c]
            res_out[base + c] = h
            sq += h * h
        inv_rms = 1.0 / math.sqrt(sq / float(hidden) + eps)
        for c in range(hidden):
            out[base + c] = res_out[base + c] * inv_rms * weight[c]
    return out, res_out


def pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _artifact(blob_ref: str, entry: str, target: str) -> dict[str, Any]:
    arch_map = {
        "nvidia/h100_sxm": "sm_90a",
        "nvidia/h200_sxm": "sm_90a",
        "nvidia/b200_sxm": "sm_100a",
        "nvidia/b300_sxm": "sm_103a",
    }
    arch = arch_map.get(target, "sm_100a")
    return {
        "format": "cubin",
        "blob_ref": blob_ref,
        "entry": entry,
        "toolchain": {"compiler": "nvcc", "version": "13.2", "flags": ["-O3", "--use_fast_math", f"-arch={arch}"]},
    }


def _launch(rows: int, hidden: int, block_x: int) -> dict[str, Any]:
    return {
        "grid": [rows, 1, 1],
        "block": [block_x, 1, 1],
        "args": [
            "buf:x",
            "buf:residual",
            "buf:weight",
            "buf:out",
            "buf:residual_out",
            {"i64": rows},
            {"i64": hidden},
            {"f32": EPS},
        ],
    }


def build_stage1_request(
    *,
    target: str,
    cubin_ref: str,
    entry: str,
    block_x: int,
    rows: int,
    hidden: int,
    refs: dict[str, str],
) -> dict[str, Any]:
    return {
        "job_id": f"harbor-stage1-{rows}x{hidden}",
        "target": target,
        "artifact": _artifact(cubin_ref, entry, target),
        "buffers": {
            "x": {"blob_ref": refs["x"], "dtype": "fp32", "shape": [rows, hidden], "access": "ro"},
            "residual": {"blob_ref": refs["residual"], "dtype": "fp32", "shape": [rows, hidden], "access": "ro"},
            "weight": {"blob_ref": refs["weight"], "dtype": "fp32", "shape": [hidden], "access": "ro"},
            "out": {"dtype": "fp32", "shape": [rows, hidden], "access": "wo"},
            "residual_out": {"dtype": "fp32", "shape": [rows, hidden], "access": "wo"},
        },
        "cases": [{"case_id": f"{rows}x{hidden}", "launches": [_launch(rows, hidden, block_x)]}],
        "protocol": {"mode": "verify_and_time", "cache_state": "cold_l2", "replay_count": 1},
        "verification": {
            "comparator": "allclose",
            "rtol": 1e-4,
            "atol": 1e-4,
            "expected_outputs": {"out": refs["out"], "residual_out": refs["residual_out"]},
            "required_outputs": ["out", "residual_out"],
        },
        "diagnostics": {"level": "summary", "top_k": 5},
        "limits": {"timeout_ms": 30000},
    }


def build_stage2_request(
    *,
    target: str,
    cubin_ref: str,
    entry: str,
    block_x: int,
    rows: int,
    hidden: int,
) -> dict[str, Any]:
    return {
        "job_id": f"harbor-stage2-{rows}x{hidden}",
        "target": target,
        "artifact": _artifact(cubin_ref, entry, target),
        "buffers": {
            "x": {"dtype": "fp32", "shape": [rows, hidden], "access": "ro"},
            "residual": {"dtype": "fp32", "shape": [rows, hidden], "access": "ro"},
            "weight": {"dtype": "fp32", "shape": [hidden], "access": "ro"},
            "out": {"dtype": "fp32", "shape": [rows, hidden], "access": "wo"},
            "residual_out": {"dtype": "fp32", "shape": [rows, hidden], "access": "wo"},
        },
        "cases": [{"case_id": f"{rows}x{hidden}", "launches": [_launch(rows, hidden, block_x)]}],
        "protocol": {"mode": "timing_only", "cache_state": "cold_l2", "replay_count": 1},
        "diagnostics": {"level": "instruction_hotspots", "top_k": 5},
        "limits": {"timeout_ms": 60000},
    }


def run_offline_selftest() -> int:
    here = Path(__file__).resolve().parent.parent
    starter_src = (here / "starter" / "kernel.cu").read_text(encoding="utf-8")
    sol_src = (here / "solution" / "kernel.cu").read_text(encoding="utf-8")
    assert parse_block_x(starter_src) == 32
    assert parse_block_x(sol_src) == 256

    for rows, hidden in STAGE1_SHAPES:
        x, res, w = make_inputs(rows, hidden, seed=rows * 1000 + hidden)
        out, res_out = reference_fused_residual_rmsnorm(x, res, w, rows, hidden)
        assert len(out) == rows * hidden and len(res_out) == rows * hidden
        assert all(math.isfinite(v) for v in out)
        assert all(math.isfinite(v) for v in res_out)
        # Verify RMS of normalized unweighted row is ~1.0
        for r in range(rows):
            base = r * hidden
            norm_sq = sum((out[base + c] / w[c]) ** 2 for c in range(hidden)) / hidden
            assert abs(norm_sq - 1.0) < 1e-3, f"unexpected normalized RMS^2={norm_sq}"

    dummy_ref = "sha256:" + "a" * 64
    s1 = build_stage1_request(
        target="nvidia/b200_sxm",
        cubin_ref=dummy_ref,
        entry=ENTRY,
        block_x=256,
        rows=4,
        hidden=77,
        refs={k: dummy_ref for k in ("x", "residual", "weight", "out", "residual_out")},
    )
    s2 = build_stage2_request(
        target="nvidia/b200_sxm",
        cubin_ref=dummy_ref,
        entry=ENTRY,
        block_x=256,
        rows=STAGE2_SHAPE[0],
        hidden=STAGE2_SHAPE[1],
    )
    assert s1["protocol"]["mode"] == "verify_and_time"
    assert s2["protocol"]["mode"] == "timing_only"
    assert s2["buffers"]["out"]["shape"] == [4096, 4096]
    print("Harbor TSim template offline self-test PASSED (Stage 1 reference math + Stage 1/2 payloads valid).")
    return 0


def _import_tsim_client():
    try:
        import tsim_client  # type: ignore
        return tsim_client
    except ImportError:
        # Allow local checkout fallback if tsim-client wheel isn't pip-installed yet
        for candidate in (
            Path(__file__).resolve().parents[2] / "01-inference-optimization",
            Path.cwd(),
        ):
            if (candidate / "tsim_client.py").is_file():
                sys.path.insert(0, str(candidate))
                import tsim_client  # type: ignore
                return tsim_client
        raise SystemExit(
            "tsim_client not installed. Run: pip install https://sim.theoric.com/sdk/tsim_client-0.1.0-py3-none-any.whl"
        )


def grade_live(args: argparse.Namespace) -> int:
    tc = _import_tsim_client()
    client = tc.TSimClient(
        url=args.url,
        transport=args.transport,
        api_key=args.api_key,
    )

    cand_src = Path(args.candidate).read_text(encoding="utf-8")
    base_src = Path(args.baseline).read_text(encoding="utf-8")
    cand_bx = parse_block_x(cand_src)
    base_bx = parse_block_x(base_src)

    report: dict[str, Any] = {
        "target": args.target,
        "candidate": str(args.candidate),
        "baseline": str(args.baseline),
        "stage1": [],
        "stage2_symbolic": None,
        "stage2_timing": None,
        "passed": False,
        "speedup": 0.0,
        "reward": 0.0,
    }

    def finish(exit_code: int) -> int:
        if args.reward_out:
            Path(args.reward_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.reward_out).write_text(f"{report['reward']:.6f}\n", encoding="utf-8")
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return exit_code

    cand_comp = client.compile(
        language="cuda",
        source=cand_src,
        target=args.target,
        entry=ENTRY,
        flags=["-O3", "--use_fast_math"],
    )
    if cand_comp.get("status") != "ok":
        report["error"] = f"candidate compile failed: {cand_comp}"
        return finish(1)
    base_comp = client.compile(
        language="cuda",
        source=base_src,
        target=args.target,
        entry=ENTRY,
        flags=["-O3", "--use_fast_math"],
    )
    if base_comp.get("status") != "ok":
        report["error"] = f"baseline compile failed: {base_comp}"
        return finish(1)

    # Stage 1: Concrete verify_and_time on small + odd/tail shapes
    for rows, hidden in STAGE1_SHAPES:
        x, res, w = make_inputs(rows, hidden, seed=rows * 1000 + hidden)
        exp_out, exp_res = reference_fused_residual_rmsnorm(x, res, w, rows, hidden)
        refs = {
            "x": client.ensure_blob_bytes(pack_f32(x))["ref"],
            "residual": client.ensure_blob_bytes(pack_f32(res))["ref"],
            "weight": client.ensure_blob_bytes(pack_f32(w))["ref"],
            "out": client.ensure_blob_bytes(pack_f32(exp_out))["ref"],
            "residual_out": client.ensure_blob_bytes(pack_f32(exp_res))["ref"],
        }
        req1 = build_stage1_request(
            target=args.target,
            cubin_ref=cand_comp["blob_ref"],
            entry=cand_comp["entry_symbol"],
            block_x=cand_bx,
            rows=rows,
            hidden=hidden,
            refs=refs,
        )
        resp1 = client.evaluate(req1)
        c0 = (resp1.get("cases") or [{}])[0]
        corr = c0.get("correctness") or {}
        ok = resp1.get("status") == "ok" and c0.get("status") == "ok" and bool(corr.get("passed"))
        report["stage1"].append({
            "shape": [rows, hidden],
            "status": c0.get("status"),
            "passed": ok,
            "max_abs_err": corr.get("max_abs_err"),
            "max_rel_err": corr.get("max_rel_err"),
            "error_message": c0.get("error_message"),
        })
        if not ok:
            report["error"] = f"Stage 1 failed on shape {(rows, hidden)}"
            return finish(1)

    # Stage 2a: Full-scale zero-buffer symbolic verification (sampled_cta against baseline cubin)
    rows2, hidden2 = STAGE2_SHAPE
    cand_s2 = build_stage2_request(
        target=args.target,
        cubin_ref=cand_comp["blob_ref"],
        entry=cand_comp["entry_symbol"],
        block_x=cand_bx,
        rows=rows2,
        hidden=hidden2,
    )
    base_s2 = build_stage2_request(
        target=args.target,
        cubin_ref=base_comp["blob_ref"],
        entry=base_comp["entry_symbol"],
        block_x=base_bx,
        rows=rows2,
        hidden=hidden2,
    )

    if hasattr(client, "evaluate_symbolic"):
        sym_resp = client.evaluate_symbolic(
            cand_s2,
            mode=args.symbolic_mode,
            sampled_cta_budget=args.sampled_cta_budget,
            input_ranges=[
                tc.input_range("x", -1.5, 1.5),
                tc.input_range("residual", -1.5, 1.5),
                tc.input_range("weight", 0.5, 1.5),
            ],
            reference=tc.symbolic_reference(
                ref_artifact=_artifact(base_comp["blob_ref"], base_comp["entry_symbol"], args.target),
                ref_launch=_launch(rows2, hidden2, base_bx),
            ),
        )
        sym_summary = tc.summarize_symbolic_verdict(sym_resp)[0]
        report["stage2_symbolic"] = sym_summary
        if args.symbolic_mode == "safety_only":
            sym_ok = sym_resp.get("status") == "ok" and sym_summary.get("status") == "ok" and bool(sym_summary.get("safety_proved"))
        elif args.symbolic_mode == "sampled_cta":
            sym_ok = (
                sym_resp.get("status") == "ok"
                and sym_summary.get("status") == "ok"
                and bool(sym_summary.get("passed"))
                and int(sym_summary.get("sampled_ctas_verified") or 0) > 0
            )
        else:
            sym_ok = (
                sym_resp.get("status") == "ok"
                and sym_summary.get("status") == "ok"
                and bool(sym_summary.get("safety_proved"))
                and bool(sym_summary.get("passed"))
            )
        if not sym_ok:
            report["error"] = f"Stage 2 symbolic verification ({args.symbolic_mode}) failed"
            return finish(1)

    # Stage 2b: Full-scale calibrated timing_only benchmark (candidate vs baseline, 0.000% CV)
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
        "shape": [rows2, hidden2],
        "baseline_us": base_us,
        "candidate_us": cand_us,
        "baseline_cycles": base_c["timing"]["cycles"],
        "candidate_cycles": cand_c["timing"]["cycles"],
        "speedup": round(speedup, 4),
        "candidate_bottleneck": (cand_c.get("diagnostics") or {}).get("bottleneck"),
        "candidate_hot_instructions": ((cand_c.get("diagnostics") or {}).get("hot_instructions") or [])[:3],
    }
    report["passed"] = True
    report["speedup"] = round(speedup, 4)
    # Standard binary + continuous reward (1.0 when correct and >= threshold, else 0.0)
    report["reward"] = round(speedup, 6) if speedup >= args.min_speedup else 0.0
    return finish(0)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Harbor zero-GPU TSim verifier (2-stage concrete + full-scale symbolic/timing).")
    p.add_argument("--offline-selftest", action="store_true", help="Validate reference math & payload shapes offline.")
    p.add_argument("--candidate", default="/workspace/kernel.cu", help="Path to candidate CUDA kernel.")
    p.add_argument("--baseline", default="/opt/baseline/kernel.cu", help="Path to reference/baseline CUDA kernel.")
    p.add_argument("--target", default=os.environ.get("TSIM_TARGET", "nvidia/b200_sxm"), help="TSim hardware target ID.")
    p.add_argument("--url", default=None, help="TSim API URL (default: $TSIM_API_URL or https://api.sim.theoric.com).")
    p.add_argument("--api-key", default=None, help="TSim Bearer API key (default: $TSIM_API_KEY).")
    p.add_argument("--transport", default=os.environ.get("TSIM_TRANSPORT", "http"), choices=["http", "cli", "auto"])
    p.add_argument("--symbolic-mode", default="sampled_cta", choices=["safety_only", "sampled_cta", "full_symbolic"])
    p.add_argument("--sampled-cta-budget", type=int, default=8)
    p.add_argument("--min-speedup", type=float, default=1.0, help="Minimum speedup for nonzero reward (default: 1.0).")
    p.add_argument("--reward-out", default=None, help="Optional Harbor reward.txt output path.")
    p.add_argument("--json-out", default=None, help="Optional full JSON grade report path.")
    args = p.parse_args(argv)
    if args.offline_selftest:
        return run_offline_selftest()
    return grade_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
