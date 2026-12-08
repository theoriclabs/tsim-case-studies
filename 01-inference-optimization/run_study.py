#!/usr/bin/env python3
"""Phase 4 Unattended Autonomous CPU Kernel Optimization Campaigns against a TSim API.

Runs 100% on CPU (`CUDA_VISIBLE_DEVICES=""`) with zero GPU driver required:
  1. Compiles every candidate CUDA C++ kernel offline on live Railway `POST /v2/compile` for the selected target.
  2. Runs a concrete numerical correctness gate (`verify_and_time`, `allclose`) on TSim against
     an exact CPU reference before accepting any candidate.
  3. Evaluates full LLM-scale forward-pass layer shapes (`timing_only`, `cold_l2`, `instruction_hotspots`):
       - Task 1 (`llm_rmsnorm_d4096`):    Fused Residual Add + RMSNorm (`B=32, D=4096`, Llama-3/Qwen hidden dim) — 16 rounds
       - Task 2 (`llm_swiglu_d14336`):    Fused SwiGLU Activation (`B=16, D_ff=14336`, Llama-3 8B FFN width) — 12 rounds
       - Task 3 (`llm_proj_gemm`):        Decode-Batch Projection GEMM (`M=16, N=256, K=512`) — 12 rounds
       - Task 4 (`llm_multilaunch_layer`): End-to-end 3-op multi-launch forward layer (Baseline vs Winning chain)
  4. Writes full campaign history (`docs/benchmarks/campaign_results.json`, `campaign_results.md`)
     and SHA-256-locked pre-registered `.cubin` predictions (`docs/benchmarks/preregistered_campaign_predictions.json`)
     ready for Phase 5 physical H200 verification (`scripts/compute_h200_verify.py`).
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import math
import os
import random
import struct
import time
from pathlib import Path
from typing import Any

from tsim_client import TSimClient
from sim_cuda_capture import TorchLayerCapture


# ---------------------------------------------------------------------------
# Deterministic CPU reference generators (zero PyTorch/CUDA dependency!)
# ---------------------------------------------------------------------------

def gen_f32_vec(n: int, seed: int, scale: float = 0.25) -> tuple[list[float], bytes]:
    rng = random.Random(seed)
    vals = [(rng.random() * 2.0 - 1.0) * scale for _ in range(n)]
    return vals, struct.pack(f"<{n}f", *vals)


def ref_fused_res_rmsnorm(x: list[float], res: list[float], w: list[float], rows: int, cols: int, eps: float = 1e-6) -> bytes:
    out = [0.0] * (rows * cols)
    for r in range(rows):
        base = r * cols
        sq = 0.0
        for c in range(cols):
            v = x[base + c] + res[base + c]
            out[base + c] = v
            sq += v * v
        inv = 1.0 / math.sqrt(sq / cols + eps)
        for c in range(cols):
            out[base + c] = out[base + c] * inv * w[c]
    return struct.pack(f"<{len(out)}f", *out)


def ref_swiglu(gate: list[float], up: list[float]) -> bytes:
    out = []
    for g, u in zip(gate, up):
        sig = 1.0 / (1.0 + math.exp(-g))
        out.append((g * sig) * u)
    return struct.pack(f"<{len(out)}f", *out)


def ref_gemm_nt(a: list[float], b_nt: list[float], m: int, n: int, k: int) -> bytes:
    """C[m, n] = A[m, k] @ B[n, k]^T (row-major)."""
    out = [0.0] * (m * n)
    for i in range(m):
        for j in range(n):
            acc = 0.0
            ai = i * k
            bj = j * k
            for kk in range(k):
                acc += a[ai + kk] * b_nt[bj + kk]
            out[i * n + j] = acc
    return struct.pack(f"<{len(out)}f", *out)


def load_candidates(target: str, task: str) -> list[dict[str, Any]]:
    kernels = Path(__file__).resolve().parent / "kernels"
    chip = target.split("/")[1].removesuffix("_sxm")
    index = json.loads((kernels / "index.json").read_text())
    candidates = []
    for row in index[chip][task]:
        source = (kernels / row["source_file"]).read_text()
        if hashlib.sha256(source.encode()).hexdigest() != row["source_sha256"]:
            raise ValueError(f"Candidate source has changed: {row['source_file']}")
        candidates.append({**row, "source": source})
    return candidates


def run_task_campaign(
    client: TSimClient,
    *,
    task_name: str,
    target: str,
    candidates: list[dict[str, Any]],
    verify_buffers: dict[str, Any],
    verify_expected: dict[str, str],
    verify_grid_fn: Any,
    verify_args: list[Any],
    full_buffers: dict[str, Any],
    full_args: list[Any],
    h200_buffers_spec: dict[str, Any],
    h200_args_spec: list[Any],
    run_tag: str,
    trace_dir: Path,
    workers: int = 4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    print(f"\n==================== CAMPAIGN: {task_name} ({len(candidates)} rounds, workers={workers}) ====================")

    trace_dir = trace_dir / task_name
    trace_dir.mkdir(parents=True, exist_ok=True)

    def eval_one(r_idx: int, cand: dict[str, Any]) -> dict[str, Any]:
        cid = cand["id"]
        t0 = time.perf_counter()
        c_client = TSimClient(url=client.url, transport="http", api_key=client.api_key)

        # Step 1: Offline CPU compile via live Railway POST /v2/compile
        comp = c_client.compile(
            language="cuda",
            source=cand["source"],
            target=target,
            entry=cand["entry"],
            flags=cand.get("flags") or ["-O3"],
        )
        if comp.get("status") != "ok":
            err = comp.get("error") or comp.get("ptxas_log") or "compile failed"
            return {"round": r_idx, "id": cid, "status": "compile_error", "error": err, "cand": cand}
        blob_ref = comp["blob_ref"]
        entry_sym = comp.get("entry_symbol") or cand["entry"]
        compile_ms = comp.get("compile_ms", 0)
        regs = comp.get("regs_per_thread")

        # Step 2: Numerical correctness gate on concrete small shape (`verify_and_time`, `allclose`)
        v_grid = verify_grid_fn(cand)
        v_req = {
            "job_id": f"camp_{run_tag}_{task_name}_{cid}_verify",
            "target": target,
            "artifact": {"format": "cubin", "blob_ref": blob_ref, "entry": entry_sym, "toolchain": {"compiler": "nvcc", "version": "12.9", "flags": cand.get("flags") or []}},
            "buffers": verify_buffers,
            "cases": [{
                "case_id": "verify",
                "launches": [{
                    "grid": v_grid,
                    "block": cand["block"],
                    "shared_mem_bytes": cand.get("shared_mem_bytes", 0),
                    "args": verify_args,
                }],
            }],
            "protocol": {"mode": "verify_and_time", "cache_state": "cold_l2", "replay_count": 1},
            "verification": {"comparator": "allclose", "rtol": 1e-2, "atol": 1e-2, "expected_outputs": verify_expected},
            "diagnostics": {"level": "none"},
            "limits": {"timeout_ms": 60000},
        }
        v_resp = c_client.evaluate(v_req)
        (trace_dir / f"{cid}.verify.json").write_text(json.dumps(v_resp, indent=2) + "\n")
        vc0 = (v_resp.get("cases") or [{}])[0]
        v_ok = v_resp.get("status") == "ok" and (vc0.get("correctness") or {}).get("passed") is True
        if not v_ok:
            reason = vc0.get("error_message") or (vc0.get("correctness") or {}).get("failure_reason") or (vc0.get("refusal") or {}).get("detail") or v_resp.get("status")
            return {"round": r_idx, "id": cid, "status": "verify_fail", "error": reason, "blob_ref": blob_ref, "cand": cand}

        # Step 3: Full LLM-scale timing & hotspot diagnostics (`timing_only`, `cold_l2`, `instruction_hotspots`)
        # Prefer payload-free omitted `ro` buffers when `omitted_full_buffers` is provided (3x faster!),
        # falling back automatically to concrete `full_buffers` only if Law 5 requires concrete data.
        def run_full(bufs: dict[str, Any], suffix: str = "") -> dict[str, Any]:
            f_req = {
                "job_id": f"camp_{run_tag}_{task_name}_{cid}_full{suffix}",
                "target": target,
                "artifact": {"format": "cubin", "blob_ref": blob_ref, "entry": entry_sym, "toolchain": {"compiler": "nvcc", "version": "12.9", "flags": cand.get("flags") or []}},
                "buffers": bufs,
                "cases": [{
                    "case_id": "full_llm_scale",
                    "launches": [{
                        "grid": cand["grid"],
                        "block": cand["block"],
                        "shared_mem_bytes": cand.get("shared_mem_bytes", 0),
                        "args": full_args,
                    }],
                }],
                "protocol": {"mode": "timing_only", "cache_state": "cold_l2", "replay_count": 1},
                "diagnostics": {"level": "instruction_hotspots", "top_k": 3},
                "limits": {"timeout_ms": 180000},
            }
            response = c_client.evaluate(f_req)
            (trace_dir / f"{cid}.timing{suffix}.json").write_text(json.dumps(response, indent=2) + "\n")
            return response

        try:
            use_omitted = ("warp_stream" not in cid) and (task_name.startswith("llm_decode_proj"))
            if use_omitted:
                omitted_bufs = {k: {kk: vv for kk, vv in v.items() if kk != "blob_ref"} for k, v in full_buffers.items()}
                f_resp = run_full(omitted_bufs, "_omit")
                fc0_try = (f_resp.get("cases") or [{}])[0]
                if f_resp.get("status") == "refused" and ((fc0_try.get("refusal") or {}).get("code") == "CONCRETE_INPUTS_REQUIRED"):
                    f_resp = run_full(full_buffers, "")
            else:
                f_resp = run_full(full_buffers, "")
        except Exception as exc:
            return {"round": r_idx, "id": cid, "status": "timeout", "error": str(exc)[:160], "blob_ref": blob_ref, "cand": cand}
        fc0 = (f_resp.get("cases") or [{}])[0]
        timing = fc0.get("timing") or {}
        diag = fc0.get("diagnostics") or {}
        sim_cyc = timing.get("cycles")
        sim_us = timing.get("latency_us")
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if f_resp.get("status") != "ok" or sim_cyc is None:
            reason = fc0.get("error_message") or (fc0.get("refusal") or {}).get("detail") or f_resp.get("status")
            return {"round": r_idx, "id": cid, "status": "full_fail", "error": reason, "blob_ref": blob_ref, "cand": cand}

        return {
            "round": r_idx,
            "id": cid,
            "hypothesis": cand["hypothesis"],
            "status": "ok",
            "blob_ref": blob_ref,
            "cubin_sha256": comp["sha256"],
            "entry": entry_sym,
            "grid": cand["grid"],
            "block": cand["block"],
            "shared_mem_bytes": cand.get("shared_mem_bytes", 0),
            "regs_per_thread": regs,
            "compile_ms": compile_ms,
            "cycles": sim_cyc,
            "latency_us": sim_us,
            "bottleneck": diag.get("bottleneck", "?"),
            "achieved_occupancy": (diag.get("resources") or {}).get("achieved_occupancy"),
            "stall_breakdown_pct": diag.get("stall_breakdown_pct"),
            "wall_ms": wall_ms,
            "cand": cand,
        }

    raw_results: list[dict[str, Any]] = [{}] * len(candidates)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(eval_one, i, c): i for i, c in enumerate(candidates)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            raw_results[idx] = fut.result()

    best_metric: float | None = None
    best_cand: dict[str, Any] | None = None
    records: list[dict[str, Any]] = []
    base_metric: float | None = None
    for rec in raw_results:
        r_idx = rec["round"]
        cid = rec["id"]
        cand = rec.pop("cand")
        if rec["status"] != "ok":
            print(f"  [{r_idx:02d}] {cid:32s} {rec['status'].upper()}: {str(rec.get('error'))[:90]}")
            records.append(rec)
            continue
        sim_us = rec["latency_us"]
        sim_cyc = rec["cycles"]
        metric = float(sim_us) if sim_us is not None else float(sim_cyc)
        if r_idx == 0:
            base_metric = metric
        improved = best_metric is None or metric < best_metric
        decision = "ACCEPT (new best)" if improved else "REJECT (slower)"
        if improved:
            best_metric = metric
            best_cand = {**cand, "blob_ref": rec["blob_ref"], "entry_symbol": rec["entry"], "cycles": sim_cyc, "latency_us": sim_us, "sha256": rec["cubin_sha256"]}
        speedup = base_metric / metric if base_metric is not None and metric > 0 else None
        rec["accepted"] = improved
        rec["speedup_vs_r00"] = round(speedup, 3) if speedup is not None else None
        occ = rec.pop("achieved_occupancy", None)
        us_disp = f"{sim_us:7.3f}" if sim_us is not None else "   None"
        ratio = f"{speedup:.2f}x" if speedup is not None else "no baseline"
        print(
            f"  [{r_idx:02d}] {cid:32s} PASS cyc={sim_cyc:7d} us={us_disp} "
            f"({ratio}) bneck={rec['bottleneck']:14s} regs={str(rec['regs_per_thread']):3s} occ={occ} "
            f"wall={rec['wall_ms']:6.0f}ms -> {decision}"
        )
        records.append(rec)

    # Select spread of candidates for Phase 5 verification (baseline + 5–6 evenly spaced by predicted metric + winner)
    ok_recs = [r for r in records if r.get("status") == "ok"]
    selected_ids: list[str] = []
    baseline = ok_recs[0] if ok_recs and ok_recs[0]["round"] == 0 else None
    if baseline is not None:
        selected_ids.append(ok_recs[0]["id"])
        by_lat = sorted(ok_recs, key=lambda r: float(r["latency_us"]) if r["latency_us"] is not None else float(r["cycles"]))
        pick_indices = sorted({0, len(by_lat) // 5, (2 * len(by_lat)) // 5, (3 * len(by_lat)) // 5, (4 * len(by_lat)) // 5, len(by_lat) - 1})
        for pi in pick_indices:
            cid = by_lat[pi]["id"]
            if cid not in selected_ids:
                selected_ids.append(cid)

    rec_by_id = {r["id"]: r for r in ok_recs}
    cand_by_id = {c["id"]: c for c in candidates}
    prereg_cands: list[dict[str, Any]] = []
    for cid in selected_ids:
        r = rec_by_id[cid]
        cubin_raw = client.get_blob(r["blob_ref"])
        prereg_cands.append({
            "id": cid,
            "entry": r["entry"],
            "grid": r["grid"],
            "block": r["block"],
            "shared_mem_bytes": r["shared_mem_bytes"],
            "cubin_sha256": hashlib.sha256(cubin_raw).hexdigest(),
            "cubin_b64": base64.b64encode(cubin_raw).decode("ascii"),
            "cuda_source": cand_by_id[cid]["source"],
            "tsim_cycles": r["cycles"],
            "tsim_predicted_us": r["latency_us"],
        })

    prereg_task = {
        "name": task_name,
        "grid": ok_recs[0]["grid"] if ok_recs else [1, 1, 1],
        "block": ok_recs[0]["block"] if ok_recs else [32, 1, 1],
        "shared_mem_bytes": 0,
        "seed": 42,
        "buffers": h200_buffers_spec,
        "args": h200_args_spec,
        "candidates": prereg_cands,
    }
    win_m = (float(best_cand["latency_us"]) if best_cand["latency_us"] is not None else float(best_cand["cycles"])) if best_cand else None
    summary = {
        "task": task_name,
        "total_rounds": len(candidates),
        "verified_ok": len(ok_recs),
        "baseline_id": baseline["id"] if baseline else None,
        "baseline_cycles": baseline["cycles"] if baseline else None,
        "baseline_us": baseline["latency_us"] if baseline else None,
        "winner_id": best_cand["id"] if best_cand else None,
        "winner_cycles": best_cand["cycles"] if best_cand else None,
        "winner_us": best_cand["latency_us"] if best_cand else None,
        "predicted_speedup": round(base_metric / win_m, 3) if (base_metric and win_m) else None,
        "best_cand": best_cand,
        "rounds": records,
    }
    return summary, prereg_task


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Phase 4 Unattended Autonomous CPU Campaign Results")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{report['timestamp_utc']}`")
    lines.append(f"- **Live Service:** `{report['service_url']}` (CPU-only `CUDA_VISIBLE_DEVICES=\"\"`, zero GPU driver)")
    lines.append(f"- **Target Architecture:** `{report['target']}` (offline `POST /v2/compile` + `POST /v2/evaluate`)")
    lines.append(f"- **Pre-Registered Verification Bundle:** `preregistered.json` (SHA-256 locked before physical verification)")
    lines.append("")
    lines.append("## Campaign Summary")
    lines.append("")
    lines.append("| Campaign Task | Rounds | Verified OK | Baseline (`r00`) | Winner | Predicted Speedup |")
    lines.append("| :--- | ---: | ---: | ---: | :--- | ---: |")
    for t in report["tasks"]:
        lines.append(f"| `{t['task']}` | {t['total_rounds']} | {t['verified_ok']} | `{t['baseline_us']} µs` | `{t['winner_id']}` (`{t['winner_us']} µs`) | **{t['predicted_speedup']}×** |")
    if report.get("multilaunch_layer"):
        ml = report["multilaunch_layer"]
        lines.append("")
        lines.append("## End-to-End Multi-Launch Forward-Pass Layer Chain (`RMSNorm → SwiGLU → projection`)")
        lines.append("")
        lines.append(f"- **Baseline 3-Op Chain:** `{ml['baseline_cycles']:,}` cycles (`{ml['baseline_us']} µs`), wall `{ml['baseline_wall_ms']} ms`")
        lines.append(f"- **Optimized 3-Op Chain:** `{ml['winner_cycles']:,}` cycles (`{ml['winner_us']} µs`), wall `{ml['winner_wall_ms']} ms`")
        lines.append(f"- **End-to-End Layer Speedup:** **{ml['speedup']}×**")
    lines.append("")
    for t in report["tasks"]:
        lines.append(f"## {t['task']}")
        lines.append("")
        lines.append("| Round | Candidate | Status | Cycles | TSim (µs) | Speedup | Bottleneck | Regs | Decision |")
        lines.append("| ---: | :--- | :--- | ---: | ---: | ---: | :--- | ---: | :--- |")
        for r in t["rounds"]:
            dec = "ACCEPT" if r.get("accepted") else ("REJECT" if r.get("status") == "ok" else r.get("status", "?"))
            lines.append(
                f"| {r['round']:02d} | `{r['id']}` | `{r['status']}` | {r.get('cycles')} | {r.get('latency_us')} | "
                f"{r.get('speedup_vs_r00')}× | `{r.get('bottleneck')}` | {r.get('regs_per_thread')} | {dec} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Phase 4 unattended CPU optimization campaigns against live tsim-api")
    ap.add_argument("--url", default=os.environ.get("TSIM_API_URL") or os.environ.get("TSIM_URL") or "https://api.sim.theoric.com")
    ap.add_argument("--target", default="nvidia/h200_sxm", choices=("nvidia/h200_sxm", "nvidia/b200_sxm", "nvidia/b300_sxm"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--output", type=Path, required=True, help="new directory for traces and predictions")
    ap.add_argument("--run-tag", default=time.strftime("%Y%m%d_%H%M%S", time.gmtime()))
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args.output.mkdir(parents=True, exist_ok=False)
    client = TSimClient(url=args.url, transport="http")
    rz = client.readyz()
    print(f"Connected to {args.url} | version={rz.get('version')} | nvdisasm={rz.get('nvdisasm')} | compiler={rz.get('compiler')}")

    # ---- Task 1: Fused Residual Add + RMSNorm (B=32, D=4096) ----
    # Note: IEEE `rsqrtf()` contains a data-dependent range branch, so we stage concrete
    # 512 KiB input tensors once (`POST /v2/blobs`) while keeping `out` omitted (`wo`)!
    v_rows, v_cols = 4, 256
    vx, vx_b = gen_f32_vec(v_rows * v_cols, 101)
    vr, vr_b = gen_f32_vec(v_rows * v_cols, 102)
    vw, vw_b = gen_f32_vec(v_cols, 103)
    vout_exp = ref_fused_res_rmsnorm(vx, vr, vw, v_rows, v_cols)
    vx_ref = client.ensure_blob_bytes(vx_b)["ref"]
    vr_ref = client.ensure_blob_bytes(vr_b)["ref"]
    vw_ref = client.ensure_blob_bytes(vw_b)["ref"]
    vout_exp_ref = client.ensure_blob_bytes(vout_exp)["ref"]

    f_rows, f_cols = 32, 4096
    _, fx_b = gen_f32_vec(f_rows * f_cols, 111)
    _, fr_b = gen_f32_vec(f_rows * f_cols, 112)
    _, fw_b = gen_f32_vec(f_cols, 113)
    fx_ref = client.ensure_blob_bytes(fx_b)["ref"]
    fr_ref = client.ensure_blob_bytes(fr_b)["ref"]
    fw_ref = client.ensure_blob_bytes(fw_b)["ref"]

    t1_sum, t1_pre = run_task_campaign(
        client,
        task_name="llm_fused_res_rmsnorm_d4096",
        target=args.target,
        candidates=load_candidates(args.target, "llm_fused_res_rmsnorm_d4096"),
        verify_buffers={
            "x": {"blob_ref": vx_ref, "size_bytes": len(vx_b), "dtype": "fp32", "shape": [v_rows, v_cols], "access": "ro"},
            "res": {"blob_ref": vr_ref, "size_bytes": len(vr_b), "dtype": "fp32", "shape": [v_rows, v_cols], "access": "ro"},
            "w": {"blob_ref": vw_ref, "size_bytes": len(vw_b), "dtype": "fp32", "shape": [v_cols], "access": "ro"},
            "out": {"size_bytes": len(vx_b), "dtype": "fp32", "shape": [v_rows, v_cols], "access": "wo"},
        },
        verify_expected={"out": vout_exp_ref},
        verify_grid_fn=lambda c: [v_rows, 1, 1],
        verify_args=["buf:x", "buf:res", "buf:w", "buf:out", {"u64": v_rows}, {"u64": v_cols}],
        full_buffers={
            "x": {"blob_ref": fx_ref, "size_bytes": len(fx_b), "dtype": "fp32", "shape": [f_rows, f_cols], "access": "ro"},
            "res": {"blob_ref": fr_ref, "size_bytes": len(fr_b), "dtype": "fp32", "shape": [f_rows, f_cols], "access": "ro"},
            "w": {"blob_ref": fw_ref, "size_bytes": len(fw_b), "dtype": "fp32", "shape": [f_cols], "access": "ro"},
            "out": {"size_bytes": len(fx_b), "dtype": "fp32", "shape": [f_rows, f_cols], "access": "wo"},
        },
        full_args=["buf:x", "buf:res", "buf:w", "buf:out", {"u64": f_rows}, {"u64": f_cols}],
        h200_buffers_spec={
            "x": {"dtype": "fp32", "shape": [f_rows, f_cols], "access": "ro"},
            "res": {"dtype": "fp32", "shape": [f_rows, f_cols], "access": "ro"},
            "w": {"dtype": "fp32", "shape": [f_cols], "access": "ro"},
            "out": {"dtype": "fp32", "shape": [f_rows, f_cols], "access": "wo"},
        },
        h200_args_spec=["buf:x", "buf:res", "buf:w", "buf:out", {"u64": f_rows}, {"u64": f_cols}],
        run_tag=args.run_tag,
        trace_dir=args.output / "traces",
        workers=args.workers,
    )

    # ---- Task 2: Fused SwiGLU Activation (B=16, D_ff=14336 — Llama-3 8B FFN width) ----
    # Stage concrete 896 KiB gate/up tensors so IEEE `expf()` and `__frcp_rn()` range branches run cleanly.
    v_sw = 1024
    vg, vg_b = gen_f32_vec(v_sw, 201)
    vu, vu_b = gen_f32_vec(v_sw, 202)
    vsw_exp = ref_swiglu(vg, vu)
    vg_ref = client.ensure_blob_bytes(vg_b)["ref"]
    vu_ref = client.ensure_blob_bytes(vu_b)["ref"]
    vsw_exp_ref = client.ensure_blob_bytes(vsw_exp)["ref"]

    f_sw = 16 * 14336  # 229,376 floats
    _, fg_b = gen_f32_vec(f_sw, 211)
    _, fu_b = gen_f32_vec(f_sw, 212)
    fg_ref = client.ensure_blob_bytes(fg_b)["ref"]
    fu_ref = client.ensure_blob_bytes(fu_b)["ref"]

    def swiglu_vgrid(c: dict[str, Any]) -> list[int]:
        bdim = c["block"][0]
        div = 4 if "vec4" in c["id"] else (2 if "vec2" in c["id"] else 1)
        unroll = 4 if "ilp4" in c["id"] else (2 if "ilp2" in c["id"] else 1)
        return [max(1, (v_sw // div + bdim * unroll - 1) // (bdim * unroll)), 1, 1]

    t2_sum, t2_pre = run_task_campaign(
        client,
        task_name="llm_fused_swiglu_d14336",
        target=args.target,
        candidates=load_candidates(args.target, "llm_fused_swiglu_d14336"),
        verify_buffers={
            "gate": {"blob_ref": vg_ref, "size_bytes": len(vg_b), "dtype": "fp32", "shape": [v_sw], "access": "ro"},
            "up": {"blob_ref": vu_ref, "size_bytes": len(vu_b), "dtype": "fp32", "shape": [v_sw], "access": "ro"},
            "out": {"size_bytes": len(vg_b), "dtype": "fp32", "shape": [v_sw], "access": "wo"},
        },
        verify_expected={"out": vsw_exp_ref},
        verify_grid_fn=swiglu_vgrid,
        verify_args=["buf:gate", "buf:up", "buf:out", {"u64": v_sw}],
        full_buffers={
            "gate": {"blob_ref": fg_ref, "size_bytes": len(fg_b), "dtype": "fp32", "shape": [16, 14336], "access": "ro"},
            "up": {"blob_ref": fu_ref, "size_bytes": len(fu_b), "dtype": "fp32", "shape": [16, 14336], "access": "ro"},
            "out": {"size_bytes": len(fg_b), "dtype": "fp32", "shape": [16, 14336], "access": "wo"},
        },
        full_args=["buf:gate", "buf:up", "buf:out", {"u64": f_sw}],
        h200_buffers_spec={
            "gate": {"dtype": "fp32", "shape": [16, 14336], "access": "ro"},
            "up": {"dtype": "fp32", "shape": [16, 14336], "access": "ro"},
            "out": {"dtype": "fp32", "shape": [16, 14336], "access": "wo"},
        },
        h200_args_spec=["buf:gate", "buf:up", "buf:out", {"u64": f_sw}],
        run_tag=args.run_tag,
        trace_dir=args.output / "traces",
        workers=args.workers,
    )

    # ---- Task 3: Decode-Batch Linear Projection GEMM (M=16, N=512, K=512) ----
    # Stage concrete 32 KiB A & 1 MiB B so warp-shuffle decode specialists (`r10`/`r11`) pass Law 5 cleanly!
    vm, vn, vk = 16, 64, 64
    va, va_b = gen_f32_vec(vm * vk, 301, scale=0.2)
    vb, vb_b = gen_f32_vec(vn * vk, 302, scale=0.2)
    vc_exp = ref_gemm_nt(va, vb, vm, vn, vk)
    va_ref = client.ensure_blob_bytes(va_b)["ref"]
    vb_ref = client.ensure_blob_bytes(vb_b)["ref"]
    vc_exp_ref = client.ensure_blob_bytes(vc_exp)["ref"]

    fm, fn, fk = 16, 256, 512
    _, fa_b = gen_f32_vec(fm * fk, 311, scale=0.2)
    _, fb_b = gen_f32_vec(fn * fk, 312, scale=0.2)
    fa_ref = client.ensure_blob_bytes(fa_b)["ref"]
    fb_ref = client.ensure_blob_bytes(fb_b)["ref"]

    def gemm_vgrid(c: dict[str, Any]) -> list[int]:
        cid = c["id"]
        if "warp_stream_w4" in cid:
            return [(vn + 3) // 4, 1, 1]
        if "w8" in cid:
            return [(vn + 7) // 8, 1, 1]
        if "16x64" in cid:
            return [(vn + 63) // 64, 1, 1]
        if "16x32" in cid:
            return [(vn + 31) // 32, 1, 1]
        if "16x16" in cid:
            return [(vn + 15) // 16, 1, 1]
        bx, by = c["block"][0], c["block"][1]
        return [(vn + bx - 1) // bx, (vm + by - 1) // by, 1]

    t3_sum, t3_pre = run_task_campaign(
        client,
        task_name="llm_decode_proj_m16_n256_k512",
        target=args.target,
        candidates=load_candidates(args.target, "llm_decode_proj_m16_n256_k512"),
        verify_buffers={
            "A": {"blob_ref": va_ref, "size_bytes": len(va_b), "dtype": "fp32", "shape": [vm, vk], "access": "ro"},
            "B": {"blob_ref": vb_ref, "size_bytes": len(vb_b), "dtype": "fp32", "shape": [vn, vk], "access": "ro"},
            "C": {"size_bytes": vm * vn * 4, "dtype": "fp32", "shape": [vm, vn], "access": "wo"},
        },
        verify_expected={"C": vc_exp_ref},
        verify_grid_fn=gemm_vgrid,
        verify_args=["buf:A", "buf:B", "buf:C", {"u64": vm}, {"u64": vn}, {"u64": vk}],
        full_buffers={
            "A": {"blob_ref": fa_ref, "size_bytes": len(fa_b), "dtype": "fp32", "shape": [fm, fk], "access": "ro"},
            "B": {"blob_ref": fb_ref, "size_bytes": len(fb_b), "dtype": "fp32", "shape": [fn, fk], "access": "ro"},
            "C": {"size_bytes": fm * fn * 4, "dtype": "fp32", "shape": [fm, fn], "access": "wo"},
        },
        full_args=["buf:A", "buf:B", "buf:C", {"u64": fm}, {"u64": fn}, {"u64": fk}],
        h200_buffers_spec={
            "A": {"dtype": "fp32", "shape": [fm, fk], "access": "ro"},
            "B": {"dtype": "fp32", "shape": [fn, fk], "access": "ro"},
            "C": {"dtype": "fp32", "shape": [fm, fn], "access": "wo"},
        },
        h200_args_spec=["buf:A", "buf:B", "buf:C", {"u64": fm}, {"u64": fn}, {"u64": fk}],
        run_tag=args.run_tag,
        trace_dir=args.output / "traces",
        workers=args.workers,
    )

    # ---- Task 4: End-to-End Multi-Launch Forward Layer Chain (Baseline vs Winner) ----
    ml_summary: dict[str, Any] | None = None
    if all(task["baseline_id"] for task in (t1_sum, t2_sum, t3_sum)):
        print("\n==================== MULTI-LAUNCH FORWARD LAYER CHAIN ====================")
        def eval_chain(tag: str, c1: dict[str, Any], c3: dict[str, Any], c2: dict[str, Any]) -> tuple[int, float, float]:
            cap = TorchLayerCapture(target=args.target, job_id=f"ml_layer_{args.run_tag}_{tag}")
            x = cap.add_activation("x", [f_rows, f_cols], "fp32", "ro", data=fx_b)
            res = cap.add_activation("res", [f_rows, f_cols], "fp32", "ro", data=fr_b)
            w_norm = cap.add_activation("w_norm", [f_cols], "fp32", "ro", data=fw_b)
            norm_out = cap.add_activation("norm_out", [f_rows, f_cols], "fp32", "wo")
            w_proj = cap.add_activation("w_proj", [fn, fk], "fp32", "ro", data=fb_b)
            a_proj = cap.add_activation("a_proj", [fm, fk], "fp32", "ro", data=fa_b)
            proj_out = cap.add_activation("proj_out", [fm, fn], "fp32", "wo")
            gate = cap.add_activation("gate", [16, 14336], "fp32", "ro", data=fg_b)
            up = cap.add_activation("up", [16, 14336], "fp32", "ro", data=fu_b)
            swiglu_out = cap.add_activation("swiglu_out", [16, 14336], "fp32", "wo")

            launches = (
                (c1, [x, res, w_norm, norm_out, f_rows, f_cols]),
                (c2, [gate, up, swiglu_out, f_sw]),
                (c3, [a_proj, w_proj, proj_out, fm, fn, fk]),
            )
            for candidate, arguments in launches:
                cap.add_op_cubin(
                    cubin_bytes=client.get_blob(candidate["blob_ref"]), entry=candidate["entry"],
                    grid=tuple(candidate["grid"]), block=tuple(candidate["block"]),
                    args=arguments, shared_mem_bytes=candidate["shared_mem_bytes"],
                )
            t0 = time.perf_counter()
            resp = cap.evaluate(client, mode="timing_only", cache_state="cold_l2", diag_level="summary", timeout_ms=300000)
            wms = round((time.perf_counter() - t0) * 1000.0, 1)
            (args.output / "traces" / f"chain-{tag}.json").write_text(json.dumps(resp, indent=2) + "\n")
            c0 = (resp.get("cases") or [{}])[0]
            t = c0.get("timing")
            if not t:
                raise RuntimeError(f"multi-launch {tag} failed: {json.dumps(resp)[:400]}")
            lat = float(t["latency_us"]) if t.get("latency_us") is not None else None
            return int(t["cycles"]), lat, wms

        b1_rec = t1_sum["rounds"][0]
        b3_rec = t3_sum["rounds"][0]
        b2_rec = t2_sum["rounds"][0]
        w1_rec = {**t1_sum["best_cand"], "entry": t1_sum["best_cand"]["entry_symbol"]}
        w3_rec = {**t3_sum["best_cand"], "entry": t3_sum["best_cand"]["entry_symbol"]}
        w2_rec = {**t2_sum["best_cand"], "entry": t2_sum["best_cand"]["entry_symbol"]}
        base_cyc, base_us, base_ms = eval_chain("baseline", b1_rec, b3_rec, b2_rec)
        win_cyc, win_us, win_ms = eval_chain("winner", w1_rec, w3_rec, w2_rec)
        ml_speedup = round(base_us / win_us, 3) if (base_us and win_us) else (round(base_cyc / win_cyc, 3) if win_cyc > 0 else 1.0)
        ml_summary = {
            "baseline_cycles": base_cyc,
            "baseline_us": round(base_us, 3) if base_us is not None else None,
            "baseline_wall_ms": base_ms,
            "winner_cycles": win_cyc,
            "winner_us": round(win_us, 3) if win_us is not None else None,
            "winner_wall_ms": win_ms,
            "speedup": ml_speedup,
        }
        print(f"  Baseline 3-op chain: {base_cyc:,} cyc ({base_us} us) | Winner 3-op chain: {win_cyc:,} cyc ({win_us} us) -> {ml_summary['speedup']}x speedup!")

    # Strip large best_cand source from summary JSON
    for ts in (t1_sum, t2_sum, t3_sum):
        ts.pop("best_cand", None)

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "service_url": args.url,
        "target": args.target,
        "tasks": [t1_sum, t2_sum, t3_sum],
        "multilaunch_layer": ml_summary,
    }
    prereg = {
        "timestamp_utc": report["timestamp_utc"],
        "service_url": args.url,
        "target": args.target,
        "tasks": [t1_pre, t2_pre, t3_pre],
    }

    (args.output / "campaign_results.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "campaign_results.md").write_text(render_markdown(report) + "\n")
    payload = (json.dumps(prereg, indent=2) + "\n").encode()
    (args.output / "preregistered.json").write_bytes(payload)
    (args.output / "preregistered.json.sha256").write_text(
        f"{hashlib.sha256(payload).hexdigest()}  preregistered.json\n"
    )
    print(f"Wrote {args.output}")
    return int(ml_summary is None)


if __name__ == "__main__":
    raise SystemExit(main())
