#!/usr/bin/env python3
"""Generic zero-GPU autoresearch evaluator & experiment ledger for real kernels on TSim.

Drives Karpathy-style autonomous kernel optimization loops (`edit -> compile -> verify
-> profile -> keep/revert`) on ANY real CUDA C++ (`.cu`), PTX (`.ptx`), Triton (`.py`),
or prebuilt `.cubin`/`.tsim_cubin` kernel across calibrated NVIDIA H100, H200, B200,
and B300 virtual silicon — using Python stdlib only (`CUDA_VISIBLE_DEVICES=""`).

Workflow per iteration:
  1. Compile candidate source offline via `POST /v2/compile` (auto-stripping host
     wrappers from Triton `.py` files, forwarding `flags` & `triton_options`, and
     resolving mangled C++ entry symbols) OR stage a prebuilt `.cubin`/`.tsim_cubin`.
  2. Run multi-shape concrete correctness gate (`verify_and_time` with per-case
     `expected_outputs` in a single parallel `/v2/evaluate` call).
  3. Optionally run full-scale `timing_only` cases (preferring payload-free omitted
     `ro` weights with automatic fallback to concrete blobs when data-dependent inputs are required).
  4. Compare primary latency (calibrated `latency_us` or `cycles`) against the best
     verified entry in `--ledger results.jsonl`, record `keep` / `revert` / `fail` /
     `refused`, and print compact agent-ready white-box SASS stall hotspots.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

SDK_DIR = Path(__file__).resolve().parent.parent
if str(SDK_DIR) not in sys.path:
    sys.path.insert(0, str(SDK_DIR))

from tsim_client import TSimClient, extract_triton_source  # noqa: E402


def _stage_case_buffers(client: TSimClient, raw_bufs: dict[str, Any], omit_ro: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, b in raw_bufs.items():
        spec: dict[str, Any] = {
            "dtype": b["dtype"],
            "shape": b["shape"],
            "access": b["access"],
        }
        if b.get("size_bytes") is not None:
            spec["size_bytes"] = int(b["size_bytes"])
        if omit_ro and b["access"] == "ro":
            if "size_bytes" not in spec and b.get("blob_file"):
                spec["size_bytes"] = Path(b["blob_file"]).stat().st_size
        else:
            if b.get("blob_ref"):
                spec["blob_ref"] = b["blob_ref"]
            elif b.get("blob_file"):
                raw = Path(b["blob_file"]).read_bytes()
                spec["blob_ref"] = client.ensure_blob_bytes(raw)["ref"]
                spec.setdefault("size_bytes", len(raw))
        out[name] = spec
    return out


def _stage_expected(client: TSimClient, raw_exp: dict[str, Any] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in (raw_exp or {}).items():
        if isinstance(v, str) and v.startswith("sha256:"):
            out[k] = v
        else:
            out[k] = client.ensure_blob_bytes(Path(v).read_bytes())["ref"]
    return out


def _apply_compiled_launch_defaults(
    launches: list[dict[str, Any]],
    compiled_num_warps: int | None,
    compiled_smem_bytes: int,
    grid_override: list[int] | None = None,
    block_override: list[int] | None = None,
    smem_override: int | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for l in launches:
        lc = dict(l)
        if grid_override is not None:
            lc["grid"] = list(grid_override)
        if block_override is not None:
            lc["block"] = list(block_override)
        elif (lc.get("block") is None or lc.get("block") == "auto") and compiled_num_warps is not None:
            lc["block"] = [int(compiled_num_warps) * 32, 1, 1]
        if smem_override is not None:
            lc["shared_mem_bytes"] = int(smem_override)
        elif lc.get("shared_mem_bytes") is None and compiled_smem_bytes > 0:
            lc["shared_mem_bytes"] = compiled_smem_bytes
        else:
            lc.setdefault("shared_mem_bytes", 0)
        out.append(lc)
    return out


def _best_from_ledger(ledger_path: Path | None) -> tuple[float | None, float | None, str | None]:
    """Return `(baseline_metric, best_metric, best_id)` from an existing JSONL ledger."""
    if ledger_path is None or not ledger_path.exists():
        return None, None, None
    baseline_m: float | None = None
    best_m: float | None = None
    best_id: str | None = None
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("status") == "ok" and rec.get("metric") is not None:
            m = float(rec["metric"])
            if baseline_m is None:
                baseline_m = m
            if best_m is None or m < best_m:
                best_m = m
                best_id = str(rec.get("candidate_id") or "")
    return baseline_m, best_m, best_id


def evaluate_candidate(
    *,
    client: TSimClient,
    spec: dict[str, Any],
    candidate_path: str,
    target: str | None = None,
    candidate_id: str | None = None,
    hypothesis: str = "",
    entry_override: str | None = None,
    artifact_format: str | None = None,
    flags: list[str] | None = None,
    triton_options: dict[str, int] | None = None,
    grid_override: list[int] | None = None,
    block_override: list[int] | None = None,
    smem_override: int | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cand_file = Path(candidate_path)
    raw_bytes = cand_file.read_bytes()
    cand_sha = hashlib.sha256(raw_bytes).hexdigest()
    cid = candidate_id or f"{cand_file.stem}_{cand_sha[:8]}"
    eff_target = target or spec.get("target") or "nvidia/h200_sxm"
    eff_entry = entry_override or spec.get("entry") or cand_file.stem
    cache_state = spec.get("cache_state", "cold_l2")
    replay_count = int(spec.get("replay_count", 1))
    comparator = spec.get("comparator", "allclose")
    rtol = float(spec.get("rtol", 1e-2))
    atol = float(spec.get("atol", 1e-2))
    timeout_ms = int(spec.get("timeout_ms", 60000))
    top_k = int(spec.get("top_k", 5))

    # 1. Stage prebuilt artifact OR compile source offline on CPU
    suffix = cand_file.suffix.lower()
    is_prebuilt = artifact_format in ("cubin", "y1_asm") or suffix in (".cubin", ".tsim_cubin", ".sass", ".y1", ".y1_asm")
    if suffix == ".ptx" and eff_target == "nvidia/ptx":
        is_prebuilt = True

    compile_meta: dict[str, Any] = {}
    compiled_num_warps: int | None = None
    compiled_smem_bytes = 0
    if is_prebuilt:
        blob_ref = client.ensure_blob_bytes(raw_bytes)["ref"]
        art_fmt = artifact_format or ("ptx" if suffix == ".ptx" else ("y1_asm" if suffix in (".y1", ".y1_asm") else "cubin"))
        toolchain = {"compiler": "prebuilt", "version": "1.0", "flags": []}
    else:
        src_text = raw_bytes.decode("utf-8", errors="replace")
        lang = "cuda" if suffix in (".cu", ".cuh") else ("ptx" if suffix == ".ptx" else "triton")
        compile_src = extract_triton_source(src_text, eff_entry) if lang == "triton" else src_text
        eff_flags = flags if flags is not None else spec.get("flags")
        eff_topts = triton_options if triton_options is not None else spec.get("triton_options")
        comp = client.compile(
            language=lang,
            source=compile_src,
            target=eff_target,
            entry=eff_entry,
            flags=eff_flags,
            triton_signature=spec.get("triton_signature"),
            triton_constants=spec.get("triton_constants"),
            triton_options=eff_topts,
        )
        if comp.get("status") != "ok":
            record = {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "candidate_id": cid,
                "hypothesis": hypothesis,
                "target": eff_target,
                "source_sha256": cand_sha,
                "status": "compile_error",
                "decision": "fail",
                "correct": False,
                "error": comp.get("error") or comp.get("ptxas_log") or "compile failed",
                "ptxas_log": comp.get("ptxas_log", ""),
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            if ledger_path is not None:
                ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with ledger_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            return record
        blob_ref = comp["blob_ref"]
        eff_entry = comp.get("entry_symbol") or eff_entry
        compiled_num_warps = comp.get("num_warps")
        compiled_smem_bytes = int(comp.get("smem_bytes") or 0)
        art_fmt = "cubin"
        compile_meta = {
            "compile_ms": comp.get("compile_ms"),
            "cached": comp.get("cached"),
            "regs_per_thread": comp.get("regs_per_thread"),
            "smem_bytes": comp.get("smem_bytes"),
            "num_warps": compiled_num_warps,
            "global_scratch_size": comp.get("global_scratch_size", 0),
        }
        toolchain = {"compiler": lang, "version": "12.9", "flags": list(eff_flags or [])}

    artifact_obj = {
        "format": art_fmt,
        "blob_ref": blob_ref,
        "entry": eff_entry,
        "toolchain": toolchain,
    }
    shared_bufs = _stage_case_buffers(client, spec.get("shared_buffers") or {})

    # 2. Multi-shape concrete correctness gate (`verify_and_time`, per-case expected_outputs)
    verify_cases_spec = spec.get("verify_cases") or []
    timing_cases_spec = spec.get("timing_cases") or []
    verify_resp: dict[str, Any] | None = None
    if verify_cases_spec:
        v_cases = []
        for vc in verify_cases_spec:
            c_obj: dict[str, Any] = {
                "case_id": vc["case_id"],
                "launches": _apply_compiled_launch_defaults(
                    vc["launches"], compiled_num_warps, compiled_smem_bytes,
                    grid_override if not timing_cases_spec else None,
                    block_override, smem_override,
                ),
                "buffers": _stage_case_buffers(client, vc.get("buffers") or {}),
            }
            c_exp = _stage_expected(client, vc.get("expected_outputs"))
            if c_exp:
                c_obj["expected_outputs"] = c_exp
            v_cases.append(c_obj)
        v_req = {
            "job_id": f"ar_{cid}_verify",
            "target": eff_target,
            "artifact": artifact_obj,
            "buffers": shared_bufs,
            "cases": v_cases,
            "protocol": {
                "mode": "verify_and_time",
                "cache_state": cache_state,
                "replay_count": 1 if timing_cases_spec else replay_count,
            },
            "verification": {
                "comparator": comparator,
                "rtol": rtol,
                "atol": atol,
                "expected_outputs": _stage_expected(client, spec.get("expected_outputs")),
            },
            "diagnostics": {
                "level": "none" if timing_cases_spec else "instruction_hotspots",
                "top_k": 0 if timing_cases_spec else top_k,
            },
            "limits": {"timeout_ms": timeout_ms},
        }
        verify_resp = client.evaluate(v_req)
        if verify_resp.get("status") != "ok":
            first_bad = next((c for c in verify_resp.get("cases", []) if c.get("status") != "ok"), {})
            err_msg = (
                first_bad.get("error_message")
                or (first_bad.get("correctness") or {}).get("failure_reason")
                or (verify_resp.get("refusal") or {}).get("detail")
                or verify_resp.get("status")
            )
            record = {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "candidate_id": cid,
                "hypothesis": hypothesis,
                "target": eff_target,
                "entry": eff_entry,
                "source_sha256": cand_sha,
                "blob_ref": blob_ref,
                "status": verify_resp.get("status"),
                "decision": "refused" if verify_resp.get("status") == "refused" else "fail",
                "correct": False,
                "error": err_msg,
                "refusal": verify_resp.get("refusal"),
                "compile": compile_meta,
                "cases": verify_resp.get("cases", []),
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            if ledger_path is not None:
                ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with ledger_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            return record

    # 3. Optional full-scale timing & white-box diagnostics (`timing_only`, omitted RO with concrete fallback)
    perf_resp = verify_resp
    if timing_cases_spec:
        def _run_timing(omit_ro: bool, suffix_tag: str) -> dict[str, Any]:
            t_cases = [
                {
                    "case_id": tc["case_id"],
                    "launches": _apply_compiled_launch_defaults(
                        tc["launches"], compiled_num_warps, compiled_smem_bytes,
                        grid_override, block_override, smem_override,
                    ),
                    "buffers": _stage_case_buffers(client, tc.get("buffers") or {}, omit_ro=omit_ro),
                }
                for tc in timing_cases_spec
            ]
            t_req = {
                "job_id": f"ar_{cid}_timing{suffix_tag}",
                "target": eff_target,
                "artifact": artifact_obj,
                "buffers": _stage_case_buffers(client, spec.get("shared_buffers") or {}, omit_ro=omit_ro),
                "cases": t_cases,
                "protocol": {"mode": "timing_only", "cache_state": cache_state, "replay_count": replay_count},
                "diagnostics": {"level": "instruction_hotspots", "top_k": top_k},
                "limits": {"timeout_ms": timeout_ms},
            }
            return client.evaluate(t_req)

        prefer_omit = bool(spec.get("prefer_omitted_weights", True))
        perf_resp = _run_timing(omit_ro=prefer_omit, suffix_tag="_omit" if prefer_omit else "")
        if (
            prefer_omit
            and perf_resp.get("status") == "refused"
            and (perf_resp.get("refusal") or {}).get("code") == "CONCRETE_INPUTS_REQUIRED"
        ):
            perf_resp = _run_timing(omit_ro=False, suffix_tag="_concrete")

    assert perf_resp is not None
    if perf_resp.get("status") != "ok":
        first_bad = next((c for c in perf_resp.get("cases", []) if c.get("status") != "ok"), {})
        err_msg = (
            first_bad.get("error_message")
            or (perf_resp.get("refusal") or {}).get("detail")
            or perf_resp.get("status")
        )
        record = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "candidate_id": cid,
            "hypothesis": hypothesis,
            "target": eff_target,
            "entry": eff_entry,
            "source_sha256": cand_sha,
            "blob_ref": blob_ref,
            "status": perf_resp.get("status"),
            "decision": "refused" if perf_resp.get("status") == "refused" else "fail",
            "correct": True if verify_resp else False,
            "error": err_msg,
            "refusal": perf_resp.get("refusal"),
            "compile": compile_meta,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        if ledger_path is not None:
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        return record

    # 4. Aggregate primary metric, compare against ledger, emit keep/revert + white-box feedback
    cases_out = perf_resp.get("cases", [])
    primary_id = spec.get("primary_case_id")
    primary_case = next((c for c in cases_out if c.get("case_id") == primary_id), cases_out[-1])
    timing = primary_case.get("timing") or {}
    diag = primary_case.get("diagnostics") or {}
    cycles = int(timing["cycles"])
    lat_us = float(timing["latency_us"]) if timing.get("latency_us") is not None else None
    metric = lat_us if lat_us is not None else float(cycles)
    metric_unit = "us" if lat_us is not None else "cycles"

    baseline_m, best_m, best_id = _best_from_ledger(ledger_path)
    if best_m is None or metric < best_m:
        decision = "keep"
    else:
        decision = "revert"
    eff_base = baseline_m if baseline_m is not None else metric
    eff_best = best_m if best_m is not None else metric

    record = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "candidate_id": cid,
        "hypothesis": hypothesis,
        "target": eff_target,
        "entry": eff_entry,
        "source_sha256": cand_sha,
        "blob_ref": blob_ref,
        "status": "ok",
        "decision": decision,
        "correct": True,
        "primary_case_id": primary_case.get("case_id"),
        "cycles": cycles,
        "latency_us": lat_us,
        "metric": metric,
        "metric_unit": metric_unit,
        "speedup_vs_baseline": round(eff_base / metric, 4) if metric > 0 else 1.0,
        "speedup_vs_prev_best": round(eff_best / metric, 4) if metric > 0 else 1.0,
        "prev_best_id": best_id,
        "compile": compile_meta,
        "diagnostics": diag,
        "case_timings": [
            {
                "case_id": c.get("case_id"),
                "cycles": (c.get("timing") or {}).get("cycles"),
                "latency_us": (c.get("timing") or {}).get("latency_us"),
                "bottleneck": (c.get("diagnostics") or {}).get("bottleneck"),
            }
            for c in cases_out
        ],
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    if ledger_path is not None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    return record


def format_agent_summary(rec: dict[str, Any]) -> str:
    """Format compact, greppable white-box optimization feedback for LLM agents."""
    lines = [
        f"candidate_id: {rec.get('candidate_id')}",
        f"target: {rec.get('target')}",
        f"status: {rec.get('status')}",
        f"correct: {rec.get('correct')}",
        f"decision: {rec.get('decision')}",
    ]
    if rec.get("status") != "ok":
        lines.append(f"error: {rec.get('error')}")
        if rec.get("refusal"):
            lines.append(f"refusal_code: {rec['refusal'].get('code')}")
            lines.append(f"fallback_hint: {rec['refusal'].get('fallback_hint')}")
        return "\n".join(lines)
    lines.append(f"cycles: {rec['cycles']}")
    if rec.get("latency_us") is not None:
        lines.append(f"latency_us: {rec['latency_us']:.4f}")
    lines.append(f"speedup_vs_baseline: {rec['speedup_vs_baseline']:.3f}x")
    lines.append(f"speedup_vs_prev_best: {rec['speedup_vs_prev_best']:.3f}x")
    diag = rec.get("diagnostics") or {}
    if diag:
        res = diag.get("resources") or {}
        lines.append(f"bottleneck: {diag.get('bottleneck')}")
        lines.append(
            f"resources: regs={res.get('registers_per_thread')} smem={res.get('shared_mem_bytes')}B "
            f"occ={res.get('achieved_occupancy')} dram_rd={res.get('dram_bytes_read')}B dram_wr={res.get('dram_bytes_written')}B"
        )
        if diag.get("stall_breakdown_pct"):
            top_stalls = sorted(diag["stall_breakdown_pct"].items(), key=lambda kv: -kv[1])[:5]
            lines.append("stalls_pct: " + ", ".join(f"{k}={v:.1f}%" for k, v in top_stalls))
        for hi in (diag.get("hot_instructions") or [])[:5]:
            lines.append(f"hotspot: {hi['pc']} {hi['opcode']} ({hi['stall_cycles']} cyc, {hi['cause']})")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-GPU TSim autoresearch candidate evaluator & ledger")
    ap.add_argument("--url", default=os.environ.get("TSIM_URL") or os.environ.get("TSIM_API_URL") or "http://127.0.0.1:8080")
    ap.add_argument("--api-key", default=os.environ.get("TSIM_API_KEY"))
    ap.add_argument("--target", default=os.environ.get("TSIM_TARGET"))
    ap.add_argument("--spec", required=True, help="JSON task specification (verify_cases, optional timing_cases)")
    ap.add_argument("--candidate", required=True, help="Candidate source (.cu/.ptx/.py) or prebuilt (.cubin/.tsim_cubin)")
    ap.add_argument("--candidate-id", default=None)
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--entry", default=None)
    ap.add_argument("--format", dest="artifact_format", choices=["cubin", "ptx", "y1_asm"], default=None)
    ap.add_argument("--flags", default=None, help="Comma-separated compiler flags")
    ap.add_argument("--num-warps", type=int, default=None)
    ap.add_argument("--num-stages", type=int, default=None)
    ap.add_argument("--num-ctas", type=int, default=None)
    ap.add_argument("--maxnreg", type=int, default=None)
    ap.add_argument("--grid", default=None, help="Optional gx,gy,gz override")
    ap.add_argument("--block", default=None, help="Optional bx,by,bz override")
    ap.add_argument("--shared-mem-bytes", type=int, default=None)
    ap.add_argument("--ledger", default=None, help="Optional JSONL experiment ledger path for keep/revert tracking")
    ap.add_argument("--output-format", choices=["json", "summary"], default="json")
    args = ap.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    flags = [f.strip() for f in args.flags.split(",") if f.strip()] if args.flags else None
    topts = {
        k: v
        for k, v in {
            "num_warps": args.num_warps,
            "num_stages": args.num_stages,
            "num_ctas": args.num_ctas,
            "maxnreg": args.maxnreg,
        }.items()
        if v is not None
    } or None
    grid_ov = [int(x) for x in args.grid.split(",")] if args.grid else None
    block_ov = [int(x) for x in args.block.split(",")] if args.block else None

    client = TSimClient(url=args.url, transport="http", api_key=args.api_key)
    rec = evaluate_candidate(
        client=client,
        spec=spec,
        candidate_path=args.candidate,
        target=args.target,
        candidate_id=args.candidate_id,
        hypothesis=args.hypothesis,
        entry_override=args.entry,
        artifact_format=args.artifact_format,
        flags=flags,
        triton_options=topts,
        grid_override=grid_ov,
        block_override=block_ov,
        smem_override=args.shared_mem_bytes,
        ledger_path=Path(args.ledger) if args.ledger else None,
    )
    if args.output_format == "summary":
        print(format_agent_summary(rec))
    else:
        print(json.dumps(rec, indent=2))
    return 0 if rec.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
