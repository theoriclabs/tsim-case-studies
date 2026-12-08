#!/usr/bin/env python3
"""Try TSim CPU vs physical Modal GPU (H200 / B200 / B300) side-by-side on the exact same CUBIN.

Compiles any built-in study preset OR your own CUDA `.cu` file via TSim's CPU API
(`https://api.sim.theoric.com`), simulates timing and per-PC stall breakdown on CPU,
downloads the exact SHA-256-locked `.cubin`, and runs that identical binary on a
physical Modal GPU using 32 ns CUPTI activity timestamps and cold-L2 flushes.

Prerequisites:
  1. Get an API key at https://sim.theoric.com/keys and export TSIM_API_KEY=...
  2. (For Modal GPU comparison) pip install modal && modal setup

Examples:
  # 1. CPU-only preview ($0 GPU spend, no Modal account needed):
  python 01-inference-optimization/modal_compare.py --chip h200 --preset rmsnorm --tsim-only

  # 2. Live side-by-side TSim CPU vs Modal H200 / B200 / B300 on study presets:
  modal run 01-inference-optimization/modal_compare.py --chip h200 --preset rmsnorm
  modal run 01-inference-optimization/modal_compare.py --chip b200 --preset all
  modal run 01-inference-optimization/modal_compare.py --chip b300 --preset decode_proj

  # 3. Try your OWN CUDA kernel against TSim CPU + Modal GPU:
  modal run 01-inference-optimization/modal_compare.py \\
    --chip h200 \\
    --cu 01-inference-optimization/examples/custom_rmsnorm.cu \\
    --spec 01-inference-optimization/examples/custom_rmsnorm.spec.json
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
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent
LIB_DIR = ROOT / "lib"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tsim_client import TSimClient  # noqa: E402

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

CHIP_SPECS: dict[str, dict[str, Any]] = {
    "h200": {
        "sku": "H200",
        "target": "nvidia/h200_sxm",
        "rate_usd_per_hr": 4.54,
        "flush_mib": 96,
    },
    "b200": {
        "sku": "B200",
        "target": "nvidia/b200_sxm",
        "rate_usd_per_hr": 6.25,
        "flush_mib": 160,
    },
    "b300": {
        "sku": "B300",
        "target": "nvidia/b300_sxm",
        "rate_usd_per_hr": 6.25,
        "flush_mib": 160,
    },
}

PRESET_MAP: dict[str, dict[str, Any]] = {
    "rmsnorm": {
        "task": "llm_fused_res_rmsnorm_d4096",
        "seed": 111,
        "buffers": {
            "x": {"dtype": "fp32", "shape": [32, 4096], "access": "ro", "scale": 0.25},
            "res": {"dtype": "fp32", "shape": [32, 4096], "access": "ro", "scale": 0.25},
            "w": {"dtype": "fp32", "shape": [4096], "access": "ro", "scale": 0.25},
            "out": {"dtype": "fp32", "shape": [32, 4096], "access": "wo"},
        },
        "args": ["buf:x", "buf:res", "buf:w", "buf:out", {"u64": 32}, {"u64": 4096}],
        "winners": {"h200": "r14_vec4_1pass_b512", "b200": "r14_vec4_1pass_b512", "b300": "r14_vec4_1pass_b512"},
    },
    "swiglu": {
        "task": "llm_fused_swiglu_d14336",
        "seed": 211,
        "buffers": {
            "gate": {"dtype": "fp32", "shape": [16, 14336], "access": "ro", "scale": 0.25},
            "up": {"dtype": "fp32", "shape": [16, 14336], "access": "ro", "scale": 0.25},
            "out": {"dtype": "fp32", "shape": [16, 14336], "access": "wo"},
        },
        "args": ["buf:gate", "buf:up", "buf:out", {"u64": 16 * 14336}],
        "winners": {"h200": "r08_vec4_fastexp_b256", "b200": "r06_vec2_fastexp_b512", "b300": "r06_vec2_fastexp_b512"},
    },
    "decode_proj": {
        "task": "llm_decode_proj_m16_n256_k512",
        "seed": 311,
        "buffers": {
            "A": {"dtype": "fp32", "shape": [16, 512], "access": "ro", "scale": 0.2},
            "B": {"dtype": "fp32", "shape": [256, 512], "access": "ro", "scale": 0.2},
            "C": {"dtype": "fp32", "shape": [16, 256], "access": "wo"},
        },
        "args": ["buf:A", "buf:B", "buf:C", {"u64": 16}, {"u64": 256}, {"u64": 512}],
        "winners": {"h200": "r11_warp_stream_smem_a_w8", "b200": "r11_warp_stream_smem_a_w8", "b300": "r11_warp_stream_smem_a_w8"},
    },
}


def _dtype_nbytes(dtype: str) -> int:
    return {"fp32": 4, "f32": 4, "fp16": 2, "bf16": 2, "int32": 4, "u32": 4, "int64": 8, "u64": 8}.get(dtype, 4)


def _gen_buffer_bytes(spec: dict[str, Any], seed: int) -> bytes:
    numel = math.prod(spec["shape"])
    dtype = spec.get("dtype", "fp32")
    if dtype not in ("fp32", "f32"):
        return bytes(numel * _dtype_nbytes(dtype))
    scale = float(spec.get("scale", 0.25))
    rng = random.Random(seed)
    vals = [(rng.random() * 2.0 - 1.0) * scale for _ in range(numel)]
    return struct.pack(f"<{numel}f", *vals)


def _build_preset_tasks(chip: str, preset: str) -> list[dict[str, Any]]:
    index = json.loads((ROOT / "kernels" / "index.json").read_text())
    names = ["rmsnorm", "swiglu", "decode_proj"] if preset == "all" else [preset]
    tasks: list[dict[str, Any]] = []
    for pname in names:
        if pname not in PRESET_MAP:
            raise ValueError(f"Unknown --preset {pname!r}; choose rmsnorm, swiglu, decode_proj, or all")
        p = PRESET_MAP[pname]
        tname = p["task"]
        rows = index[chip][tname]
        by_id = {r["id"]: r for r in rows}
        selected = [rows[0], by_id[p["winners"][chip]]]
        cands = []
        for r in selected:
            src = (ROOT / "kernels" / r["source_file"]).read_text()
            cands.append({
                "id": r["id"],
                "entry": r["entry"],
                "grid": r["grid"],
                "block": r["block"],
                "shared_mem_bytes": r.get("shared_mem_bytes", 0),
                "flags": r.get("flags") or ["-O3"],
                "cuda_source": src,
            })
        tasks.append({
            "name": tname,
            "seed": p["seed"],
            "buffers": p["buffers"],
            "args": p["args"],
            "candidates": cands,
        })
    return tasks


def _build_custom_task(cu_path: Path, spec_path: Path) -> list[dict[str, Any]]:
    src = cu_path.read_text()
    spec = json.loads(spec_path.read_text())
    return [{
        "name": spec.get("name", cu_path.stem),
        "seed": int(spec.get("seed", 42)),
        "buffers": spec["buffers"],
        "args": spec["args"],
        "candidates": [{
            "id": spec.get("candidate_id", cu_path.stem),
            "entry": spec["entry"],
            "grid": spec["grid"],
            "block": spec["block"],
            "shared_mem_bytes": int(spec.get("shared_mem_bytes", 0)),
            "flags": spec.get("flags") or ["-O3"],
            "cuda_source": src,
        }],
    }]


def _compile_and_simulate_tsim(
    *,
    chip: str,
    tasks: list[dict[str, Any]],
    api_url: str,
) -> dict[str, Any]:
    spec = CHIP_SPECS[chip]
    target = spec["target"]
    client = TSimClient(url=api_url, transport="http")
    rz = client.readyz()
    print(f"Connected to TSim API: {api_url} (version={rz.get('version')}, nvdisasm={rz.get('nvdisasm')})")

    run_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    prereg_tasks: list[dict[str, Any]] = []

    for task in tasks:
        tname = task["name"]
        seed = int(task["seed"])
        tsim_bufs: dict[str, Any] = {}
        cupti_bufs: dict[str, Any] = {}
        for idx, (bname, bspec) in enumerate(task["buffers"].items()):
            numel = math.prod(bspec["shape"])
            nbytes = numel * _dtype_nbytes(bspec.get("dtype", "fp32"))
            cupti_bufs[bname] = {
                "dtype": bspec.get("dtype", "fp32"),
                "shape": bspec["shape"],
                "access": bspec["access"],
            }
            if bspec["access"] == "ro":
                raw = _gen_buffer_bytes(bspec, seed + idx)
                ref = client.ensure_blob_bytes(raw)["ref"]
                tsim_bufs[bname] = {
                    "blob_ref": ref,
                    "size_bytes": len(raw),
                    "dtype": bspec.get("dtype", "fp32"),
                    "shape": bspec["shape"],
                    "access": "ro",
                }
            else:
                tsim_bufs[bname] = {
                    "size_bytes": nbytes,
                    "dtype": bspec.get("dtype", "fp32"),
                    "shape": bspec["shape"],
                    "access": bspec["access"],
                }

        prereg_cands: list[dict[str, Any]] = []
        for cand in task["candidates"]:
            cid = cand["id"]
            t0 = time.perf_counter()
            comp = client.compile(
                language="cuda",
                source=cand["cuda_source"],
                target=target,
                entry=cand["entry"],
                flags=cand["flags"],
            )
            if comp.get("status") != "ok":
                raise RuntimeError(f"TSim compile failed for {cid}: {comp.get('error') or comp.get('ptxas_log')}")

            blob_ref = comp["blob_ref"]
            entry_sym = comp.get("entry_symbol") or cand["entry"]
            cubin_raw = client.get_blob(blob_ref)
            cubin_sha = sha256(cubin_raw).hexdigest()

            req = {
                "job_id": f"compare_{run_tag}_{tname}_{cid}",
                "target": target,
                "artifact": {
                    "format": "cubin",
                    "blob_ref": blob_ref,
                    "entry": entry_sym,
                    "toolchain": {"compiler": "nvcc", "version": "12.9", "flags": cand["flags"]},
                },
                "buffers": tsim_bufs,
                "cases": [{
                    "case_id": "cold_l2",
                    "launches": [{
                        "grid": cand["grid"],
                        "block": cand["block"],
                        "shared_mem_bytes": cand["shared_mem_bytes"],
                        "args": task["args"],
                    }],
                }],
                "protocol": {"mode": "timing_only", "cache_state": "cold_l2", "replay_count": 1},
                "diagnostics": {"level": "instruction_hotspots", "top_k": 3},
                "limits": {"timeout_ms": 180000},
            }
            resp = client.evaluate(req)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            c0 = (resp.get("cases") or [{}])[0]
            timing = c0.get("timing") or {}
            diag = c0.get("diagnostics") or {}
            if resp.get("status") != "ok" or timing.get("cycles") is None:
                raise RuntimeError(f"TSim evaluate failed for {cid}: {json.dumps(resp)[:400]}")

            prereg_cands.append({
                "id": cid,
                "entry": entry_sym,
                "grid": cand["grid"],
                "block": cand["block"],
                "shared_mem_bytes": cand["shared_mem_bytes"],
                "cubin_sha256": cubin_sha,
                "cubin_b64": base64.b64encode(cubin_raw).decode("ascii"),
                "cuda_source": cand["cuda_source"],
                "tsim_cycles": int(timing["cycles"]),
                "tsim_predicted_us": timing.get("latency_us"),
                "tsim_wall_ms": wall_ms,
                "tsim_bottleneck": diag.get("bottleneck"),
                "tsim_stalls": diag.get("stall_breakdown_pct") or {},
                "regs_per_thread": comp.get("regs_per_thread"),
            })
            print(
                f"  [TSim CPU] {tname}/{cid}: "
                f"{timing['cycles']:,} cycles | {timing.get('latency_us'):.3f} us | "
                f"bottleneck={diag.get('bottleneck')} | wall={wall_ms:.0f} ms"
            )

        prereg_tasks.append({
            "name": tname,
            "grid": prereg_cands[0]["grid"],
            "block": prereg_cands[0]["block"],
            "shared_mem_bytes": prereg_cands[0]["shared_mem_bytes"],
            "seed": seed,
            "buffers": cupti_bufs,
            "args": task["args"],
            "candidates": prereg_cands,
        })

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target": target,
        "simulator_version": rz.get("version"),
        "tasks": prereg_tasks,
    }


def _print_comparison_table(chip: str, bundle: dict[str, Any], modal_report: dict[str, Any] | None) -> None:
    print(f"\n==================== TSim CPU vs Modal {chip.upper()} ====================")
    if modal_report is None:
        print("(TSim-only mode: Modal GPU run skipped; re-run with `modal run` to measure physical silicon.)")
    else:
        dev = modal_report.get("device", {})
        qa = modal_report.get("quantization_audit", {})
        print(
            f"Modal GPU: {dev.get('name')} | Timer: {modal_report.get('timer_backend')} | "
            f"Cold-L2: {modal_report.get('l2_flush_mib')} MiB | Quantized: {qa.get('quantized_detected')} | "
            f"GPU wall: {modal_report.get('gpu_wall_seconds')}s (~${modal_report.get('estimated_modal_usd')})"
        )

    phys_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    if modal_report:
        for t in modal_report.get("results", []):
            for c in t.get("candidates", []):
                phys_lookup[(t["task"], c["id"])] = c

    header = (
        f"{'Task / Candidate':44s} | {'TSim (us)':>10s} | {'Modal (us)':>10s} | "
        f"{'Err %':>7s} | {'GPU OK':>6s} | {'Top TSim Stall'}"
    )
    print(header)
    print("-" * len(header))
    for task in bundle["tasks"]:
        tname = task["name"]
        for c in task["candidates"]:
            sim_us = c.get("tsim_predicted_us")
            phys_rec = phys_lookup.get((tname, c["id"]))
            phys_us = phys_rec.get("gpu_median_us") if phys_rec else None
            ok_str = ("PASS" if phys_rec.get("correct") else "FAIL") if phys_rec else "-"
            if sim_us is not None and phys_us is not None and phys_us > 0:
                err_str = f"{(sim_us - phys_us) / phys_us * 100.0:+6.2f}%"
            else:
                err_str = "-"
            stalls = c.get("tsim_stalls") or {}
            top_stall = max(stalls.items(), key=lambda kv: kv[1])[0] if stalls else (c.get("tsim_bottleneck") or "-")
            top_pct = f" ({stalls[top_stall]:.0f}%)" if top_stall in stalls else ""
            sim_s = f"{sim_us:10.3f}" if sim_us is not None else f"{'-':>10s}"
            phys_s = f"{phys_us:10.3f}" if phys_us is not None else f"{'-':>10s}"
            label = f"{tname[:18]}/{c['id']}"[:44]
            print(f"{label:44s} | {sim_s} | {phys_s} | {err_str:>7s} | {ok_str:>6s} | {top_stall}{top_pct}")


def _measure_on_gpu(payload_json: str, chip: str, warmup: int, launches: int) -> dict[str, Any]:
    if "/opt/tsim_lib" not in sys.path:
        sys.path.insert(0, "/opt/tsim_lib")
    from cuda_harness import measure_preregistered_bundle_cupti  # type: ignore[import-not-found]

    spec = CHIP_SPECS[chip]
    return measure_preregistered_bundle_cupti(
        payload_json,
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


if modal is not None:
    image = (
        modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
        .add_local_dir(str(LIB_DIR), "/opt/tsim_lib")
    )
    app = modal.App("tsim-try-compare-modal", image=image)

    @app.function(gpu="H200", timeout=300, max_containers=1)
    def run_modal_h200(payload_json: str, warmup: int = 20, launches: int = 200) -> dict[str, Any]:
        return _measure_on_gpu(payload_json, "h200", warmup, launches)

    @app.function(gpu="B200", timeout=300, max_containers=1)
    def run_modal_b200(payload_json: str, warmup: int = 20, launches: int = 200) -> dict[str, Any]:
        return _measure_on_gpu(payload_json, "b200", warmup, launches)

    @app.function(gpu="B300", timeout=300, max_containers=1)
    def run_modal_b300(payload_json: str, warmup: int = 20, launches: int = 200) -> dict[str, Any]:
        return _measure_on_gpu(payload_json, "b300", warmup, launches)

    @app.local_entrypoint()
    def main(
        chip: str = "h200",
        preset: str = "rmsnorm",
        cu: str = "",
        spec: str = "",
        api_url: str = "",
        output: str = "",
        warmup: int = 20,
        launches: int = 200,
        tsim_only: bool = False,
        dry_run: bool = False,
    ) -> None:
        _run_cli(
            chip=chip,
            preset=preset,
            cu=cu,
            spec=spec,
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
    preset: str,
    cu: str,
    spec: str,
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

    if cu:
        if not spec:
            raise ValueError("--spec <spec.json> is required when passing --cu <kernel.cu>")
        tasks = _build_custom_task(Path(cu), Path(spec))
    else:
        tasks = _build_preset_tasks(chip, preset)

    ncands = sum(len(t["candidates"]) for t in tasks)
    print(f"Target: {CHIP_SPECS[chip]['target']} | Tasks: {len(tasks)} | Candidates: {ncands}")
    if dry_run:
        for t in tasks:
            print(f"  {t['name']}: {[c['id'] for c in t['candidates']]}")
        print("Dry run complete (no API calls or Modal jobs started).")
        return

    bundle = _compile_and_simulate_tsim(chip=chip, tasks=tasks, api_url=api_url)
    modal_report: dict[str, Any] | None = None

    if not tsim_only:
        if not use_modal or modal is None:
            raise SystemExit(
                "To run physical GPU timing on Modal, install Modal (`pip install modal && modal setup`) "
                "and invoke via `modal run 01-inference-optimization/modal_compare.py ...`, "
                "or pass `--tsim-only` to run CPU simulation only."
            )
        fn_map = {"h200": run_modal_h200, "b200": run_modal_b200, "b300": run_modal_b300}
        payload_json = json.dumps(bundle, indent=2) + "\n"
        print(f"\nSubmitting identical SHA-256-locked CUBIN(s) to Modal {chip.upper()} (32 ns CUPTI)...")
        modal_report = fn_map[chip].remote(payload_json, warmup=warmup, launches=launches)

    _print_comparison_table(chip, bundle, modal_report)

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Strip base64 cubins from the human-readable comparison receipt while keeping cubin_sha256
        compact_bundle = json.loads(json.dumps(bundle))
        for t in compact_bundle["tasks"]:
            for c in t["candidates"]:
                c.pop("cubin_b64", None)
        combined = {"tsim": compact_bundle, "modal_cupti": modal_report}
        out_path.write_text(json.dumps(combined, indent=2) + "\n")
        print(f"\nSaved comparison receipt to {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compare TSim CPU vs physical Modal GPU on the exact same CUBIN.")
    ap.add_argument("--chip", default="h200", choices=tuple(CHIP_SPECS))
    ap.add_argument("--preset", default="rmsnorm", choices=("rmsnorm", "swiglu", "decode_proj", "all"))
    ap.add_argument("--cu", default="", help="Path to a custom CUDA .cu file")
    ap.add_argument("--spec", default="", help="Path to JSON launch/buffer spec for --cu")
    ap.add_argument("--api-url", default=os.environ.get("TSIM_API_URL") or "https://api.sim.theoric.com")
    ap.add_argument("--output", default="", help="Optional path to save JSON comparison receipt")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--launches", type=int, default=200)
    ap.add_argument("--tsim-only", action="store_true", help="Run TSim CPU compile+simulate only (no Modal GPU)")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without making API or Modal calls")
    ns = ap.parse_args()
    _run_cli(
        chip=ns.chip,
        preset=ns.preset,
        cu=ns.cu,
        spec=ns.spec,
        api_url=ns.api_url,
        output=ns.output,
        warmup=ns.warmup,
        launches=ns.launches,
        tsim_only=ns.tsim_only,
        dry_run=ns.dry_run,
        use_modal=False,
    )
