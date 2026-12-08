#!/usr/bin/env python3
"""Reproduce physical H200, B200, and B300 CUPTI (32 ns) verification on Modal.

Runs the exact SHA-256-locked preregistered CUBIN bundles from this repository
(or a freshly generated bundle from `run_study.py`) on physical Modal GPUs using
`lib/cuda_harness.py` (`CUpti_ActivityKernel10`, 32 ns device timestamps,
randomized interleaved trial order, and cold-L2 flushes of 96 MiB on H200 and
160 MiB on Blackwell B200/B300).

Prerequisites:
  pip install modal
  modal setup

Usage:
  # Preview bundle hashes, candidate counts, and estimated cost ($0 spent)
  modal run 01-inference-optimization/modal_verify.py --chip all --dry-run

  # Verify one chip (~1.5–3s GPU wall time, ~$0.003–$0.005 on Modal)
  modal run 01-inference-optimization/modal_verify.py --chip h200
  modal run 01-inference-optimization/modal_verify.py --chip b200
  modal run 01-inference-optimization/modal_verify.py --chip b300

  # Verify all three chips in parallel on Modal (~$0.012 total GPU wall time)
  modal run 01-inference-optimization/modal_verify.py --chip all

  # Verify a fresh bundle produced by `run_study.py --target nvidia/h200_sxm --output runs/h200`
  modal run 01-inference-optimization/modal_verify.py --chip h200 --bundle runs/h200/preregistered.json
"""

from __future__ import annotations

import asyncio
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from typing import Any

import modal

ROOT = Path(__file__).resolve().parent
LIB_DIR = ROOT / "lib"

CHIP_SPECS: dict[str, dict[str, Any]] = {
    "h200": {
        "sku": "H200",
        "target": "nvidia/h200_sxm",
        "rate_usd_per_hr": 4.54,
        "flush_mib": 96,
        "prefix": "h200",
        "est_wall_s": 3.1,
    },
    "b200": {
        "sku": "B200",
        "target": "nvidia/b200_sxm",
        "rate_usd_per_hr": 6.25,
        "flush_mib": 160,
        "prefix": "gpu",
        "est_wall_s": 1.6,
    },
    "b300": {
        "sku": "B300",
        "target": "nvidia/b300_sxm",
        "rate_usd_per_hr": 6.25,
        "flush_mib": 160,
        "prefix": "gpu",
        "est_wall_s": 3.1,
    },
}

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
    .add_local_dir(str(LIB_DIR), "/opt/tsim_lib")
)
app = modal.App("tsim-case-study-cupti-verify", image=image)


def _run_cupti_on_gpu(
    payload_json: str,
    chip: str,
    warmup: int = 20,
    launches: int = 200,
    cold_l2: bool = True,
) -> dict[str, Any]:
    if "/opt/tsim_lib" not in sys.path:
        sys.path.insert(0, "/opt/tsim_lib")
    from cuda_harness import measure_preregistered_bundle_cupti  # type: ignore[import-not-found]

    spec = CHIP_SPECS[chip]
    prefix = spec["prefix"]
    return measure_preregistered_bundle_cupti(
        payload_json,
        sku_label=spec["sku"],
        rate_usd_per_hr=spec["rate_usd_per_hr"],
        warmup=warmup,
        launches=launches,
        cold_l2=cold_l2,
        l2_flush_mib=spec["flush_mib"],
        median_field=f"{prefix}_median_us",
        p10_field=f"{prefix}_p10_us",
        p90_field=f"{prefix}_p90_us",
        speedup_field=f"{prefix}_speedup",
    )


@app.function(gpu="H200", timeout=600, max_containers=1)
def verify_h200(payload_json: str, warmup: int = 20, launches: int = 200) -> dict[str, Any]:
    return _run_cupti_on_gpu(payload_json, "h200", warmup=warmup, launches=launches, cold_l2=True)


@app.function(gpu="B200", timeout=600, max_containers=1)
def verify_b200(payload_json: str, warmup: int = 20, launches: int = 200) -> dict[str, Any]:
    return _run_cupti_on_gpu(payload_json, "b200", warmup=warmup, launches=launches, cold_l2=True)


@app.function(gpu="B300", timeout=600, max_containers=1)
def verify_b300(payload_json: str, warmup: int = 20, launches: int = 200) -> dict[str, Any]:
    return _run_cupti_on_gpu(payload_json, "b300", warmup=warmup, launches=launches, cold_l2=True)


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


def _inversions_gt10(sim: list[float], phys: list[float]) -> tuple[int, int]:
    inv = tot = 0
    for i in range(len(phys)):
        for j in range(i + 1, len(phys)):
            hi, lo = max(phys[i], phys[j]), min(phys[i], phys[j])
            if lo > 0 and (hi - lo) / lo > 0.10:
                tot += 1
                if (phys[i] < phys[j] and sim[i] > sim[j]) or (phys[i] > phys[j] and sim[i] < sim[j]):
                    inv += 1
    return inv, tot


def _load_and_check_bundle(chip: str, bundle_path: str | None) -> tuple[Path, str, str]:
    spec = CHIP_SPECS[chip]
    if bundle_path:
        path = Path(bundle_path)
        source = path.read_text()
        digest = sha256(source.encode()).hexdigest()
        sidecar = path.with_suffix(path.suffix + ".sha256")
        if sidecar.exists():
            expected, name = sidecar.read_text().split()
            if name != path.name or digest != expected:
                raise ValueError(f"Bundle SHA-256 mismatch for {path}")
    else:
        path = ROOT / "receipts" / f"{chip}-preregistered.json"
        source = path.read_text()
        digest = sha256(source.encode()).hexdigest()
        archive = json.loads((ROOT / "receipts" / f"{chip}-cupti.json").read_text())
        if digest != archive["published_preregistered_sha256"]:
            raise ValueError(f"Archived bundle digest mismatch for {path}")

    parsed = json.loads(source)
    if parsed.get("target") != spec["target"]:
        raise ValueError(f"Expected target {spec['target']}, got {parsed.get('target')}")
    return path, source, digest


def _print_scorecard(chip: str, report: dict[str, Any], calibrated_rows: dict[str, Any]) -> None:
    spec = CHIP_SPECS[chip]
    chip_u = chip.upper()
    med_key = f"{spec['prefix']}_median_us"
    qa = report.get("quantization_audit", {})
    dev = report.get("device", {})
    print(f"\n==================== {chip_u} MODAL CUPTI SCORECARD ====================")
    print(
        f"Device: {dev.get('name')} | Timer: {report.get('timer_backend')} | "
        f"Cold-L2: {report.get('l2_flush_mib')} MiB | Quantized: {qa.get('quantized_detected')}"
    )
    print(
        f"GPU wall: {report.get('gpu_wall_seconds')} s | "
        f"Est. GPU compute: ${report.get('estimated_modal_usd')}"
    )

    all_errs: list[float] = []
    for task_rep in report.get("results", []):
        tname = task_rep["task"]
        sims: list[float] = []
        physs: list[float] = []
        errs: list[float] = []
        ok_cnt = 0
        for cand in task_rep["candidates"]:
            if cand.get("correct"):
                ok_cnt += 1
            phys = float(cand[med_key])
            cal_key = f"{chip_u}/{tname}/{cand['id']}"
            sim = calibrated_rows.get(cal_key, {}).get("sim_us")
            if sim is None:
                sim = cand.get("tsim_predicted_us")
            if sim is not None:
                sim_f = float(sim)
                sims.append(sim_f)
                physs.append(phys)
                err = abs(sim_f - phys) / phys * 100.0
                errs.append(err)
                all_errs.append(err)
        n = len(task_rep["candidates"])
        if sims:
            rho = _spearman(sims, physs)
            inv, tot = _inversions_gt10(sims, physs)
            mae = sum(errs) / len(errs)
            print(
                f"  {tname:30s} | ok={ok_cnt}/{n} | MAE={mae:5.2f}% | "
                f"Spearman={rho:.4f} | >10% inv={inv}/{tot}"
            )
        else:
            print(f"  {tname:30s} | ok={ok_cnt}/{n}")

    if all_errs:
        print(f"  OVERALL {chip_u}: n={len(all_errs)} | MAE={sum(all_errs)/len(all_errs):.2f}%")

    ml = report.get("multilaunch_layer")
    if ml:
        sp_key = f"{spec['prefix']}_speedup"
        b = ml["baseline"]
        w = ml["winner"]
        print(
            f"  3-Launch Chain: span {b[med_key]:.3f} -> {w[med_key]:.3f} us "
            f"({ml[sp_key]:.2f}x) | kernel sum {b['kernel_sum_median_us']:.3f} -> "
            f"{w['kernel_sum_median_us']:.3f} us "
            f"({b['kernel_sum_median_us']/w['kernel_sum_median_us']:.2f}x)"
        )


@app.local_entrypoint()
async def main(
    chip: str = "h200",
    bundle: str = "",
    output_dir: str = "runs/modal",
    warmup: int = 20,
    launches: int = 200,
    dry_run: bool = False,
) -> None:
    if chip == "all":
        if bundle:
            raise ValueError("--bundle can only be used with a single --chip (h200, b200, or b300)")
        targets = ["h200", "b200", "b300"]
    elif chip in CHIP_SPECS:
        targets = [chip]
    else:
        raise ValueError(f"Unsupported --chip {chip!r}; choose h200, b200, b300, or all")

    cal_path = ROOT / "receipts" / "calibrated-replay.json"
    cal_rows = json.loads(cal_path.read_text()).get("rows", {}) if cal_path.exists() else {}

    prepared: list[tuple[str, Path, str, str]] = []
    for t in targets:
        bpath, source, digest = _load_and_check_bundle(t, bundle or None)
        parsed = json.loads(source)
        ncands = sum(len(task["candidates"]) for task in parsed["tasks"])
        spec = CHIP_SPECS[t]
        est_usd = spec["rate_usd_per_hr"] * spec["est_wall_s"] / 3600.0
        print(
            f"[{t.upper()}] bundle={bpath} sha256={digest[:16]}... "
            f"candidates={ncands} flush={spec['flush_mib']}MiB "
            f"est_gpu_wall~{spec['est_wall_s']:.1f}s (~${est_usd:.4f})"
        )
        prepared.append((t, bpath, source, digest))

    if dry_run:
        print("\nDry run complete (no Modal GPU containers launched).")
        return

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    fn_map = {"h200": verify_h200, "b200": verify_b200, "b300": verify_b300}

    async def run_one(t: str, _bpath: Path, source: str, digest: str) -> None:
        call = await fn_map[t].spawn.aio(source, warmup, launches)
        print(f"[{t.upper()}] spawned Modal CUPTI job {call.object_id}")
        report = await call.get.aio(timeout=600)
        report["modal_call_id"] = call.object_id
        report["verified_bundle_sha256"] = digest
        out_path = out_root / f"{t}-cupti.json"
        raw = (json.dumps(report, indent=2) + "\n").encode("utf-8")
        out_path.write_bytes(raw)
        out_sha = sha256(raw).hexdigest()
        (out_root / f"{t}-cupti.json.sha256").write_text(f"{out_sha}  {out_path.name}\n")
        _print_scorecard(t, report, cal_rows if not bundle else {})
        print(f"[{t.upper()}] wrote {out_path} (sha256={out_sha[:16]}...)")

    await asyncio.gather(*(run_one(*item) for item in prepared))
