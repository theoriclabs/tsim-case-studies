#!/usr/bin/env python3
"""Offline integrity and metric verification for Study 03 (4096^3 B200 tcgen05 calibration)."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent

MIN_TAU_B = 0.80
MAX_FULL_ABS_PCT = 10.0
MAX_SAMPLED_MEAN_ABS_PCT = 15.0


def load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def check() -> None:
    prov = load("receipts/release-provenance.json")
    for rel, meta in prov["files"].items():
        actual = sha256((ROOT / rel).read_bytes()).hexdigest()
        assert actual == meta["export_sha256"], (
            f"SHA-256 mismatch for {rel}: got {actual}, expected {meta['export_sha256']}"
        )

    cal = load("receipts/b200-4096-calibrated-residuals.json")
    pre = load("receipts/b200-4096-pre-calibration-residuals.json")

    assert cal["calibrated"] is True, "expected calibrated=true"
    assert cal["fittedParameters"] == 0, f"expected 0 fitted parameters, got {cal['fittedParameters']}"
    assert pre["calibrated"] is False, "expected pre-calibration baseline calibrated=false"

    # Cross-check measurement hashes against source_sha256 in provenance
    source_by_name = {m["source_name"]: m["source_sha256"] for m in prov["files"].values()}
    for meas_name, meas_sha in cal["measurements"].items():
        assert source_by_name.get(meas_name) == meas_sha, (
            f"Measurement hash mismatch for {meas_name}"
        )

    # Full-grid FP16 anchor check
    for regime in ("warm", "evicted"):
        entry = cal["full"][regime]["withDispatch"]
        signed = float(entry["signedPct"])
        assert abs(signed) <= MAX_FULL_ABS_PCT, (
            f"Full-grid {regime} error {signed:.2f}% exceeds {MAX_FULL_ABS_PCT}%"
        )

    total_kernels = 0
    for prec, expected_count in (("fp16", 14), ("fp8", 14), ("nvfp4", 11)):
        body = cal["sampled"][prec]
        assert body["programCount"] == expected_count, (
            f"{prec}: expected {expected_count} programs, got {body['programCount']}"
        )
        total_kernels += expected_count
        for regime in ("warm", "evicted"):
            reg = body["regimes"][regime]
            rows = reg["rows"]
            assert len(rows) == expected_count
            recomputed_mae = sum(abs(float(r["signedPct"])) for r in rows.values()) / len(rows)
            reported_mae = float(reg["meanAbsolutePct"])
            assert abs(recomputed_mae - reported_mae) < 1e-4, (
                f"{prec}/{regime}: MAE mismatch {recomputed_mae:.6f} vs {reported_mae:.6f}"
            )
            assert reported_mae <= MAX_SAMPLED_MEAN_ABS_PCT, (
                f"{prec}/{regime}: MAE {reported_mae:.2f}% exceeds {MAX_SAMPLED_MEAN_ABS_PCT}%"
            )
            tau_b = float(reg["ranking"]["tauB"])
            assert tau_b >= MIN_TAU_B, f"{prec}/{regime}: tau_b {tau_b:.4f} < {MIN_TAU_B}"
            first_regret = reg["ranking"]["firstRegretPct"]
            assert all(abs(float(x)) < 1e-9 for x in first_regret), (
                f"{prec}/{regime}: expected 0.0% top-1 regret, got {first_regret}"
            )

        w_reg = body["regimes"]["warm"]
        e_reg = body["regimes"]["evicted"]
        print(
            f"{prec.upper():5s} ({expected_count:2d} kernels): "
            f"MAE {w_reg['meanAbsolutePct']:5.2f}% / {e_reg['meanAbsolutePct']:5.2f}% (warm/evict) | "
            f"tau_b {w_reg['ranking']['tauB']:.4f} / {e_reg['ranking']['tauB']:.4f} | "
            f"top-1 regret 0.0%"
        )

    assert total_kernels == 39
    w_full = cal["full"]["warm"]["withDispatch"]
    e_full = cal["full"]["evicted"]["withDispatch"]
    print(
        f"FULL FP16 (tc-32-2-4-async): {w_full['predictedUs']:.2f} us vs "
        f"{w_full['medianUs']:.2f} / {e_full['medianUs']:.2f} us "
        f"({w_full['signedPct']:+.2f}% / {e_full['signedPct']:+.2f}%)"
    )
    print(f"Study 03 archive OK: {total_kernels} physical B200 4096^3 kernels verified, 0 fitted parameters.")


if __name__ == "__main__":
    try:
        check()
    except AssertionError as exc:
        print(f"Study 03 archive check FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
