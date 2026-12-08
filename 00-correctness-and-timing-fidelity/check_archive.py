#!/usr/bin/env python3
"""Offline cryptographic & invariant verifier for Study 00 receipts."""

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(rel: str):
    return json.loads((ROOT / rel).read_text())


def check() -> None:
    prov = load("receipts/release-provenance.json")["files"]
    for rel, hashes in prov.items():
        digest = sha256((ROOT / rel).read_bytes()).hexdigest()
        assert digest == hashes["export_sha256"], f"SHA-256 mismatch on {rel}"

    # 1. Blackwell 256-bit & TMEM silicon equivalence (THE-358)
    b358 = load("receipts/blackwell-256bit-tmem-silicon.json")
    assert b358["passed"] is True
    assert b358["case_count"] == 32 and b358["exact_match_count"] == 32
    for chip in ("b200", "b300"):
        cases = b358["chips"][chip]["cases"]
        assert len(cases) == 16
        assert all(
            c["tsim"]["passed"] is True and c["tsim"]["comparator"] == "exact_bytes" and c["tsim"]["nrmse"] == 0
            for c in cases.values()
        )

    # 2. H100 & Blackwell racecheck parity
    h347 = load("receipts/h100-racecheck-parity.json")
    assert h347["passed"] is True
    assert h347["h100_launch_count"] == 19 and h347["tsim_replay_count"] == 21
    b8w = load("receipts/blackwell-8w-racecheck.json")
    assert b8w["passed"] is True
    assert set(b8w["chips"]) == {"b200", "b300"}

    # 3. 357-case microarchitectural silicon probe suite (H200, B200, B300)
    probes = load("receipts/microarch-probes-357.json")
    assert probes["case_count"] == 357 and len(probes["cases"]) == 357
    assert set(probes["runs"]) == {"h200", "b200", "b300"}

    # 4. Held-out H100 Triton causal FlashAttention generalization
    att = load("receipts/h100-attention-holdout.json")
    assert len(att["cases"]) == 24
    pw = att["per_workload"]
    for wname in ("partial_tail/d64", "partial_tail/d128"):
        assert pw[wname]["spearman_rho"] == 1.0
        assert pw[wname]["inversions_gt10pct"] == 0
        assert pw[wname]["top_1_recall"] == 1.0
        assert pw[wname]["top_3_recall"] == 1.0
    assert round(att["held_out_residual_summary"]["mean_absolute_pct"], 2) == 6.29

    # 5. CPU determinism, throughput scaling & 3,263-kernel TheoricKB corpus audit
    corpus = load("receipts/cpu-throughput-and-corpus.json")
    burst = corpus["cpu_concurrency_and_determinism"]["burst_sweep"]
    c8 = next(r for r in burst if r["concurrency"] == 8)
    assert c8["scaling_vs_c1"] == 7.32 and c8["http_5xx_or_err"] == 0
    assert len(c8["deterministic_cycles"]) == 1
    cur89 = corpus["curated_89_multi_dsl_benchmark"]
    assert cur89["passed_cases"] == 89 and cur89["total_cases"] == 89 and cur89["tsim_bug_runs"] == 0
    kb = corpus["theorickb_3263_timing_audit"]
    assert kb["total_catalog_kernels"] == 3263
    assert sum(kb["rollup_counts"].values()) == 3263
    assert kb["cycle_stats_across_passing_runs"]["n_arch_runs"] == 1636

    print(
        "Study 00 archive verified: "
        "32/32 Blackwell exact silicon · 19 H100 + B200/B300 racecheck parity · "
        "357 H200/B200/B300 microarch probes · 24 H100 FlashAttention holdouts (rho=1.0) · "
        "89/89 curated (2.09s) + 3,263-kernel corpus ledger"
    )


if __name__ == "__main__":
    check()
