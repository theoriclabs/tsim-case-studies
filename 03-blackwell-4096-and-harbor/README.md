# Study 03: 4096³ Blackwell B200 Calibration & CPU Harbor Drop-In

This directory contains SHA-256-locked physical NVIDIA B200 receipts covering **39 production-scale `4096³` dense `tcgen05` GEMM schedules** (`FP16`, `FP8`, `NVFP4`, `0.16 ms – 11.44 ms`), alongside the companion MIT-licensed CPU Harbor starter template in [`../harbor-tsim-template/`](../harbor-tsim-template/README.md).

## Quick verification (~1 second, zero accounts, zero GPU)

```sh
python3 03-blackwell-4096-and-harbor/check_archive.py
```

Regenerate both SVG/PNG figures from the archived receipts:

```sh
python3 03-blackwell-4096-and-harbor/plot_results.py
```

## Files

- [WRITEUP.md](WRITEUP.md) — Executive summary, complete 39-kernel comparison tables, and Harbor 2-stage grading overview.
- [METHODOLOGY.md](METHODOLOGY.md) — Physical B200 harness protocol, Tier-1 silicon physics fixes, readiness thresholds, and known residuals.
- [check_archive.py](check_archive.py) — Verifies provenance SHA-256 digests, recomputes all 6 `(precision, regime)` MAEs from raw per-kernel rows, and checks readiness gates (`≤ 10%` full FP16, `≤ 15%` slice MAE, `τ_b ≥ 0.80`, `0.0%` top-1 regret).
- [plot_results.py](plot_results.py) — Rebuilds `plots/b200_4096_parity.{svg,png}` and `plots/b200_4096_before_after.{svg,png}`.
- `receipts/` — Sanitized calibrated & pre-calibration residual ledgers, all 3 physical B200 campaign receipts, and `release-provenance.json`.
- [`../harbor-tsim-template/`](../harbor-tsim-template/README.md) — Complete drop-in `gpus = 0` Harbor RL task suite (`4` runnable tasks across CUDA C++ & Triton 3.x with `task.toml`, CPU `Dockerfile`, starter + optimized solutions, and zero-dependency `tsim-client` graders using concrete `verify_and_time` + full-scale `timing_only` + `symbolic_verification: sampled_cta`).
