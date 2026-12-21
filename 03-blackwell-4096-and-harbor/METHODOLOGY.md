# Study 03 Methodology & Provenance

## 1. Physical NVIDIA B200 Measurement Protocol

All 39 unique `4096 × 4096 × 4096` dense GEMM schedules were measured across three frozen campaigns on physical NVIDIA B200 SXM hardware:

- **GPU:** `NVIDIA B200` (Compute Capability `10.0`, `148` SMs, `126.5 MiB` / `132,644,864 B` L2 cache, SM clock `1965 MHz`, memory clock `3996 MHz`)
- **Software stack:** CUDA `13.0.0` (`nvidia/cuda:13.0.0-devel-ubuntu24.04`), driver `620.70.10`, cuBLAS `130000`
- **Timer:** `cuEventElapsedTime_v2` over `n = 31` timed repeats per `(program, regime)` after warmup, reporting median, `p10`, `p90`, and MAD
- **Cache regimes:**
  - `warm`: repeated launches without flushing L2 between timed iterations
  - `evicted`: explicit `253 MiB` (`265,289,728 B`, `2×` L2) eviction sweep before every timed launch
- **Correctness & guard checks:** Every kernel was numerically verified on both permutation and dense matrices with intact guard canary bytes (`guardsIntact = true`, `inputsIntact = true`) before any timing entered the ledger. Non-passing candidates from exploratory TMA/grouped menus were excluded from timing error aggregates.

## 2. Simulator Evaluation & Readiness Gate

The simulator model uses **zero fitted regression parameters** (`fittedParameters = 0`). All six Blackwell microarchitectural updates promoted into the production B200 profile were derived from isolated single-variable silicon probes:

1. `tcgen05` SM residency limit (`maxCtasPerSm = 1` for TMEM-resident kernels)
2. Finite aggregate L2 sector service calendar (`21.25 TB/s` chip-wide)
3. TMA contiguous-span issue pacing (`1` `dim0` span/cycle)
4. Non-local L1 MSHR tag occupancy
5. `tcgen05` MMA pipeline depth (`432 / 384` cycles) + `rdBar` + `43`-cycle `FENCE.VIEW.ASYNC.S`
6. Blackwell `cp.async` shared-memory bank/LSU pacing

Readiness thresholds enforced offline by [`check_archive.py`](check_archive.py):

- `calibrated == true` and `fittedParameters == 0`
- Full-grid FP16 (`tc-32-2-4-async`, `SpatialQuotient` in `1.35 s` CPU) absolute error `≤ 10.0%` on both warm and evicted regimes (observed: `-8.23%` / `-8.42%`)
- Mean absolute error `≤ 15.0%` across every `(precision, regime)` slice (observed: `9.11% – 12.24%`)
- Pairwise ranking Kendall $\tau_b \ge 0.80$ across every `(precision, regime)` slice (observed: `0.8242 – 0.9542`)

## 3. Sanitization & Reproducibility

Public exports omit only internal tracking metadata (`ticket`) and ephemeral cloud provider call identifiers (`modalCallId`). Every numerical measurement, timing percentile, hash digest, and ranking statistic is preserved verbatim. Original source digests and public export SHA-256 digests are recorded in [`receipts/release-provenance.json`](receipts/release-provenance.json).

## 4. Known Residual Characteristics

The largest signed residuals appear on two opposing corners of the schedule space:
- **`.2CTA` multicast TMA schedules** (`tma-2cta-n128-g4-s4-sw8`, `tma-2cta-n64-s6`): TSim currently underpredicts by `-15%` to `-21%` (both warm and evicted), while still ranking `.2CTA` schedules `#1` with `0.0%` top-1 regret.
- **Uncoalesced `32B` bulk-copy boxes** (`bulk-128-g1`): TSim overpredicts by `+23%` to `+31%` on FP16/FP8 (vs. `-7.9%` to `+1.8%` on NVFP4) due to conservative line-amplification accounting.

Both residuals are preserved verbatim in the archive and highlighted in the parity plots.
