# Methodology: Correctness, Safety & Timing Fidelity

## 1. Correctness protocol

**Execution model.** TSim decodes the compiled CUBIN that `nvcc` or `ptxas` produced, the same binary the GPU runs. Each SASS instruction then executes from a pure-data `InstrRow` that specifies operand semantics, modifiers, and timing effects. Six independent interpreters consume the same rows: architectural, timed, symbolic lift, symbolic safety, loop-fold, and spatial-quotient. They must agree on all 10,597 rows. A one-off shortcut in any single path breaks that agreement and fails CI.

**Physical equivalence.** For each silicon comparison:
1. Compile once and fix the CUBIN SHA-256.
2. Run the CUBIN on a physical Modal GPU with deterministic seeded inputs and capture the output bytes.
3. Replay the identical CUBIN and inputs in TSim with `comparator = exact_bytes` (or `allclose` with stated tolerances for FP reductions where hardware ordering is unspecified).
4. Record both SHA-256 values. A pass requires the bytes to be identical (NRMSE `0.0`).

**Grading rules that resist reward hacking.**
- `NaN`/`Inf` outputs never pass, even when the expected bytes are the same bit pattern.
- `int64` outputs are compared as exact integers. They are never reduced through float64, which loses precision above 2^53.
- `speedup` is `null` whenever correctness fails.
- Every expected output element must be covered by a write. Unwritten output fails.

## 2. Safety protocol

| Fault class | TSim behaviour | Hardware cross-check |
| :--- | :--- | :--- |
| Unordered write/write with **differing** bytes (shared, global, cluster/DSMEM) | `runtime_error` + `race_fault {kind, space, address, pc, instruction, warp, other_warp, cycle}` | `compute-sanitizer --tool racecheck` reports a hazard |
| Unordered write/write with **identical** bytes | Allowed. All writers stay in the history, so a later unordered read still faults | `racecheck` reports 0 hazards (H100 identical-byte control, THE-347) |
| Unordered read-after-write | Fault | `racecheck` hazard |
| Out-of-bounds or unmapped access | `runtime_error` + `memory_fault {access, space, address, pc, instruction, warp}` | `compute-sanitizer --tool memcheck` error |
| Data-dependent control flow or address on an omitted (`timing_only`) input | `refused` / `CONCRETE_INPUTS_REQUIRED`, `timing = null` | n/a. TSim does not guess |
| Unmodelled instruction or descriptor | `refused` / `UNSUPPORTED_OPCODE` or a trap with the exact SASS text | n/a |

`modal_validate_claims.py` runs three of these probes (conflicting shared WAW, equal-value shared WAW, global OOB write) as the same CUBIN on TSim and under `compute-sanitizer` on a physical Modal GPU, then reports parity.

## 3. Calibration provenance

Every NVIDIA timing constant carries one of three tiers:

- **Tier 1, silicon-probed.** Isolated by a single-variable microbenchmark (`clock64`, a CUPTI ladder, or an NCU counter).
- **Tier 2, ISA or architectural invariant.** Warp width, sector size, SM count, L2 capacity, predicated-off semantics.
- **Tier 3, residual-fit.** Physically motivated, but the exact value was fit to multi-factor residuals. Kept to a minimum and marked for future probing.

| Parameter | H200 | B200 | B300 | Tier | Probe evidence |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Active SM clock | 1,980 MHz | 1,965 MHz | 2,032 MHz | 1 | NCU long-probe + `fma_chain_u16` anchor (within 0.5%) |
| Launch floor (CUPTI) | 546 ns | 1,480 ns | 1,356 ns | 1 | `P4a` empty-grid + startup ICache refill delta |
| CTA admission / refill | 4/cyc · 448 c | 2/cyc · 928 c | 2/cyc · 704 c | 1 | Dispatch probes (`b3` refill ladder) |
| L1 / shared latency | 33 c / 23 c | 40 c / 29 c | 40 c / 29 c | 1 | Pointer-chase probes |
| L2 latency | 283 c | 285 c | 289 c | 1 | Pointer-chase OLS |
| HBM latency | 662 c | 795 c | 815 c | 1 | 6-point pointer-chase OLS |
| Sustained HBM bandwidth | 4.05 TB/s | 6.11 TB/s | 6.22 TB/s | 1 | Streaming probes |
| Barrier release | 6 c + 2 c/warp | 12 c + 2 c/warp | 12 c + 2 c/warp | 1 | `P1` 1–32-warp fan-out (Panel A) |
| ICache | 32 KiB + warm 128 KiB L1.5 | same | same | 1 | `P2` 2–128 KiB footprint + 14 KiB dead-gap (Panel B) |
| HBM sharing | fair-share fluid queue | same | same | 1/2 | `P4b` 1-round vs 2-round full-chip bursts |
| Sparse gather replay cost | 242 c | 208 c | 208 c | 3 | `P3b` measured 44–52 c. **Known over-charge, queued for cleanup** |

The four-probe Tier-3 collapse campaign (`P1`–`P4`) cost **$0.135** of Modal GPU time across all three chips.

## 4. Timing accuracy metrics

All headline timing comparisons use:

- **Timer:** `CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL` (`CUpti_ActivityKernel10`, 32 ns device timestamps). It never uses `cuEventElapsedTime`, which quantizes to 2.048 µs. Each receipt runs an automatic quantization audit.
- **Cache state:** an asynchronous cold-L2 flush of at least 1.25× physical L2 before every launch (96 MiB on H200, 80 MiB on H100, 160 MiB on B200/B300).
- **Trials:** 20 warmups, then 100–200 measurements in a deterministic, randomized interleaved order across candidates (`seed = 20261127`). The median is reported, with p10 and p90.
- **Scoring:** within-task Spearman ρ, Kendall τ_b, **>10% pairwise inversions** (pairs whose physical durations differ by more than 10% but whose predicted order is reversed), and **full MAE with no trimming**. Pooled cross-task correlations are never the headline, because pooling a 2 µs kernel with a 300 µs kernel inflates ρ.
- **Held-out discipline:** for the H100 attention study, the partial-tail shape was fixed **before** capture and excluded from calibration.

## 5. Determinism

TSim is a pure deterministic state machine. Identical requests produce identical cycles, stalls, and output bytes, regardless of host load, concurrency, or worker count. The batch-permutation law (`eval([A, B]) == [eval([A]), eval([B])]`) and the acceleration zero-drift law (`LoopFold`, `StreamFold`, `SpatialQuotient`, and parallel epochs must match plain stepping exactly) are enforced in CI. `validate_tsim_claims.py` checks repeat-run equality live, and the CPU soak receipt shows one cycle count (`30,981`) across 32 concurrent rounds.

## 6. What this study does not claim

- Accuracy on kernels that hit the gaps listed in [WRITEUP.md §5](WRITEUP.md#5-known-limitations-from-the-same-audit). Those fail closed.
- Multi-GPU, NVLink, or NVSHMEM timing.
- AMD CDNA timing accuracy. CDNA functional replay is bit-exact, but silicon timing calibration is still pending.
- That the hosted API at evaluation time matches the archived simulator revisions byte for byte. Always compare `simulator_version` and CUBIN digests.
