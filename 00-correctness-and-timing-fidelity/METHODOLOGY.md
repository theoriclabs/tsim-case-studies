# Methodology: Correctness, Safety & Timing Fidelity

## 1. Functional correctness protocol

**Execution model.** TSim decodes and executes the exact compiled CUBIN produced by `nvcc` or `ptxas`—the same binary that runs on physical hardware. Each SASS instruction is defined once in a unified ISA semantics table shared across functional execution, timed simulation, symbolic safety verification, and zero-drift loop/grid acceleration. All 10,597 instruction definitions are checked for cross-path agreement in CI.

**Physical equivalence.** For every hardware comparison:
1. Compile once and lock the CUBIN SHA-256 digest.
2. Execute the CUBIN on a physical GPU with deterministic seeded inputs and capture output bytes.
3. Replay the identical CUBIN and inputs in TSim using `exact_bytes` (or stated `allclose` tolerances where floating-point reduction order is hardware-defined).
4. Verify both digests match; `exact_bytes` requires NRMSE `0.0`.

**Anti-reward-hacking grading rules:**
- `NaN` and `Inf` outputs always fail, even if the reference buffer contains the same bit pattern.
- `int64` outputs are compared as exact integers (never cast through `float64`).
- `speedup` is `null` whenever correctness fails.
- Every expected output element must be written; unwritten outputs fail.

## 2. Safety & sanitizer parity protocol

| Fault class | TSim behavior | Hardware cross-check |
| :--- | :--- | :--- |
| Unordered write/write with **differing** bytes (shared, global, cluster/DSMEM) | `runtime_error` + `race_fault {kind, space, address, pc, instruction, warp, other_warp, cycle}` | `compute-sanitizer --tool racecheck` reports a hazard |
| Unordered write/write with **identical** bytes | Permitted; writer history is preserved so any subsequent unordered read still faults | `racecheck` reports 0 hazards (verified on H100) |
| Unordered read-after-write | `race_fault` | `racecheck` hazard |
| Out-of-bounds or unmapped access | `runtime_error` + `memory_fault {access, space, address, pc, instruction, warp}` | `compute-sanitizer --tool memcheck` error |
| Data-dependent branch or address on omitted (`timing_only`) input | `refused` / `CONCRETE_INPUTS_REQUIRED`, `timing = null` | Fail-closed (TSim never guesses missing inputs) |
| Unmodeled instruction or descriptor | `refused` / `UNSUPPORTED_OPCODE` with exact SASS text | Fail-closed |

[`modal_validate_claims.py`](modal_validate_claims.py) runs three live safety probes (conflicting shared WAW, equal-value shared WAW, global OOB write) as identical CUBINs on TSim and under `compute-sanitizer` on physical Modal GPUs.

## 3. Calibration provenance

Every timing constant in TSim's NVIDIA hardware model is classified by provenance:

- **Silicon-probed:** Isolated by a single-variable hardware microbenchmark (`clock64`, CUPTI ladder, or Nsight Compute counter).
- **Hardware / ISA invariant:** Fixed by architectural specification (warp width, cache-line/sector geometry, SM count, L2 capacity, predicated-off execution semantics).
- **Residual-inferred (flagged):** Physically motivated sub-mechanism whose constant was inferred from multi-factor residuals rather than an isolated single-variable probe; explicitly tracked for future isolation probing. Per-kernel multipliers are never used.

| Parameter | H200 | B200 | B300 | Provenance | Measurement evidence |
| :--- | :---: | :---: | :---: | :--- | :--- |
| Active SM clock | 1,980 MHz | 1,965 MHz | 2,032 MHz | Silicon-probed | NCU long-probe + unrolled FMA chain anchor (within 0.5%) |
| On-chip CUPTI dispatch floor | 546 ns | 1,480 ns | 1,356 ns | Silicon-probed | Empty-grid CUPTI ladder + startup ICache refill delta |
| CTA admission / refill | 4/cyc · 448 c | 2/cyc · 928 c | 2/cyc · 704 c | Silicon-probed | Multi-wave dispatch refill ladder |
| L1 / shared-memory latency | 33 c / 23 c | 40 c / 29 c | 40 c / 29 c | Silicon-probed | Pointer-chase latency probes |
| L2 latency | 283 c | 285 c | 289 c | Silicon-probed | Pointer-chase OLS |
| HBM latency | 662 c | 795 c | 815 c | Silicon-probed | 6-point working-set pointer-chase OLS |
| Sustained HBM bandwidth | 4.05 TB/s | 6.11 TB/s | 6.22 TB/s | Silicon-probed | Full-chip coalesced streaming probes |
| Barrier release | 6 c + 2 c/warp | 12 c + 2 c/warp | 12 c + 2 c/warp | Silicon-probed | 1–32-warp barrier fan-out sweep (Figure 1, Panel A) |
| Instruction cache | 32 KiB + warm 128 KiB L1.5 | same | same | Silicon-probed | 2–128 KiB footprint + 14 KiB dead-gap sweep (Figure 1, Panel B) |
| HBM bandwidth sharing | Fair-share fluid queue | same | same | Silicon-probed / Invariant | 1-round vs. 2-round serialized full-chip burst probes |
| Sparse gather replay cost | 242 c | 208 c | 208 c | Residual-inferred | Isolated sparse ladder measured 44–52 c; scheduled for decoupled cleanup |

## 4. Timing accuracy & measurement protocol

All headline silicon timing comparisons enforce:

- **On-device CUPTI timestamps (zero host launch overhead):** Hardware timings use `CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL` (`CUpti_ActivityKernel10`, `32 ns` device clock) exclusively. Host timers and `cuEventElapsedTime` (which quantizes to `2.048 µs`) are banned, and every receipt runs an automated quantization audit.
- **On-chip dispatch floor vs. pure SM cycles:** While host/driver launch cost (`~3–10 µs`) is excluded from CUPTI, CUPTI still captures a small on-chip GigaThread dispatch/drain span (`0.55 µs` on H200, `1.36–1.48 µs` on B200/B300), which TSim adds when converting pure SM `cycles` to `predicted_us`. RL reward functions can score directly on raw simulated `cycles` with zero dispatch floor.
- **Cold-L2 cache flushing:** Every timed launch is preceded by an asynchronous device memset flushing at least `1.25×` physical L2 capacity (`96 MiB` H200, `80 MiB` H100, `160 MiB` B200/B300).
- **Randomized interleaved trials:** `20` warmups followed by `100–200` interleaved launches (`seed = 20261127`), reporting exact medians plus `p10`/`p90`.
- **Within-task ranking & untrimmed MAE:** Ranking is evaluated within each operator using Spearman `ρ`, Kendall `τ_b`, and **`>10%` pairwise inversions** (never inflated by pooling `2 µs` and `300 µs` tasks), alongside full untrimmed MAE.
- **Held-out discipline:** For the H100 FlashAttention study, partial-tail shapes were fixed prior to capture and held out from calibration.

## 5. Determinism

TSim is a pure deterministic state machine: identical requests always produce identical cycles, stalls, and output bytes regardless of host load, concurrency, or worker count. Batch-permutation invariance and zero-drift acceleration parity (symbolic loop/stream folding, spatial quotienting, and parallel timing epochs matching plain cycle-by-cycle stepping exactly) are verified continuously. [`validate_tsim_claims.py`](validate_tsim_claims.py) checks repeat-run equality live, and the 32-round CPU concurrency soak receipt records an identical cycle count (`30,981`) across every request.

## 6. Explicit scope boundaries

This study does **not** claim:
- Coverage of kernels hitting the fail-closed gaps listed in [WRITEUP.md §5](WRITEUP.md#5-known-simulator-boundaries-from-the-same-corpus-audit).
- Multi-GPU, NVLink, or NVSHMEM collective timing.
- Silicon-paired timing measurements on production kernels `≥1 ms` yet (archived silicon pairs span `1.5–326 µs`; symbolic loop folding enables fast CPU simulation of `≥1 ms` shapes and can be validated side-by-side via Study 01's `modal_compare.py`).
- AMD CDNA timing calibration (functional replay is bit-exact; silicon timing calibration is in progress).
- Byte-for-byte identity between the live hosted API and historical archive snapshots—always compare `simulator_version` and CUBIN SHA-256 digests.
