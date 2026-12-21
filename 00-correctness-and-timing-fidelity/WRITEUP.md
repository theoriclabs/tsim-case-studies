# Study 00: Correctness, Safety & Timing Fidelity

Before trusting a GPU simulator to guide kernel optimization (Study 01) or score RL rollouts (Study 02), four questions matter: **Does it compute the exact right answer? Does it catch races and memory bugs that silently corrupt real GPUs? Does it fail closed when it can't answer? Does its timing track real silicon on unseen kernels?**

This study backs each claim with runnable checks, SHA-256-locked physical GPU receipts, or both—and explicitly documents current simulator boundaries.

| Claim | How it's verified | Result |
| :--- | :--- | :--- |
| **Bit-exact functional semantics** | Physical Modal B200 & B300 captures of 256-bit loads, BF16/FP16 `tcgen05` dots, rowmax, and FlashAttention fwd/bwd ([receipt](receipts/blackwell-256bit-tmem-silicon.json)) | **32 / 32** `exact_bytes` matches (NRMSE `0.0`) |
| **Hardware sanitizer parity for races** | NVIDIA `compute-sanitizer --tool racecheck` on 19 physical H100 launches vs. 21 TSim replays ([receipt](receipts/h100-racecheck-parity.json)), plus 4-warp/8-warp fused BF16 on B200/B300 ([receipt](receipts/blackwell-8w-racecheck.json)) | Fault locations and verdicts **agree**, including value-aware equal-byte WAW semantics |
| **Fail-closed safety** | Live checks in [`validate_tsim_claims.py`](validate_tsim_claims.py) | Conflicting WAW → located `race_fault`; equal-value WAW → `ok`; OOB write → located `memory_fault`; bit-identical `NaN` output → **rejected**; missing data-dependent input → `CONCRETE_INPUTS_REQUIRED` with **no fabricated timing** |
| **Deterministic timing** | Repeat evaluations in `validate_tsim_claims.py` and 32-round CPU concurrency soak ([receipt](receipts/cpu-throughput-and-corpus.json)) | **0.000%** cycle variance; identical `30,981` cycles across every concurrent response |
| **Silicon-probed microarchitecture** | 357 single-variable Modal CUPTI probes on H200, B200, and B300 covering barrier fan-out, 2–128 KiB ICache, L2/HBM streams, and 1–3,584 CTA dispatch ([receipt](receipts/microarch-probes-357.json)) | Timing constants traced to isolated hardware probes ([calibration ledger](METHODOLOGY.md#3-calibration-provenance)) |
| **Held-out generalization** | 24 Triton causal FlashAttention variants on physical H100; partial-tail shapes were fixed before capture and excluded from calibration ([receipt](receipts/h100-attention-holdout.json)) | Held-out **ρ = 1.0**, top-1 and top-3 recall **100%**, **6.29%** MAE (**2.99%** across 11/12 non-evicted configs; see §3) |
| **Timing accuracy on locked kernels** | 57 preregistered CUBINs across H200/B200/B300 (Study 01 [calibrated replay](../01-inference-optimization/receipts/calibrated-replay.json)) + 39 physical B200 `4096³` `tcgen05` GEMMs ([Study 03](../03-blackwell-4096-and-harbor/WRITEUP.md)) | Decode/fusion MAE **4.01% / 2.57% / 2.30%** (**0/133** `>10%` inversions) · `4096³` (`0.16–11.44 ms`) B200 MAE **9.11–12.24%**, **τ_b = 0.824–0.954**, **0.0%** top-1 regret (`0` fitted params) |
| **Breadth & CPU speed** | 3,263-kernel open-source GPU corpus audit plus an 89-kernel curated multi-DSL suite ([receipt](receipts/cpu-throughput-and-corpus.json)) | **964** real-world kernels across 8 DSLs simulated; **89/89** curated kernels pass in **2.09 s** on an 8-core laptop CPU (**7.32×** scaling across 8 cores) |

![Microarchitectural silicon probes and CPU scaling](plots/microarch-physics.png)

## 1. Correctness: bit-exact against silicon

TSim executes compiled NVIDIA CUBIN binaries instruction by instruction from a unified SASS ISA specification rather than an approximate analytical cost model. Because it executes real register, shared-memory, tensor-core, and memory semantics, simulated output tensors can be compared byte for byte against physical GPUs.

- **Blackwell 256-bit memory and tensor-core paths.** Sixteen kernels per SKU ran on physical B200 and B300: `LDG/STG.E.ENL2.256` register ordering, twelve BF16/FP16 `tcgen05` dot variants at 4 and 8 warps, a rowmax store, and Triton FlashAttention forward and backward. TSim replayed each locked CUBIN and matched physical silicon output **bit-for-bit in 32 of 32 cases** (NRMSE `0.0`).
- **Continuous conformance suite.** Across release checks, TSim validates 39/39 H200 and 56/56 B200/B300 physical-CUBIN fixtures, **504 dual-verified B200 CPU workloads** (with **578/578** mutated references rejected), 81/81 Qwen3.5 PTX kernels against an independent reference, 542 frozen silicon instruction captures (48,288 test vectors), cross-interpreter parity across all **11,114** SASS instruction definitions (**22,504** automated checks), and a 30/30 soundness red-team mutant suite (ensuring checks reject silent bugs like accepting bit-identical `NaN` outputs).
- **Zero-buffer full-scale verification (`symbolic_verification`).** Alongside concrete `verify_and_time` for small/adversarial shapes, TSim exposes `safety_only` (static bounds, overflow, coverage, and race safety), `sampled_cta` (sparse virtual-page concrete checks on representative CTAs at full production shape with zero materialized output bytes), and `full_symbolic` (exact real-arithmetic equivalence + hardware finite-precision error bounds) directly through `tsim-client` (`pip install https://sim.theoric.com/sdk/tsim_client-0.1.0-py3-none-any.whl`).

## 2. Safety: catching what real GPUs hide

On real hardware, a data race or out-of-bounds write often slips past silently—returning plausible numbers or wedging the CUDA context with a sticky `cudaErrorIllegalAddress`. In an RL reward loop or automated kernel search, silent corruption and wedged GPU workers are worse than a clean failure. TSim fails closed and pinpoints the exact fault site:

```text
$ python3 00-correctness-and-timing-fidelity/validate_tsim_claims.py --target nvidia/h200_sxm
6. Value-aware WAW race vs. equal-value WAW     PASS   Conflicting WAW faulted (pc=144 warps=0↔1) · equal-value WAW passed
7. Out-of-bounds global write memory_fault      PASS   OOB write caught deterministically (pc=64) · no context hang
4. Anti-reward-hacking NaN output rejection     PASS   Bit-identical quiet-NaN output rejected (passed=False)
5. Data-dependent input guard (missing buffer)  PASS   CONCRETE_INPUTS_REQUIRED · zero fabricated timing
```

The race detector is value-aware: two warps writing the **same bytes** to the same address without ordering do not trigger a fault, matching `compute-sanitizer --tool racecheck`. Differing bytes—or an unordered read after a write—fault with the cycle, address, PC, SASS instruction, and both warp IDs. Cross-checking against `racecheck` on physical B200/B300 caught and fixed an 8-warp `STSM.16` false positive, preserved in [blackwell-8w-racecheck.json](receipts/blackwell-8w-racecheck.json).

## 3. Timing fidelity: grounded in silicon micro-probes

Every timing constant in TSim's NVIDIA model is tracked by provenance: **directly measured via isolated single-variable silicon probes**, **fixed by the ISA/hardware specification**, or **inferred from multi-factor residuals** (explicitly flagged in our [calibration ledger](METHODOLOGY.md#3-calibration-provenance) until replaced by an isolated probe). We never fit per-kernel multipliers.

The 357-probe campaign isolates individual microarchitectural behaviors across H200, B200, and B300—including per-warp barrier fan-out (`+2c/warp`), `128 KiB` L1.5 instruction-cache persistence under data-only cold-L2 flushes, single-SM L2 streaming bandwidth, and CTA admission/completion scaling from 1 to 3,584 CTAs.

Because timing comes from hardware physics rather than per-kernel curve fitting, ranking accuracy carries over to kernels the model was never calibrated on:

![Held-out FlashAttention generalization on physical H100](plots/attention-holdout-parity.png)

On the 12 held-out partial-tail H100 Triton FlashAttention variants, TSim achieves **`Spearman ρ = 1.0`** (`0/66` inversions) and **100% top-1 and top-3 recall**, with **`2.99%` MAE** across the 11 normal configs (`6.29%` including the single outlier).

**Root cause of the `-42.6%` outlier (`w1-m64-n64-s3-d128`):** The single off-diagonal point (`35.5 µs` physical median vs. `20.4 µs` predicted) is not a compute or spill-latency miss—it is a **cold-L1.5 ICache eviction cascade** from interleaving 24 cubins in the benchmark harness. Heavy 255-register spilling bloated that 1-warp binary's `.text` section to **`103.2 KiB`** (3×–10× larger than the other 23 configs at `8–36 KiB`). Whenever `≥42 KiB` of other kernels ran in between (`93–97%` of interleaved trials), H100's `128 KiB` 4-way L1.5 ICache thrashed into cold HBM3 instruction fetches (`+14 µs` with no other warps to hide latency). On **back-to-back physical H100 launches** in the exact same trace (`dist = 1`, warm L1.5, still cold 80 MiB L2, same `2.3 KB/thread` spills), physical H100 ran in **`21.5–21.9 µs` vs. TSim's `20.4 µs` (`-5%` to `-7%`)**. Even under interleaved eviction, its ranking stays exact (`ρ = 1.0`).

## 4. Multi-DSL breadth and CPU speed

![Multi-DSL execution coverage](plots/corpus-dsl-coverage.png)

Across a 3,263-kernel open-source GPU kernel corpus, 1,057 standalone kernels compiled for `sm_90a`/`sm_100a` (1,994 kernel×arch runs), and **964** simulated cleanly on at least one architecture across **8 DSLs**: Triton, CUDA C++, TileLang, CuTe C++, CuTe Python, Mojo, SASS, and ThunderKittens. The remaining 2,206 corpus entries were non-standalone device helpers, multi-GPU collectives, non-NVIDIA targets, or non-compiling snippets. Full per-DSL counts live in [cpu-throughput-and-corpus.json](receipts/cpu-throughput-and-corpus.json).

## 5. Known simulator boundaries (from the same corpus audit)

Every gap below **fails closed** with a diagnostic error rather than returning fabricated timings or silent miscompilations:

| Boundary | Affected corpus runs | Behavior |
| :--- | ---: | :--- |
| Blackwell `tcgen05` `UTCHMMA` select niche descriptor/lane-mask variants | 183 historical corpus Triton kernels on `sm_100a` (**174/183 pass on `sm_90a`**); standard `FP16`/`FP8`/`NVFP4` `.1CTA`/`.2CTA` TMA `tcgen05` GEMMs are calibrated and verified ([Study 03](../03-blackwell-4096-and-harbor/WRITEUP.md)) | Refuses cleanly with `tcgen05 shape, types, descriptor or lane mask not modelled` |
| `BPT.TRAP` user trap reporting | 12 runs / 11 kernels | Fails closed as unsupported control instruction |
| Missing niche SASS encodings (`F2FP.BF16.F32.PACK_AB.RS`, multi-bit `DEPBAR {5..0}`, `HGMMA.64x8x16.F16`) | 5 runs / 4 kernels | Refuses with exact SASS instruction text |
| `__assertfail` constant-bank & `<128 B` by-value struct pointer relocations | 6 runs / 3 kernels | Refused at decode or bind time |
| Multi-GPU / NVSHMEM collectives | 119 kernels | Out of scope (single-GPU simulator) |
| Cold-ICache → HBM3 fetches under interleaved multi-kernel eviction | Oversized `>100 KiB` `.text` 1-warp binaries | Models warm-L1.5 / cold-L2 execution; cold-ICache HBM path not yet modeled |

## Reproduce

See [README.md](README.md) for offline, live CPU, and Modal GPU verification commands, and [METHODOLOGY.md](METHODOLOGY.md) for full protocols.
