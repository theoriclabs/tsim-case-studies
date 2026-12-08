# Study 00: Correctness, Safety & Timing Fidelity

Before you trust a simulator to guide optimization (Study 01) or score RL rollouts (Study 02), you should check four things. Does it compute the right answer? Does it catch the bugs that crash or silently corrupt real GPUs? Does it refuse when it can't answer? Does its timing follow the hardware? This study gives each claim a runnable check, an archived physical receipt, or both. It also lists where TSim currently falls short.

| Claim | How it's verified | Result |
| :--- | :--- | :--- |
| **Bit-exact functional semantics** | Physical Modal B200 & B300 captures of 256-bit loads, BF16/FP16 `tcgen05` dots, rowmax, and FlashAttention fwd/bwd ([receipt](receipts/blackwell-256bit-tmem-silicon.json)) | **32 / 32** `exact_bytes` matches (NRMSE `0.0`) |
| **Hardware sanitizer parity for races** | NVIDIA `compute-sanitizer --tool racecheck` on 19 physical H100 launches vs. 21 TSim replays ([receipt](receipts/h100-racecheck-parity.json)), plus 4-warp/8-warp fused BF16 on B200/B300 ([receipt](receipts/blackwell-8w-racecheck.json)) | Fault locations and verdicts **agree**, including the value-aware "identical-bytes WAW is not a hazard" rule |
| **Fail-closed safety** | Live checks in [`validate_tsim_claims.py`](validate_tsim_claims.py) | Conflicting WAW → located `race_fault`; equal-value WAW → `ok`; OOB write → located `memory_fault`; bit-identical `NaN` output → **rejected**; missing data-dependent input → `CONCRETE_INPUTS_REQUIRED` with **no fabricated timing** |
| **Deterministic timing** | Repeat evaluations in `validate_tsim_claims.py` and 32-round CPU soak ([receipt](receipts/cpu-throughput-and-corpus.json)) | **0.000%** cycle variance; identical `30,981` cycles across every concurrent response |
| **Microarchitecture grounded in silicon** | 357 Modal CUPTI probes on H200, B200, B300: barrier fan-out, 2–128 KiB ICache, L2/HBM streams, 1–3,584 CTA dispatch ([receipt](receipts/microarch-probes-357.json), `$0.117` total GPU) | Each timing parameter is traced to a probe. See the [calibration ledger](METHODOLOGY.md#3-calibration-provenance) |
| **Generalizes to held-out kernels** | 24 Triton causal FlashAttention variants on physical H100. The partial-tail shape was fixed before capture and excluded from calibration ([receipt](receipts/h100-attention-holdout.json)) | Held-out **ρ = 1.0**, top-1 and top-3 recall **100%**, **6.29%** mean abs. error |
| **Timing accuracy on locked kernels** | 57 preregistered CUBINs across H200/B200/B300 (Study 01 [calibrated replay](../01-inference-optimization/receipts/calibrated-replay.json)) | MAE **4.01% / 2.57% / 2.30%**, **0 / 133** >10% inversions |
| **Breadth & CPU speed** | 3,263-kernel TheoricKB audit plus an 89-kernel curated multi-DSL suite ([receipt](receipts/cpu-throughput-and-corpus.json)) | **964** real-world kernels across 8 DSLs simulated; **89/89** curated kernels pass in **2.09 s** on an 8-core laptop CPU; **7.32×** scaling across 8 cores |

![Microarchitectural silicon probes and CPU scaling](plots/microarch-physics.png)

## 1. Correctness: bit-exact against silicon

TSim executes each SASS instruction from pure-data rows in an ISA table, rather than mapping it to an approximate cost model. Its outputs can therefore be compared byte for byte against real hardware.

- **Blackwell 256-bit memory and tensor-core paths (THE-358).** Sixteen kernels per SKU ran on physical Modal B200 and B300: `LDG/STG.E.ENL2.256` register ordering, twelve BF16/FP16 `tcgen05` dot variants at 4 and 8 warps, a rowmax store, and Triton FlashAttention forward and backward. TSim replayed each CUBIN and matched the silicon output **exactly in 32 of 32 cases**, for `$0.0012` of GPU time.
- **Release qualification suite (in the TSim repo).** 39/39 H200 and 56/56 B200/B300 physical-cubin conformance fixtures, 81/81 Qwen3.5 PTX kernels checked word for word against an independent reference, 542 frozen silicon `.tprobe` instruction captures (48,288 vectors), and **10,597 / 10,597** ISA rows agree across six independent interpreters. A **30 / 30** red-team mutant suite injects soundness bugs (for example, "accept bit-identical NaN as a pass" or "ignore the old value in an atomic") and confirms the tests catch each one.

## 2. Safety: catching what real GPUs hide

On real hardware, a race or out-of-bounds write often goes unnoticed. The kernel returns a plausible number, or the context hangs with `cudaErrorIllegalAddress`. For an RL reward or an optimization loop, both are worse than a clean failure. TSim fails closed and reports where the fault happened:

```text
$ python 00-correctness-and-timing-fidelity/validate_tsim_claims.py --target nvidia/h200_sxm
6. Value-aware WAW race vs. equal-value WAW    PASS   Conflicting WAW faulted (pc=144 warps=0↔1) · equal-value WAW passed
7. Out-of-bounds global write memory_fault     PASS   OOB write caught deterministically (pc=64) · no context hang
4. Anti-reward-hacking NaN output rejection    PASS   Bit-identical quiet-NaN output rejected (passed=False)
5. Law 5 taint refusal (omitted index buffer)  PASS   CONCRETE_INPUTS_REQUIRED · zero fabricated timing
```

The race detector checks values. Two warps that write the **same bytes** to the same address without ordering do not trigger a fault, matching `compute-sanitizer racecheck`. Differing bytes, or a read that is unordered relative to any earlier writer, fault with the cycle, address, PC, SASS instruction, and both warp IDs. The detector was itself checked against hardware. A B200/B300 8-warp false positive (`STSM.16` treated as a 2-byte store) was found by comparing against `racecheck`, then fixed. That diagnosis is preserved in [blackwell-8w-racecheck.json](receipts/blackwell-8w-racecheck.json).

## 3. Timing fidelity: physics first, then fit

Each timing constant in TSim's NVIDIA model has a provenance tier: **directly probed on silicon**, **fixed by the ISA or architecture**, or **residual-fit**. The 357-probe suite above isolates one variable per probe. Examples include the barrier cost per warp, ICache persistence in the 128 KiB L1.5 under a data-only cold-L2 flush, the effective single-SM L2 bandwidth, and CTA dispatch and completion across 1–3,584 CTAs. See [METHODOLOGY.md](METHODOLOGY.md#3-calibration-provenance) for the parameter-by-parameter ledger.

That grounding is what lets accuracy carry over to kernels the model was never fit on:

![Held-out FlashAttention generalization on physical H100](plots/attention-holdout-parity.png)

The held-out partial-tail FlashAttention shapes rank perfectly (ρ = 1.0) and pick the right top-3 candidates on physical H100. The largest residual is shown, not hidden. The D=128, 1-warp, 64×64-tile, 3-stage variant runs at 35.5 µs on silicon and is predicted at 20.4 µs, a 43% underestimate (its aligned twin shows the same 40% gap). Its ranking is still correct.

## 4. Breadth and speed

![Multi-DSL execution coverage](plots/corpus-dsl-coverage.png)

The 3,263-kernel TheoricKB audit took every kernel that could be compiled for `sm_90a`/`sm_100a` (1,057 kernels, 1,994 kernel×arch runs). **964** of them simulated cleanly on at least one architecture: Triton, CUDA, TileLang, CuTe C++, CuTe Python, Mojo, SASS, and ThunderKittens. The remaining 2,206 kernels never reached the simulator. They were device helpers, multi-GPU collectives, non-NVIDIA targets, or crawled snippets that do not compile. The full outcome rollup and per-DSL breakdown are in the `theorickb_3263_timing_audit` section of [cpu-throughput-and-corpus.json](receipts/cpu-throughput-and-corpus.json).

## 5. Known limitations (from the same audit)

These are the open simulator gaps that turned up on real-world kernels. We include them so you can judge the claims above against their limits.

| Gap | Affected runs | Status |
| :--- | ---: | :--- |
| Blackwell `tcgen05` `UTCHMMA` descriptor variants (TF32/FP8 and some tile/lane masks) | 183 Triton kernels on `sm_100a`. **174 of them pass on `sm_90a`** | Traps cleanly with `tcgen05 shape, types, descriptor or lane mask not modelled`. No wrong answers are produced |
| `BPT.TRAP` reported as an unsupported control instruction instead of a user trap | 12 runs / 11 kernels | Bridge fix identified |
| Missing ISA rows: `F2FP.BF16.F32.PACK_AB.RS`, multi-bit `DEPBAR {5..0}`, `HGMMA.64x8x16.F16` | 5 runs / 4 kernels | Refuses with the exact instruction text |
| `__assertfail` constant-bank relocation; `<128 B` by-value struct pointer relocs | 6 runs / 3 kernels | Refused at decode or bind time |
| Multi-GPU / NVSHMEM collectives | 119 kernels | Not yet modeled (single-GPU simulator) |

Every gap above fails closed with a specific message. None of them returns a fabricated timing or output.

## Reproduce

See [README.md](README.md) for commands and [METHODOLOGY.md](METHODOLOGY.md) for protocols.
