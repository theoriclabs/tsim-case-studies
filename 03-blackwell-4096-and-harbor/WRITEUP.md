# Study 03: Production-Scale 4096³ Blackwell B200 Calibration & CPU Harbor Grading

**Core question:** *Does TSim hold up on millisecond-scale (`1–11 ms`) production `4096³` Blackwell (`tcgen05`, TMA, `.2CTA` clusters) GEMM kernels across `FP16`, `FP8`, and `NVFP4`, and how do you wire it as a zero-GPU (`gpus = 0`) Harbor RL grader?*

---

## 1. Headline Results (39 Physical NVIDIA B200 `4096³` Kernels)

Every kernel below executes a full `4096 × 4096 × 4096` dense matrix multiply (`68.72B` MACs / `137.44B` FLOPs) on physical NVIDIA B200 SXM (`sm_100a`, 148 SMs, 126.5 MiB L2, `1965 MHz` SM clock, `3996 MHz` HBM3e, CUDA 13.0, `n = 31` timed repeats per kernel/regime, numerically verified on every start) vs. TSim on CPU with **0 fitted parameters** (pure Tier-1 hardware-probed microarchitectural rules):

| Precision | Cohort (`4096³` B200) | Physical B200 Range | TSim MAE (Warm / Evicted) | Kendall $\tau_b$ (Warm / Evicted) | Top-1 Regret |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`FP16` (Full-grid exact)** | `tc-32-2-4-async` (`1.35 s` CPU) | `3.15 / 3.16 ms` | **`-8.23%` / `-8.42%`** (`2.89 ms`) | — | — |
| **`FP16` (All 14)** | `device` + `TMA` + `grouped-v23` | `0.44 – 6.05 ms` | **`11.08%` / `11.49%`** | **`0.934` / `0.934`** (`88/90`) | **`0.0%`** |
| **`FP8` (All 14)** | `device` + `TMA` + `grouped-v23` | `0.24 – 3.02 ms` | **`11.50%` / `12.24%`** | **`0.824` / `0.868`** (`83–84/90`) | **`0.0%`** |
| **`NVFP4` (All 11)** | `device` + `TMA` + `grouped-v23` | `0.16 – 11.44 ms` | **`9.11%` / `10.42%`** | **`0.954` / `0.927`** (`53/54`) | **`0.0%`** |

On the base 5-kernel `device` menu (`mma-*` + `tc-32-2-4-async`), mean absolute error drops even lower: **`7.37% / 7.44%` (FP16)**, **`5.45% / 5.76%` (FP8)**, and **`6.74% / 4.90%` (NVFP4)**. Across all three precisions and both cache regimes, TSim selects the exact fastest physical kernel with **`0.0%` top-1 regret** (`tma-2cta-n128-g4-s4-sw8` for FP16/FP8, `tma-1cta-n128-g4-s3-sw8` for NVFP4).

![4096³ NVIDIA B200 parity across FP16, FP8, and NVFP4](plots/b200_4096_parity.svg)

---

## 2. Physics First: Closing the Pre-Calibration `4096³` Gap (0 Fitted Parameters)

Before isolating Blackwell's `tcgen05` + TMA + L2 steady-state limits on silicon, TSim's uncalibrated Blackwell profile underpredicted `4096³` dense GEMMs by `-44%` to `-78%` and mis-ordered warp-count schedules (`τ_b = 0.224` on FP16, `0.105` on FP8).

Rather than fitting regression weights to GEMM timings, we ran isolated single-variable hardware probes on physical B200 silicon and promoted six physical mechanisms (`fittedParameters = 0`):

1. **`tcgen05` SM residency:** `maxCtasPerSm = 1` for TMEM-allocated `tcgen05` kernels.
2. **Aggregate L2 sector service rate:** `21.25 TB/s` finite partition calendar (`126.5 MiB` L2).
3. **TMA issue pacing:** 1 contiguous `dim0` span per cycle (`dim0Spans` issue throttling).
4. **L1 MSHR tag occupancy:** Non-local secondary hits charge L1 tag lookup cycles.
5. **`tcgen05` pipeline & async proxy latency:** `432 / 384`-cycle `tcgen05` MMA pipeline + `rdBar` + `43`-cycle `FENCE.VIEW.ASYNC.S`.
6. **Blackwell `cp.async` LSU/bank pacing:** Shared-memory bank-conflict and LSU dispatch throttling.

![Pre-calibration vs calibrated MAE and Kendall tau-b on 4096^3 B200 GEMMs](plots/b200_4096_before_after.svg)

The frozen pre-calibration ledger is archived verbatim alongside the calibrated ledger in [`receipts/b200-4096-pre-calibration-residuals.json`](receipts/b200-4096-pre-calibration-residuals.json) and [`receipts/b200-4096-calibrated-residuals.json`](receipts/b200-4096-calibrated-residuals.json).

---

## 3. Complete Per-Kernel Table (Evicted L2 Regime, Physical B200 vs. TSim CPU)

### FP16 (`4096³`, 14 kernels · MAE `11.49%` · $\tau_b = 0.9341$)

| Schedule | Physical B200 (`µs`) | TSim CPU (`µs`) | Signed Error |
| :--- | ---: | ---: | ---: |
| `tma-2cta-n128-g4-s4-sw8` *(fastest — ranked #1)* | `441.38` | `367.67` | `-16.70%` |
| `tma-2cta-n128-s6` | `456.74` | `388.46` | `-14.95%` |
| `tma-1cta-n128-g4-s3-sw8` | `543.71` | `482.89` | `-11.19%` |
| `tma-1cta-n128-s4` | `557.06` | `508.93` | `-8.64%` |
| `tma-2cta-n64-s6` | `762.85` | `630.73` | `-17.32%` |
| `tma-1cta-n64-g4-s4-sw8` | `805.73` | `727.12` | `-9.76%` |
| `tma-1cta-n64-s6` | `819.20` | `755.45` | `-7.78%` |
| `bulk-128-g4` | `931.84` | `801.37` | `-14.00%` |
| `bulk-128-g1` | `1,421.28` | `1,752.61` | `+23.31%` |
| `tc-32-2-4-async` *(full-grid `1.35 s` CPU)* | `3,160.16` | `2,894.23` | `-8.42%` |
| `mma-1-1-2` | `5,991.39` | `5,587.21` | `-6.75%` |
| `col-mma-1-2-1` | `5,996.54` | `5,563.25` | `-7.23%` |
| `col-mma-1-1-2` | `6,000.58` | `5,593.41` | `-6.79%` |
| `mma-1-2-1` | `6,052.86` | `5,567.05` | `-8.03%` |

### FP8 (`4096³`, 14 kernels · MAE `12.24%` · $\tau_b = 0.8681$)

| Schedule | Physical B200 (`µs`) | TSim CPU (`µs`) | Signed Error |
| :--- | ---: | ---: | ---: |
| `tma-2cta-n128-g4-s4-sw8` *(fastest — ranked #1)* | `242.66` | `193.95` | `-20.07%` |
| `tma-2cta-n128-s6` | `266.24` | `214.61` | `-19.39%` |
| `tma-1cta-n128-g4-s3-sw8` | `283.84` | `251.04` | `-11.55%` |
| `tma-1cta-n128-s4` | `309.25` | `275.24` | `-11.00%` |
| `tma-1cta-n64-g4-s4-sw8` | `424.93` | `379.81` | `-10.62%` |
| `tma-2cta-n64-s6` | `434.18` | `341.08` | `-21.44%` |
| `tma-1cta-n64-s6` | `447.52` | `404.57` | `-9.60%` |
| `bulk-128-g4` | `485.44` | `412.67` | `-14.99%` |
| `bulk-128-g1` | `716.80` | `888.22` | `+23.91%` |
| `tc-32-2-4-async` | `1,615.84` | `1,481.66` | `-8.30%` |
| `mma-1-1-2` | `3,000.32` | `2,976.41` | `-0.80%` |
| `col-mma-1-2-1` | `3,007.39` | `2,806.37` | `-6.68%` |
| `col-mma-1-1-2` | `3,010.53` | `2,835.20` | `-5.82%` |
| `mma-1-2-1` | `3,022.85` | `2,805.59` | `-7.19%` |

### NVFP4 (`4096³`, 11 kernels · MAE `10.42%` · $\tau_b = 0.9273$)

| Schedule | Physical B200 (`µs`) | TSim CPU (`µs`) | Signed Error |
| :--- | ---: | ---: | ---: |
| `tma-1cta-n128-g4-s3-sw8` *(fastest — ranked #1)* | `162.82` | `138.06` | `-15.21%` |
| `tma-1cta-n128-s4` | `188.38` | `160.96` | `-14.56%` |
| `tma-1cta-n64-g4-s4-sw8` | `244.74` | `210.26` | `-14.09%` |
| `tma-1cta-n64-s6` | `278.50` | `234.34` | `-15.85%` |
| `bulk-128-g4` | `281.47` | `218.16` | `-22.49%` |
| `bulk-128-g1` | `407.55` | `375.32` | `-7.91%` |
| `tc-32-2-4-async` | `992.22` | `1,015.95` | `+2.39%` |
| `col-mma-1-2-1` | `10,746.85` | `9,679.17` | `-9.93%` |
| `mma-1-2-1` | `10,963.97` | `10,094.36` | `-7.93%` |
| `col-mma-1-1-2` | `11,381.92` | `11,527.07` | `+1.28%` |
| `mma-1-1-2` | `11,442.18` | `11,101.43` | `-2.98%` |

---

## 4. Drop-In CPU Harbor Grading Pattern (`harbor-tsim-template`)

How do you grade production-scale Blackwell/Hopper RL tasks on CPU (`gpus = 0`) without waiting minutes for full-grid concrete execution? See the complete MIT-licensed **4-task starter suite** in **[`../harbor-tsim-template/`](../harbor-tsim-template/README.md)** (covering CUDA C++ residual RMSNorm, vectorized SwiGLU, shared-memory tiled GEMM, and CPU AOT-compiled Triton 3.x row softmax), which implements the 2-stage + symbolic pattern via `tsim-client`:

1. **Stage 1 — Concrete `verify_and_time` on small + odd/non-power-of-2 tail shapes (`< 1 s`):**
   - Verifies exact numerical outputs (`allclose` / `nrmse`) on randomized inputs and misaligned boundary widths (`D = 77`, `D = 257`, multi-row). Catches wrong formulas, NaNs, tail-predication bugs, unwritten outputs, and shared-memory races.
2. **Stage 2 — Full-scale `timing_only` + `symbolic_verification` (`sampled_cta` / `safety_only`):**
   - Executes production shapes (`4096 × 4096`, multi-megabyte buffers) with zero materialized output bytes — unlocking loop folding and spatial quotient acceleration for `0.000%` CV timing while still proving full-grid memory bounds, index-overflow freedom, race/barrier safety, and sampled-CTA numerical equivalence against the reference cubin.
3. **Clean deployment switch:**
   - **Task authoring & evaluation:** `network_mode = "allowlist"` talking to `https://api.sim.theoric.com` with `tsim-client` (zero GPU required).
   - **Air-gapped RL rollout clusters:** `network_mode = "no-network"` with a local `tsim-cli` binary (`TSIM_TRANSPORT=cli`) — zero changes to the Harbor grader script.
