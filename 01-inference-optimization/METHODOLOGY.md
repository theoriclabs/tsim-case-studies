# Methodology: Zero-GPU Simulation & Modal Silicon Verification

This document specifies the complete experimental, measurement, calibration, and auditing methodology for the 3-chip (`H200`, `B200`, `B300`) inference optimization study so that any third party can independently reproduce every number on Modal GPUs or evaluate their own CUDA kernels.

---

## 1. Study Design & Pre-Registration Invariant

The core question is whether a deterministic CPU GPU simulator (**TSim**) can:
1. Rank competing CUDA kernel implementations accurately enough to guide optimization without touching physical GPUs during search; and
2. Predict cold-L2 physical kernel execution time across NVIDIA Hopper (`sm_90a`, **H200**) and Blackwell (`sm_100a` **B200**, `sm_103a` **B300**) with low absolute error and zero material ranking inversions.

To eliminate post-hoc cherry-picking, every physical measurement follows a strict **preregister-then-measure** protocol:
1. All 40 candidate CUDA kernels per chip (`120` total across H200, B200, B300) are compiled and evaluated **entirely on CPU** (`CUDA_VISIBLE_DEVICES=""`).
2. Before any GPU container is provisioned, the campaign selects a locked verification subset per operator: the naive baseline (`r00`), the simulator-selected winner, and evenly spaced intermediate candidates across the predicted latency range (`20` H200, `19` B200, `18` B300 = **`57` locked candidates**).
3. The exact compiled `.cubin` bytes, launch geometry (`grid`, `block`, `shared_mem_bytes`), source code, and predicted latencies/cycles are serialized into `receipts/<chip>-preregistered.json` and locked with a SHA-256 digest (`preregistered_sha256`).
4. Physical verification scripts (`modal_verify.py`, `verify_silicon.py`) assert the SHA-256 digest of both the bundle and every individual `.cubin` before launching a single GPU kernel.

---

## 2. Two-Stage CPU Evaluation Protocol (`run_study.py`)

Each candidate CUDA C++ kernel passes through three deterministic CPU stages via the TSim v2 HTTP API (`https://api.sim.theoric.com`):

1. **Offline CPU Compilation (`POST /v2/compile`):** Compiles CUDA C++ source with `nvcc 12.9` (`-O3`) targeting `nvidia/h200_sxm` (`sm_90a`), `nvidia/b200_sxm` (`sm_100a`), or `nvidia/b300_sxm` (`sm_103a`) and stores the resulting `.cubin` by content SHA-256.
2. **Numerical Correctness Gate (`protocol.mode = "verify_and_time"`):** Executes the compiled `.cubin` functionally in TSim on concrete deterministic FP32 tensors (smaller verification shapes: `4×256` RMSNorm, `1,024`-element SwiGLU, `16×64×64` projection) and verifies `allclose(rtol=1e-2, atol=1e-2)` against an independent Python standard-library FP32 reference (`ref_fused_res_rmsnorm`, `ref_swiglu`, `ref_gemm_nt`). Any candidate failing correctness is rejected immediately.
3. **Full-Shape Timing & Stall Profiling (`protocol.mode = "timing_only"`):** Evaluates the passing `.cubin` at full study shapes under `cache_state = "cold_l2"`, `replay_count = 1`, and `diagnostics = {"level": "instruction_hotspots", "top_k": 3}`:
   - **Fused Residual Add + RMSNorm:** `32 × 4,096` FP32 (`16` rounds)
   - **Fused SwiGLU Activation:** `16 × 14,336` FP32 (`12` rounds)
   - **Decode Linear Projection:** `M=16, N=256, K=512` FP32 (`12` rounds)
   - **3-Launch Forward Layer Chain:** Serial launch sequence (`RMSNorm → SwiGLU → Decode Projection`) comparing the baseline trio against the simulator-selected winning trio.

---

## 3. Physical Silicon Verification Protocol on Modal (`32 ns` CUPTI)

Physical measurements live in `lib/cuda_harness.py` and are executed on demand on Modal GPUs via [`modal_verify.py`](modal_verify.py) (or on any local Linux CUDA host via [`verify_silicon.py`](verify_silicon.py)).

### 3.1 Why `32 ns` CUPTI Activity Spans Instead of `cuEventElapsedTime`
Standard CUDA event timers (`cuEventElapsedTime`) exhibit **`2.048 µs` host-event quantization** on modern NVIDIA GPUs, which introduces artificial step artifacts on short (`1.5–15 µs`) inference kernels. Earlier historical captures (`receipts/historical-events/`) used CUDA events; all primary receipts in this study use **`CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL`** (`CUpti_ActivityKernel10`, `32 ns` hardware device timestamps) exclusively, with zero `cuEventElapsedTime` calls.

Every physical receipt includes an automated **`quantization_audit`** (`detect_quantization_artifacts()`) checking whether measured medians cluster on `2.048 µs` multiples. All three published Modal receipts (`h200-cupti.json`, `b200-cupti.json`, `b300-cupti.json`) record `quantized_detected: false`.

### 3.2 Cold-L2 Cache Flushing
To match TSim's `cache_state = "cold_l2"` contract and eliminate warm-cache inflation between repeated launches, every timed launch is preceded on the default stream by an asynchronous `cuMemsetD32Async` flush buffer sized strictly **`>= 1.25×` physical L2 capacity**:

| GPU SKU | Arch | Physical L2 | Cold-L2 Flush Buffer | SMs | Active Clock (`nvidia-smi`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **NVIDIA H200 SXM** | `sm_90a` | `60 MiB` | **`96 MiB`** (`1.60×`) | `132` | `1,980 MHz` |
| **NVIDIA B200 SXM** | `sm_100a` | `126.5 MiB` | **`160 MiB`** (`1.26×`) | `148` | `1,965 MHz` |
| **NVIDIA B300 SXM** | `sm_103a` | `126.5 MiB` | **`160 MiB`** (`1.26×`) | `148` | `2,032 MHz` |

The CUPTI kernel callback filters out `MEMSET` records so only the target kernel's device start/end timestamps are collected.

### 3.3 Randomized Interleaved Trials & On-Device Verification
1. **On-device correctness:** Before timing, each loaded `.cubin` executes once on freshly zeroed output buffers and is checked `allclose` against `r00` on the physical GPU (`57/57` passed across H200, B200, B300).
2. **Warmup:** `20` unmeasured warmup iterations across all loaded candidates stabilize GPU P-state (`P0`) and active clocks.
3. **Interleaved measurement:** `200` measurement rounds execute candidates in a **deterministic randomized interleaved schedule** (`seed = 20261127`) so clock drift, power throttling, or thermal ramps cannot systematically favor early vs. late candidates. Reported kernel durations are medians (`p10` and `p90` are also stored in every receipt).
4. **Telemetry:** `nvidia-smi` records SM clock, temperature, and power before, during warmup, and after each sweep.

### 3.4 Three-Launch Chain Metrics (Span vs. Kernel Sum)
For the 3-operator serial launch chain, the harness queues the cold-L2 flush followed by all 3 kernels back-to-back and reports two distinct quantities from the 3 CUPTI kernel records:
- **CUPTI Span (`last_end - first_start`):** Includes inter-launch host/stream gaps between consecutive launches (`378.970 → 96.303 µs` H200, `289.053 → 33.808 µs` B200, `284.097 → 97.665 µs` B300).
- **Kernel Sum (`sum(end_i - start_i)`):** Pure device execution time excluding inter-launch gaps (`376.778 → 15.296 µs` H200 [`24.63×`], `288.510 → 18.720 µs` B200 [`15.41×`], `283.569 → 17.600 µs` B300 [`16.11×`]).

Reporting both makes the effect of inter-launch overhead on very fast (`~2–12 µs`) kernels explicit.

---

## 4. Historical Selection vs. Calibrated Replay Transparency

This repository preserves **both** simulator states with cryptographic provenance:

1. **Historical Campaign Selection (`8aad534`):** The simulator revision that originally searched the 40 candidates per chip and locked `receipts/<chip>-preregistered.json`. Those original predictions remain unmodified inside `traces/<chip>-campaign.json` and `receipts/<chip>-preregistered.json`.
2. **Calibrated Simulator Replay (`93320f7`, `receipts/calibrated-replay.json`):** Replays the **exact same 57 immutable preregistered `.cubin` digests** after single-variable silicon calibration probes (`THE-270..273`, `$0.135` total Modal probe compute):
   - **Predicated-off issue handling (`guardPassMask == 0`):** Avoids arming phantom scoreboards or execution pipes on predicated-off instructions.
   - **Warm `128 KiB` L1.5 ICache persistence:** Silicon probes proved all three chips retain instruction cache lines in L1.5 across data-only `160 MiB` cold-L2 flushes (`fill = 64c`, `lineCycles = 8c`), paired with exact startup floor re-anchoring (`546 ns` H200, `1,480 ns` B200, `1,356 ns` B300).
   - **Fair-share HBM queueing (`HbmQueue`):** Virtual-time fluid processor sharing with causal deadlines eliminates FIFO stagger bias on full-chip bursts (reducing B200/B300 SwiGLU MAE from `4.27% / 2.98%` down to `2.23% / 1.31%`).

| Target | Candidates | Overall MAE | RMSNorm MAE (`ρ`) | SwiGLU MAE (`ρ`) | Decode Proj MAE (`ρ`) | `>10%` Inversions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **H200 (`sm_90a`)** | 20 | **4.01%** | `3.05%` (`1.000`) | `5.65%` (`0.955`) | `3.19%` (`1.000`) | **`0 / 50`** |
| **B200 (`sm_100a`)** | 19 | **2.57%** | `2.52%` (`1.000`) | `2.23%` (`0.943`) | `2.90%` (`1.000`) | **`0 / 44`** |
| **B300 (`sm_103a`)** | 18 | **2.30%** | `2.64%` (`1.000`) | `1.31%` (`0.986`) | `2.96%` (`1.000`) | **`0 / 39`** |
| **All 3 Chips** | **57** | **2.99%** | — | — | — | **`0 / 133`** |

---

## 5. Statistical Metrics & Anti-Cherry-Picking Rules

We never evaluate ranking quality solely by pooling heterogeneous operators whose latencies span two orders of magnitude (`2 µs` SwiGLU vs `325 µs` naive RMSNorm), because pooling artificially inflates correlation. Every operator is scored **within-task** using:
- **Spearman rank correlation (`ρ`)** and **Kendall rank correlation (`τ_b`)** with average-rank tie handling;
- **`>10%` pairwise inversions:** Pairs `(i, j)` where the slower physical kernel is more than `10%` slower than the faster physical kernel (`(hi - lo) / lo > 0.10`), yet the simulator reverses their order. Sub-`10%` near-ties (e.g., `2.464 µs` vs `2.496 µs` on B200 SwiGLU — a single `32 ns` clock tick apart) are reported transparently alongside exact physical medians;
- **Full Mean Absolute Percentage Error (MAE):** `mean(|sim_us - physical_us| / physical_us × 100%)` over all preregistered candidates with zero outlier trimming.

---

## 6. Cost Accounting & Explicit Scope Boundaries

- **Modal Verification Cost:** Measured directly from GPU container wall time multiplied by Modal's rate card (`$4.54/hr` H200, `$6.25/hr` B200/B300):
  - **H200:** `3.08 s` GPU wall (`$0.0039`)
  - **B200:** `1.57 s` GPU wall (`$0.0027`)
  - **B300:** `3.05 s` GPU wall (`$0.0053`)
  - **Total for all 57 kernels across all 3 GPUs:** `7.70 s` GPU wall (**`$0.0119`**). Container cold-start overhead on Modal adds a few seconds of wall time depending on image cache state.
- **Scope & Limitations:**
  - The 3-operator campaign uses model-shaped synthetic FP32 tensors (`D=4096`, `D_ff=14336`, `M16×N256×K512`). The decode projection uses scalar FP32 FMA rather than Tensor Core BF16/FP8 `WGMMA`/`tcgen05` (which are covered separately in the Nsight calibration suite and production Qwen3.5 capture).
  - The 3-launch chain measures three serial launches with independent tensors rather than a full end-to-end transformer forward pass with KV-cache attention.
  - Running `modal_compare.py` or `run_study.py` against live `https://api.sim.theoric.com` uses the currently deployed simulator and compiler; always compare `.cubin` SHA-256 digests and simulator versions when diffing against archived receipts.
