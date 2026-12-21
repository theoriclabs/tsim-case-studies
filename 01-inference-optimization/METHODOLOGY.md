# Methodology: Zero-GPU Simulation & Modal Silicon Verification

This document specifies the experimental, measurement, calibration, and auditing protocol for the 3-chip (`H200`, `B200`, `B300`) inference optimization study so any third party can independently reproduce every number on Modal GPUs or evaluate their own CUDA kernels.

---

## 1. Study Design & Pre-Registration Invariant

The study tests whether a deterministic CPU GPU simulator (**TSim**) can:
1. Rank competing CUDA kernel implementations accurately enough to guide optimization without touching physical GPUs during search; and
2. Predict cold-L2 physical kernel execution time across NVIDIA Hopper (`sm_90a`, **H200**) and Blackwell (`sm_100a` **B200**, `sm_103a` **B300**) with low absolute error and zero material ranking inversions.

To prevent post-hoc cherry-picking, every physical measurement follows a **preregister-then-measure** protocol:
1. All 40 candidate CUDA kernels per chip (`120` total across H200, B200, B300) are compiled and evaluated **entirely on CPU** (`CUDA_VISIBLE_DEVICES=""`).
2. Before any GPU container is provisioned, the campaign locks a verification subset per operator: the naive baseline (`r00`), the simulator-selected winner, and evenly spaced intermediate candidates across the predicted latency range (`20` H200, `19` B200, `18` B300 = **`57` locked candidates**).
3. Compiled `.cubin` bytes, launch geometry (`grid`, `block`, `shared_mem_bytes`), CUDA source, and predicted latencies/cycles are serialized into `receipts/<chip>-preregistered.json` and locked with a SHA-256 digest (`preregistered_sha256`).
4. Physical verification scripts (`modal_verify.py`, `verify_silicon.py`) assert the SHA-256 digest of both the bundle and every individual `.cubin` before launching a single GPU kernel.

---

## 2. Two-Stage CPU Evaluation Protocol (`run_study.py`)

Each candidate CUDA C++ kernel runs through three deterministic CPU stages via the TSim v2 HTTP API (`https://api.sim.theoric.com`):

1. **Offline CPU Compilation (`POST /v2/compile`):** Compiles CUDA C++ source with `nvcc 12.9` (`-O3`) targeting `nvidia/h200_sxm` (`sm_90a`), `nvidia/b200_sxm` (`sm_100a`), or `nvidia/b300_sxm` (`sm_103a`) and stores the resulting `.cubin` by content SHA-256.
2. **Numerical Correctness Gate (`protocol.mode = "verify_and_time"`):** Executes the compiled `.cubin` functionally in TSim on concrete deterministic FP32 tensors (`4×256` RMSNorm, `1,024`-element SwiGLU, `16×64×64` projection) and checks `allclose(rtol=1e-2, atol=1e-2)` against an independent pure-Python FP32 reference. Failing candidates are rejected immediately.
3. **Full-Shape Timing & Stall Profiling (`protocol.mode = "timing_only"`):** Evaluates passing `.cubin`s at full study shapes under `cache_state = "cold_l2"`, `replay_count = 1`, and `diagnostics = {"level": "instruction_hotspots", "top_k": 3}`:
   - **Fused Residual Add + RMSNorm:** `32 × 4,096` FP32 (`16` rounds)
   - **Fused SwiGLU Activation:** `16 × 14,336` FP32 (`12` rounds)
   - **Decode Linear Projection:** `M=16, N=256, K=512` FP32 (`12` rounds)
   - **3-Launch Forward Layer Chain:** Serial launch sequence (`RMSNorm → SwiGLU → Decode Projection`) comparing the baseline trio against the simulator-selected winning trio.

---

## 3. Physical Silicon Verification Protocol (`32 ns` CUPTI)

Physical measurements live in [`lib/cuda_harness.py`](lib/cuda_harness.py) and execute on Modal GPUs via [`modal_verify.py`](modal_verify.py) (or on a local Linux CUDA host via [`verify_silicon.py`](verify_silicon.py)).

### 3.1 Why `32 ns` On-Device CUPTI Instead of `cuEventElapsedTime`
Standard CUDA event timers (`cuEventElapsedTime`) exhibit **`2.048 µs` quantization** on modern NVIDIA GPUs, distorting short (`1.5–15 µs`) inference kernels, while host timers include `3–10 µs` of CPU driver launch latency. All primary receipts use **`CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL`** (`CUpti_ActivityKernel10`, `32 ns` on-device hardware timestamps) exclusively, with zero `cuEventElapsedTime` calls.

Every physical receipt runs an automated **`quantization_audit`** (`detect_quantization_artifacts()`) confirming measured medians do not cluster on `2.048 µs` multiples (`quantized_detected: false` across H200, B200, and B300).

### 3.2 Cold-L2 Cache Flushing
To match TSim's `cache_state = "cold_l2"` contract, every timed launch is preceded on the default stream by an asynchronous `cuMemsetD32Async` flush buffer sized strictly **`>= 1.25×` physical L2 capacity**:

| GPU SKU | Arch | Physical L2 | Cold-L2 Flush Buffer | SMs | Active Clock (`nvidia-smi`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **NVIDIA H200 SXM** | `sm_90a` | `60 MiB` | **`96 MiB`** (`1.60×`) | `132` | `1,980 MHz` |
| **NVIDIA B200 SXM** | `sm_100a` | `126.5 MiB` | **`160 MiB`** (`1.26×`) | `148` | `1,965 MHz` |
| **NVIDIA B300 SXM** | `sm_103a` | `126.5 MiB` | **`160 MiB`** (`1.26×`) | `148` | `2,032 MHz` |

The CUPTI callback filters out `MEMSET` records so only the target kernel's device start/end timestamps are recorded.

### 3.3 Randomized Interleaved Trials & On-Device Verification
1. **On-device correctness:** Before timing, each loaded `.cubin` executes once on freshly zeroed output buffers and is checked `allclose` against `r00` on physical silicon (`57/57` passed across H200, B200, B300).
2. **Warmup:** `20` unmeasured warmup iterations across all loaded candidates stabilize GPU P-state (`P0`) and clocks.
3. **Interleaved measurement:** `200` measurement rounds execute candidates in a deterministic randomized interleaved order (`seed = 20261127`) so thermal or clock drift cannot bias early vs. late candidates. Reported durations are exact medians (`p10` and `p90` are also saved).
4. **Telemetry:** `nvidia-smi` records SM clock, temperature, and power before, during warmup, and after each sweep.

### 3.4 Three-Launch Chain Metrics (Span vs. Kernel Sum)
For the 3-operator serial launch chain, the harness queues the cold-L2 flush followed by all 3 kernels back-to-back and reports two quantities:
- **CUPTI Span (`last_end - first_start`):** Includes inter-launch stream/host gaps (`378.970 → 96.303 µs` H200, `289.053 → 33.808 µs` B200, `284.097 → 97.665 µs` B300).
- **Kernel Sum (`sum(end_i - start_i)`):** Pure device execution time excluding inter-launch gaps (`376.778 → 15.296 µs` H200 [`24.63×`], `288.510 → 18.720 µs` B200 [`15.41×`], `283.569 → 17.600 µs` B300 [`16.11×`]).

---

## 4. Historical Selection vs. Calibrated Replay Transparency

This repository preserves **both** simulator states side by side:

1. **Historical Campaign Selection:** The earlier simulator revision that originally searched the 40 candidates per chip and locked `receipts/<chip>-preregistered.json` (unmodified inside `traces/<chip>-campaign.json` and `receipts/<chip>-preregistered.json`).
2. **Calibrated Simulator Replay ([`receipts/calibrated-replay.json`](receipts/calibrated-replay.json)):** Replays the **exact same 57 immutable preregistered `.cubin` digests** after single-variable silicon calibration probes covering:
   - **Predicated-off issue semantics:** Predicated-off instructions advance PC without arming phantom scoreboards or execution pipes.
   - **Warm `128 KiB` L1.5 ICache persistence:** Silicon probes verified all three chips retain instruction lines in L1.5 across data-only `160 MiB` cold-L2 flushes (`fill = 64c`, `lineCycles = 8c`), paired with exact on-chip CUPTI dispatch floor anchoring (`546 ns` H200, `1,480 ns` B200, `1,356 ns` B300).
   - **Fair-share HBM queueing:** Virtual-time fluid processor sharing eliminates FIFO stagger bias on full-chip bursts (reducing B200/B300 SwiGLU MAE from `4.27% / 2.98%` to `2.23% / 1.31%`).

| Target | Candidates | Overall MAE | RMSNorm MAE (`ρ`) | SwiGLU MAE (`ρ`) | Decode Proj MAE (`ρ`) | `>10%` Inversions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **H200 (`sm_90a`)** | 20 | **4.01%** | `3.05%` (`1.000`) | `5.65%` (`0.955`) | `3.19%` (`1.000`) | **`0 / 50`** |
| **B200 (`sm_100a`)** | 19 | **2.57%** | `2.52%` (`1.000`) | `2.23%` (`0.943`) | `2.90%` (`1.000`) | **`0 / 44`** |
| **B300 (`sm_103a`)** | 18 | **2.30%** | `2.64%` (`1.000`) | `1.31%` (`0.986`) | `2.96%` (`1.000`) | **`0 / 39`** |
| **All 3 Chips** | **57** | **2.99%** | — | — | — | **`0 / 133`** |

Subtracting the on-chip CUPTI dispatch floor from both simulated and physical durations shifts combined 57-kernel MAE from **`2.99%` → `3.82%`** (`4.76%` H200, `3.62%` B200, `2.98%` B300).

---

## 5. Statistical Metrics & Anti-Cherry-Picking Rules

We never score ranking quality solely by pooling heterogeneous operators whose latencies span two orders of magnitude (`2 µs` SwiGLU vs. `325 µs` naive RMSNorm), which artificially inflates correlation. Every operator is scored **within-task** using:
- **Spearman rank correlation (`ρ`)** and **Kendall rank correlation (`τ_b`)** with average-rank tie handling;
- **`>10%` pairwise inversions:** Pairs `(i, j)` where physical runtimes differ by `>10%`, yet the simulator reverses their order;
- **Untrimmed Mean Absolute Percentage Error (MAE):** `mean(|sim_us - physical_us| / physical_us × 100%)` over all preregistered candidates with zero outlier trimming.

---

## 6. Explicit Scope Boundaries

- The 3-operator search uses model-shaped synthetic FP32 tensors (`D=4096`, `D_ff=14336`, `M16×N256×K512`). The decode projection uses scalar FP32 FMA; full-scale `4096³` (`0.16–11.44 ms`) Blackwell `tcgen05` Tensor Core GEMMs across `FP16`, `FP8`, and `NVFP4` are verified in [Study 03](../03-blackwell-4096-and-harbor/WRITEUP.md) (alongside the H200/B200/B300 Nsight receipts in this study).
- The 3-launch chain times three serial launches with independent tensors rather than a full end-to-end transformer forward pass.
- In the raw Qwen3.5-27B vLLM capture receipt (`receipts/qwen35-vllm-h200.json`), the three RMSNorm shapes and SiLU+Mul pass `exact_bytes` (`1.46%` mean error on RMSNorm); an additional packed recurrent decode capture remains recorded in the raw receipt with an unresolved output mismatch and is excluded from the passing-kernel average.
- Running `modal_compare.py` or `run_study.py` against live `https://api.sim.theoric.com` uses the currently deployed simulator and compiler; always compare `.cubin` SHA-256 digests and `simulator_version` when diffing against archived receipts.
