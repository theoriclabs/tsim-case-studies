# Study 01: Stall-Guided Inference Optimization Across H200, B200 & B300

A CPU-only TSim campaign guided CUDA kernel optimization across three core LLM inference operators on **NVIDIA H200, B200, and B300** with zero GPU usage during search. Every preregistered binary (**57/57** across all three GPUs) passed physical numerical verification on Modal silicon. Replaying those exact 57 locked `.cubin` binaries on the calibrated simulator achieves **`4.01%` MAE on H200, `2.57%` MAE on B200, and `2.30%` MAE on B300** (`2.99%` combined), with **`0 / 133` `>10%` pairwise ranking inversions** and within-task Spearman **`ρ = 0.943–1.000`**.

Over three serial launches measured via `32 ns` on-device CUPTI timestamps on physical GPUs, the simulator-selected winners cut summed device kernel duration by **24.63× (H200), 15.41× (B200), and 16.11× (B300)**—and cut end-to-end 3-launch CUPTI span (including inter-launch gaps) by **3.94× (H200), 8.55× (B200), and 2.91× (B300)**. This study pairs model-shaped synthetic tensors for the 3-chip search with a production **Qwen3.5-27B** vLLM decode capture (`1.46%` mean error on passing timed H200 kernels). See [METHODOLOGY.md](METHODOLOGY.md) for full experimental and CUPTI protocols.

## The experiment

Each target evaluates 40 CUDA C++ variants (`120` total across H200, B200, and B300) entirely on CPU (`CUDA_VISIBLE_DEVICES=""`). Every candidate must first pass concrete `allclose` correctness verification against an independent FP32 reference, then runs at full study shape under cold-L2 with instruction-hotspot diagnostics. Before any physical GPU is touched, the harness locks a SHA-256 preregistered bundle containing the naive baseline (`r00`), the simulator-selected winner, and a spread of intermediate candidates (`20` H200, `19` B200, `18` B300) for interleaved `32 ns` CUPTI verification on physical GPUs.

| Operator | Shape | H200 CUPTI (`r00` → selected) | B200 CUPTI (`r00` → selected) | B300 CUPTI (`r00` → selected) |
| :--- | :--- | ---: | ---: | ---: |
| Fused residual add + RMSNorm | `32 × 4096` FP32 | `325.675 → 2.816 µs` | `239.389 → 3.584 µs` | `235.537 → 3.360 µs` |
| Fused SwiGLU | `16 × 14336` FP32 | `3.616 → 1.888 µs` | `3.648 → 2.496 µs`* | `3.392 → 2.304 µs` |
| Decode projection | `M16 × N256 × K512` FP32 | `47.135 → 10.559 µs` | `46.463 → 12.383 µs` | `45.120 → 12.032 µs` |

*\*On B200 SwiGLU, the simulator-selected `r06_vec2_fastexp_b512` measured `2.496 µs` vs. `2.464 µs` for `r09_vec4_fastexp_b512` — a single `32 ns` CUPTI clock tick (`1.3%`) apart.*

The decode projection in these receipts uses FP32 scalar FMA. Separate BF16 Tensor Core GEMM benchmarks live in the [H200](receipts/h200-nsight.json), [B200](receipts/b200-nsight.json), and [B300](receipts/b300-nsight.json) Nsight Compute receipts. The 3-launch chain times the operators serially with independent tensors to represent a forward-layer launch sequence rather than a full end-to-end transformer forward pass.

![Candidate speedup relative to round zero with Modal CUPTI verification markers](plots/speedup-progression.png)

## Why the winners changed

- **Residual RMSNorm.** The one-thread-per-row baseline spends ~86% of stalls in `long_scoreboard` waits on H200. Block-parallel reductions expose independent global loads, warp shuffles eliminate redundant shared-memory traffic, and the one-pass `float4` variant (`r14_vec4_1pass_b512`) wins on all three chips (`2.816 µs` H200, `3.584 µs` B200, `3.360 µs` B300).
- **SwiGLU.** Launch geometry is target-specific in the `~2 µs` regime: H200 selected `float4` fast-exp at 256 threads (`r08_vec4_fastexp_b256`), whereas Blackwell B200 and B300 selected `float2` fast-exp at 512 threads (`r06_vec2_fastexp_b512`).
- **Decode projection.** Small `M=16` leaves little compute to amortize block-level synchronization. The warp-streaming specialist (`r11_warp_stream_smem_a_w8`) stages `A` in shared memory, streams `B`, and keeps accumulators in registers—winning across all three chips (`10.559 µs` H200, `12.383 µs` B200, `12.032 µs` B300) and outperforming generic shared-memory tiles (`r04`/`r05`).

![Composition of simulated stalls before and after selecting the fastest candidate](plots/stall-composition.png)

The [archived simulator traces](traces/) retain per-round cycle counts, stall breakdowns, register counts, launch geometry, and artifact digests across all 120 rounds. Running [`run_study.py`](run_study.py) or [`modal_compare.py`](modal_compare.py) against live `https://api.sim.theoric.com` saves full per-PC hotspot replies and resource telemetry.

## Calibrated timing parity vs. physical silicon

Physical verification ran `20` warmups followed by `200` randomized interleaved launches (`seed = 20261127`) using on-device `CUpti_ActivityKernel10` (`32 ns` clock) with cold-L2 flushes of `96 MiB` (H200) and `160 MiB` (B200/B300). All three chips passed the quantization audit (`quantized_detected = false`).

Replaying the exact 57 immutable preregistered `.cubin` binaries on the calibrated simulator (after single-variable micro-probe calibration of fair-share HBM queueing, `128 KiB` warm L1.5 ICache persistence, and predicated-off issue semantics; full table in [receipts/calibrated-replay.json](receipts/calibrated-replay.json)):

| Target | Candidates (`OK`) | Campaign MAE | RMSNorm MAE (`ρ`) | SwiGLU MAE (`ρ`) | Decode Proj MAE (`ρ`) | `>10%` Inversions | Modal GPU Wall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **H200** | `20 / 20` | **4.01%** | `3.05%` (`1.000`) | `5.65%` (`0.955`) | `3.19%` (`1.000`) | **`0 / 50`** | `3.08 s` |
| **B200** | `19 / 19` | **2.57%** | `2.52%` (`1.000`) | `2.23%` (`0.943`) | `2.90%` (`1.000`) | **`0 / 44`** | `1.57 s` |
| **B300** | `18 / 18` | **2.30%** | `2.64%` (`1.000`) | `1.31%` (`0.986`) | `2.96%` (`1.000`) | **`0 / 39`** | `3.05 s` |

![Calibrated simulated vs. physical Modal CUPTI durations across H200, B200, and B300](plots/sim-vs-silicon.png)

> **Accuracy & Scope Transparency:**
> - **Pre- vs. post-calibration:** Initial bring-up MAE across the historical campaign was `~12–18%`; the `2.30–4.01%` (`2.99%` combined) figures above are post-probe calibration (both historical and calibrated predictions are preserved side by side in [plots/paired-candidates.csv](plots/paired-candidates.csv)). For held-out generalization on kernels excluded from calibration, see Study 00 (`6.29%` MAE / `2.99%` non-evicted, `ρ = 1.0` on H100 FlashAttention) and Study 02 (`ρ = 0.985`, `0/50` ghost speedups on RL-generated H200 kernels).
> - **Launch cost separation:** Host/driver launch overhead (`~3–10 µs`) is excluded from both sides via `32 ns` on-device CUPTI timestamps. Subtracting even the remaining on-chip GigaThread dispatch floor (`0.55 µs` H200, `1.48 µs` B200, `1.36 µs` B300) moves the 57-kernel MAE only from **`2.99%` → `3.82%`**.
> - **Runtime range (`µs` decode AND `1–11 ms` prefill/GEMM):** Locked silicon pairs in this study span `1.89–325.68 µs` (latency-bound LLM decode/fusion regime). Production millisecond-scale `4096³` (`0.16–11.44 ms`) Blackwell B200 `tcgen05` GEMMs across `FP16`, `FP8`, and `NVFP4` are now verified with **0 fitted parameters** in **[Study 03](../03-blackwell-4096-and-harbor/WRITEUP.md)** (`9.11–12.24%` MAE, Kendall `τ_b = 0.824–0.954`, `0.0%` top-1 regret; full FP16 `-8.23% / -8.42%` in `1.35 s` CPU), and you can check your own shapes head-to-head with `modal_compare.py`.

For the 3-launch serial chain, CUPTI span (`last_end - first_start`, including inter-launch gaps) vs. pure summed device kernel duration:
- **H200:** span `378.970 → 96.303 µs` (**3.94×**); kernel sum `376.778 → 15.296 µs` (**24.63×**)
- **B200:** span `289.053 → 33.808 µs` (**8.55×**); kernel sum `288.510 → 18.720 µs` (**15.41×**)
- **B300:** span `284.097 → 97.665 µs` (**2.91×**); kernel sum `283.569 → 17.600 µs` (**16.11×**)

## Production serving capture (Qwen3.5-27B on vLLM)

The [Qwen3.5-27B vLLM capture](receipts/qwen35-vllm-h200.json) validates TSim against kernels captured from a live H200 decode stack. Fused residual RMSNorm at 1, 4, and 8 CTAs passed bit-for-bit (`exact_bytes`) against H200 outputs (`2.710`, `2.645`, and `2.667 µs` simulated vs. `2.783`, `2.763`, and `2.792 µs` on silicon — **`1.46%` mean error**, max `2.54%`). The 17-CTA SiLU+Mul capture also passed exact bytes (`1.174 µs` vs. `1.544 µs` on H200). TSim CPU wall time was `0.35–1.04 s` per check (`2.87 s` total).

## Beyond Study 01: Blackwell Production Scale, E2E Serving & Diagnostics (Updated Dec 2026)

Since locking the 57 decode/fusion `.cubin` receipts above, we extended TSim's inference optimization stack across four major fronts:
- **End-to-end `Qwen/Qwen3.8-27B` serving (`v0.6.0`, [theoriclabs/theoric-qwen38-modal](https://github.com/theoriclabs/theoric-qwen38-modal)):** 50 zero-spill Hopper/Blackwell CUDA kernels designed, verified against FP32 oracles, and ranked zero-GPU on TSim (`6.07%` MAPE / `4.47%` median APE on GEMM v2; `31/35` = `88.6%` top-1 accuracy, `0.56%` mean regret), delivering **`+7.60%` E2E throughput** (`68.98 → 74.22 tok/s`, `−1,031 µs/step` at `B=1`; **`1,001.03 tok/s`** at `B=16`) in **`vLLM 0.35.0`** and **`+7.34%`** (`−998 µs/step` at `B=1`, `+4.00%` to `+6.51%` across `B=2..16`, `100%` positive TTFT) in **`SGLang 1.0.0`** on physical H200.
- **Production `4096³` (`0.16–11.44 ms`) Blackwell B200 `tcgen05` GEMMs ([Study 03](../03-blackwell-4096-and-harbor/WRITEUP.md)):** 39 physical B200 `tcgen05` schedules (`FP16`, `FP8`, `NVFP4`, including `.2CTA` TMA clusters and 4-panel grouped swizzles) verified with **0 fitted parameters** (`9.11–12.24%` MAE, `τ_b = 0.824–0.954`, **`0.0%` top-1 regret** across all three precisions; full FP16 `tc-32-2-4-async` in `1.35 s` CPU at `-8.23% / -8.42%`).
- **Causal critical-path DAGs, DWARF attribution & multi-grid PDL:** Beyond per-PC SASS stall breakdowns, TSim computes backward launch critical-path DAGs from `EXIT`, maps stalls back to CUDA/Triton source lines via ELF `.debug_line`, runs counterfactual latency interventions, and models multi-grid Programmatic Dependent Launch (`PDL`) overlap (`GDC.LAUNCH_DEPENDENTS` / `GDC.WAIT`) for serving pipelines.
- **Self-serve Python SDK & CLI:** Install the zero-dependency client directly (`pip install https://sim.theoric.com/sdk/tsim_client-0.1.0-py3-none-any.whl`) with built-in `symbolic_verification` (`safety_only`, `sampled_cta`, `full_symbolic`) and stratified `sampled_cta` timing helpers.

## Reproduce on Modal or test your own kernel

- **Step-by-step reproduction guide:** [README.md](README.md)
- **Full measurement & calibration protocol:** [METHODOLOGY.md](METHODOLOGY.md)
- **Verify all 57 locked kernels on Modal GPUs (`~$0.01` total GPU compute):**
  ```sh
  modal run 01-inference-optimization/modal_verify.py --chip all
  ```
- **Compare TSim CPU vs. Modal GPU on presets or your own `.cu` kernel:**
  ```sh
  modal run 01-inference-optimization/modal_compare.py --chip h200 --preset all
  ```
- **Interactive Playground:** Inspect the [residual RMSNorm baseline](https://sim.theoric.com/playground?preset=campaign-rmsnorm-naive&hw=H200) or winning candidates below:

| Operator | H200 selection | B200 selection | B300 selection |
| :--- | :--- | :--- | :--- |
| Residual RMSNorm | [`r14_vec4_1pass_b512`](https://sim.theoric.com/playground/k/llm-fused-res-rmsnorm-d4096-r14-vec4-1pass-b512?hw=H200) | [`r14_vec4_1pass_b512`](https://sim.theoric.com/playground/k/llm-fused-res-rmsnorm-d4096-r14-vec4-1pass-b512?hw=B200) | [`r14_vec4_1pass_b512`](https://sim.theoric.com/playground/k/llm-fused-res-rmsnorm-d4096-r14-vec4-1pass-b512?hw=B300) |
| SwiGLU | [`r08_vec4_fastexp_b256`](https://sim.theoric.com/playground/k/llm-fused-swiglu-d14336-r08-vec4-fastexp-b256?hw=H200) | [`r06_vec2_fastexp_b512`](https://sim.theoric.com/playground/k/llm-fused-swiglu-d14336-r06-vec2-fastexp-b512?hw=B200) | [`r06_vec2_fastexp_b512`](https://sim.theoric.com/playground/k/llm-fused-swiglu-d14336-r06-vec2-fastexp-b512?hw=B300) |
| Decode projection | [`r11_warp_stream_smem_a_w8`](https://sim.theoric.com/playground/k/llm-decode-proj-m16-n256-k512-r11-warp-stream-smem-a-w8?hw=H200) | [`r11_warp_stream_smem_a_w8`](https://sim.theoric.com/playground/k/llm-decode-proj-m16-n256-k512-r11-warp-stream-smem-a-w8?hw=B200) | [`r11_warp_stream_smem_a_w8`](https://sim.theoric.com/playground/k/llm-decode-proj-m16-n256-k512-r11-warp-stream-smem-a-w8?hw=B300) |
