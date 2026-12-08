# The stall profile as a kernel search signal

A CPU-hosted TSim campaign guided kernel optimization across three core LLM inference operators on **NVIDIA H200, B200, and B300** with zero GPU usage during search. Every single preregistered binary (**57/57** across all three GPUs) passed physical numerical verification on Modal silicon. Replaying those exact 57 locked `.cubin` binaries on the calibrated simulator (`93320f7`) achieves **`4.01%` MAE on H200, `2.57%` MAE on B200, and `2.30%` MAE on B300**, with **`0 / 133` `>10%` pairwise ranking inversions** and within-task Spearman **`ρ = 0.943–1.000`**.

Over three serial launches measured via `32 ns` CUPTI activity spans on Modal, the simulator-selected winners cut total end-to-end launch span from **378.970 → 96.303 µs on H200 (3.94×)**, **289.053 → 33.808 µs on B200 (8.55×)**, and **284.097 → 97.665 µs on B300 (2.91×)** — and cut pure summed device kernel duration by **24.63× (H200), 15.41× (B200), and 16.11× (B300)**. This study pairs model-shaped synthetic tensors for the 3-chip optimization campaign with an archived **Qwen3.5-27B** vLLM production decode capture (`1.46%` mean error on passing timed H200 kernels). See [METHODOLOGY.md](METHODOLOGY.md) for the full experimental, CUPTI, and calibration protocol.

## The experiment

Each target evaluates 40 CUDA C++ variants (`120` total across H200, B200, and B300) entirely on CPU (`CUDA_VISIBLE_DEVICES=""`). Every candidate first passes a concrete `allclose` correctness check against an independent CPU FP32 reference, then runs at full study shape with cold L2 and instruction-hotspot diagnostics. Before any physical GPU is touched, the harness locks a SHA-256 preregistered bundle containing the baseline (`r00`), simulator-selected winner, and a spread of intermediate candidates (`20` H200, `19` B200, `18` B300) for interleaved `32 ns` CUPTI verification on Modal.

| Operator | Shape | H200 CUPTI (`r00` → selected) | B200 CUPTI (`r00` → selected) | B300 CUPTI (`r00` → selected) |
| :--- | :--- | ---: | ---: | ---: |
| Fused residual add + RMSNorm | `32 × 4096` FP32 | `325.675 → 2.816 µs` | `239.389 → 3.584 µs` | `235.537 → 3.360 µs` |
| Fused SwiGLU | `16 × 14336` FP32 | `3.616 → 1.888 µs` | `3.648 → 2.496 µs`* | `3.392 → 2.304 µs` |
| Decode projection | `M16 × N256 × K512` FP32 | `47.135 → 10.559 µs` | `46.463 → 12.383 µs` | `45.120 → 12.032 µs` |

*\*On B200 SwiGLU, the simulator-selected `r06_vec2_fastexp_b512` measured `2.496 µs` vs. `2.464 µs` for `r09_vec4_fastexp_b512` — a single `32 ns` CUPTI clock tick (`1.3%`) apart.*

The projection in these receipts uses FP32 arrays and scalar FMA. Separate BF16 Tensor Core GEMM benchmarks live in the [H200](receipts/h200-nsight.json), [B200](receipts/b200-nsight.json), and [B300](receipts/b300-nsight.json) Nsight Compute calibration receipts. The three-launch harness times the operators serially with independent tensors to represent a forward-layer launch sequence rather than an end-to-end transformer forward pass.

![Candidate speedup relative to round zero with Modal CUPTI verification markers](plots/speedup-progression.png)

## Why the winners changed

- **Residual RMSNorm.** The one-thread-per-row baseline spends ~86% of stalls in long-scoreboard waits on H200. Block-parallel reductions expose independent global loads, warp shuffles eliminate redundant shared-memory traffic, and the one-pass `float4` variant (`r14_vec4_1pass_b512`) wins on all three chips (`2.816 µs` H200, `3.584 µs` B200, `3.360 µs` B300).
- **SwiGLU.** Launch geometry is target-specific in the `~2 µs` regime: H200 selected `float4` fast-exp at 256 threads (`r08_vec4_fastexp_b256`), whereas Blackwell B200 and B300 selected `float2` fast-exp at 512 threads (`r06_vec2_fastexp_b512`).
- **Decode projection.** Small `M=16` leaves little compute to amortize block-level synchronization. The warp-streaming specialist (`r11_warp_stream_smem_a_w8`) stages `A` in shared memory, streams `B`, and keeps accumulators in registers — winning across all three chips (`10.559 µs` H200, `12.383 µs` B200, `12.032 µs` B300) and outperforming generic shared-memory tiles (`r04`/`r05`).

![Composition of simulated stalls before and after selecting the fastest candidate](plots/stall-composition.png)

The [archived simulator traces](traces/) retain per-round cycle counts, stall breakdowns, register counts, launch geometry, and artifact digests across all 120 rounds. Running [`run_study.py`](run_study.py) or [`modal_compare.py`](modal_compare.py) against live `https://api.sim.theoric.com` saves full per-PC hotspot replies and resource telemetry.

## Calibrated timing parity vs. Modal silicon

Modal physical verification ran `20` warmups followed by `200` randomized interleaved launches (`seed = 20261127`) using `CUpti_ActivityKernel10` (`32 ns` device clock) with cold-L2 flushes of `96 MiB` (H200) and `160 MiB` (B200/B300). All three chips passed the quantization audit (`quantized_detected = false`).

Replaying the exact 57 immutable preregistered `.cubin` binaries on the calibrated simulator (`93320f7`, after `THE-270..273` fair-share HBM queueing, `128 KiB` warm L1.5 ICache persistence, and predicated-off issue fixes; full table in [receipts/calibrated-replay.json](receipts/calibrated-replay.json)):

| Target | Candidates (`OK`) | Campaign MAE | RMSNorm MAE (`ρ`) | SwiGLU MAE (`ρ`) | Decode Proj MAE (`ρ`) | `>10%` Inversions | Modal GPU Wall / Est. Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **H200** | `20 / 20` | **4.01%** | `3.05%` (`1.000`) | `5.65%` (`0.955`) | `3.19%` (`1.000`) | **`0 / 50`** | `3.08 s` (`$0.0039`) |
| **B200** | `19 / 19` | **2.57%** | `2.52%` (`1.000`) | `2.23%` (`0.943`) | `2.90%` (`1.000`) | **`0 / 44`** | `1.57 s` (`$0.0027`) |
| **B300** | `18 / 18` | **2.30%** | `2.64%` (`1.000`) | `1.31%` (`0.986`) | `2.96%` (`1.000`) | **`0 / 39`** | `3.05 s` (`$0.0053`) |

![Calibrated simulated vs. physical Modal CUPTI durations across H200, B200, and B300](plots/sim-vs-silicon.png)

Both the original historical campaign predictions (`8aad534`) and the calibrated replay predictions (`93320f7`) are preserved side by side in [plots/paired-candidates.csv](plots/paired-candidates.csv).

For the 3-launch serial chain, CUPTI span (`last_end - first_start`, including inter-launch host gaps) vs. pure summed kernel duration:
- **H200:** span `378.970 → 96.303 µs` (**3.94×**); kernel sum `376.778 → 15.296 µs` (**24.63×**)
- **B200:** span `289.053 → 33.808 µs` (**8.55×**); kernel sum `288.510 → 18.720 µs` (**15.41×**)
- **B300:** span `284.097 → 97.665 µs` (**2.91×**); kernel sum `283.569 → 17.600 µs` (**16.11×**)

Earlier [H200](receipts/historical-events/h200.json) and [B300](receipts/historical-events/b300.json) CUDA-event runs recorded **16.97×** and **12.33×** chain speedups under the older host-event timer; all headline numbers above use `32 ns` CUPTI activity spans.

## Production kernel walkthrough (Qwen3.5-27B)

The [Qwen3.5-27B vLLM capture](receipts/qwen35-vllm-h200.json) adds a reference from a running decode stack. Fused residual RMSNorm at one, four, and eight CTAs passed byte-for-byte against H200 capture outputs (`2.710`, `2.645`, and `2.667 µs` simulated vs. `2.783`, `2.763`, and `2.792 µs` on silicon — **`1.46%` mean error**, max `2.54%` on calibrated replay). The 17-CTA SiLU+Mul capture also passed exact bytes (`1.174 µs` vs. `1.544 µs` on H200). TSim response wall times for these four checks were `0.348–1.040 s` each (`2.87 s` total CPU time). The Qwen packed recurrent decode row remains in the raw receipt because timing proximity (`5.159` vs. `5.239 µs`) coexisted with an open byte-mismatch bug (`b7` offset `3407940`).

## Reproduce on Modal or try your own kernel

- **Full step-by-step guide:** [README.md](README.md)
- **Full experimental protocol:** [METHODOLOGY.md](METHODOLOGY.md)
- **Verify all 57 locked kernels on Modal GPUs (`~$0.012` total GPU compute):**
  ```sh
  modal run 01-inference-optimization/modal_verify.py --chip all
  ```
- **Try TSim CPU vs. Modal GPU side-by-side on presets or your own `.cu` kernel:**
  ```sh
  modal run 01-inference-optimization/modal_compare.py --chip h200 --preset all
  ```
- **Interactive browser Playground:** Open the [live residual RMSNorm baseline](https://sim.theoric.com/playground?preset=campaign-rmsnorm-naive&hw=H200) or browse all 120 campaign routes in [kernels/playground-links.json](kernels/playground-links.json):

| Operator | H200 selection | B200 selection | B300 selection |
| :--- | :--- | :--- | :--- |
| Residual RMSNorm | [`r14_vec4_1pass_b512`](https://sim.theoric.com/playground/k/llm-fused-res-rmsnorm-d4096-r14-vec4-1pass-b512?hw=H200) | [`r14_vec4_1pass_b512`](https://sim.theoric.com/playground/k/llm-fused-res-rmsnorm-d4096-r14-vec4-1pass-b512?hw=B200) | [`r14_vec4_1pass_b512`](https://sim.theoric.com/playground/k/llm-fused-res-rmsnorm-d4096-r14-vec4-1pass-b512?hw=B300) |
| SwiGLU | [`r08_vec4_fastexp_b256`](https://sim.theoric.com/playground/k/llm-fused-swiglu-d14336-r08-vec4-fastexp-b256?hw=H200) | [`r06_vec2_fastexp_b512`](https://sim.theoric.com/playground/k/llm-fused-swiglu-d14336-r06-vec2-fastexp-b512?hw=B200) | [`r06_vec2_fastexp_b512`](https://sim.theoric.com/playground/k/llm-fused-swiglu-d14336-r06-vec2-fastexp-b512?hw=B300) |
| Decode projection | [`r11_warp_stream_smem_a_w8`](https://sim.theoric.com/playground/k/llm-decode-proj-m16-n256-k512-r11-warp-stream-smem-a-w8?hw=H200) | [`r11_warp_stream_smem_a_w8`](https://sim.theoric.com/playground/k/llm-decode-proj-m16-n256-k512-r11-warp-stream-smem-a-w8?hw=B200) | [`r11_warp_stream_smem_a_w8`](https://sim.theoric.com/playground/k/llm-decode-proj-m16-n256-k512-r11-warp-stream-smem-a-w8?hw=B300) |
