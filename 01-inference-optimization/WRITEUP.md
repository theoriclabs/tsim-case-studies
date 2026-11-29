# The stall profile as a kernel search signal

A CPU-hosted TSim campaign selected the fastest sampled physical candidate for each of three inference operators on both H200 and B300. Over three serial launches, the winning bundle cut the first-start to last-end CUPTI span from **378.970 to 96.303 µs on H200 (3.94×)** and **284.097 to 97.665 µs on B300 (2.91×)**. All 38 preregistered candidates passed the physical numerical check. This study uses model-shaped synthetic tensors for the optimization campaign and a separate archived Qwen3.5 capture as a production-kernel timing check.

## The experiment

The campaign evaluates 40 CUDA variants per target. Each candidate first passes a small deterministic `allclose` gate against a CPU reference. Then it is timed at the full study shape with cold L2 and instruction-hotspot diagnostics. The harness compares each passing candidate with the fastest prior candidate and keeps improvements. For physical verification, the preregistered bundle fixes the baseline, simulator-selected winner, and a spread of intermediate candidates by predicted timing before measuring the binaries.

| Operator | Shape | H200 median kernel duration, baseline → selected | B300 median kernel duration, baseline → selected |
| --- | --- | ---: | ---: |
| Fused residual add + RMSNorm | 32 rows × 4096 FP32 columns | 325.675 → 2.816 µs | 235.537 → 3.360 µs |
| Fused SwiGLU | 16 rows × 14336 FP32 elements | 3.616 → 1.888 µs | 3.392 → 2.304 µs |
| Decode projection | M16 × N256 × K512 FP32 | 47.135 → 10.559 µs | 45.120 → 12.032 µs |

The projection in these receipts uses FP32 arrays and scalar FMA. The separate BF16 GEMM in the [Nsight archetype receipts](receipts/h200-nsight.json) is a calibration workload with a different kernel and launch shape. The three-launch harness times the operators serially with their own tensors. This measures a launch sequence representative of a forward layer, with no dependent activation pipeline or end-to-end model throughput measurement.

![Candidate speedup relative to round zero with separate physical verification markers](plots/speedup-progression.png)

## Why the winners changed

- **Residual RMSNorm.** The one-thread-per-row baseline has about 86% long-scoreboard stalls on H200. Block-parallel reductions expose independent loads, warp shuffles reduce intra-warp communication, and the one-pass `float4` variant coalesces accesses and reuses values across the reduction. The H200 winner records 63% long-scoreboard and 15% barrier stalls. The B300 winner records 73% and 16%, respectively. These percentages express the composition of remaining stalls.
- **SwiGLU.** Target-specific launch geometry matters in the short-kernel regime. H200 selected the `float4` fast-exp kernel at 256 threads. B300 selected the `float2` fast-exp kernel at 512 threads. Within-operator Spearman correlation was 0.721 on H200 and 0.580 on B300. The selected winners transferred even though several close variants changed order.
- **Decode projection.** Small M leaves little room to amortize synchronization and data staging. The warp-streaming winner stages A in shared memory and streams B, with accumulators held in registers. The tiled r04/r05 variants on H200 are useful counterexamples to assuming a generic GEMM tile wins at decode shapes.

![Composition of simulated stalls before and after selecting the fastest candidate](plots/stall-composition.png)

The [archived simulator summaries](traces/) retain per-round cycle counts, stalls, register counts, launch geometry, and artifact digests. The historical exporter discarded full per-PC replies and occupancy. The [replay runner](run_study.py) saves exact API responses when rerun, including hotspot PCs and resources when the server returns them. The physical [H200](receipts/h200-nsight.json) and [B300](receipts/b300-nsight.json) Nsight suites are a separate calibration sample.

## What the hardware timing means

CUPTI measured 200 randomized interleaved launches after 20 warmups, with 96 MiB H200 and 160 MiB B300 cache flushes. The verifier compares candidate FP32 outputs with the round-zero kernel on the physical device. The separate simulator gate uses an independent CPU reference on a smaller shape. Reported medians use the device timestamps. The three-launch span includes inter-launch gaps. The medians of summed kernel durations were **376.778 → 15.296 µs on H200** and **283.569 → 17.600 µs on B300**. These sums are useful for understanding why a large improvement in device execution can yield a smaller improvement across serial launches. [CUPTI activity record](https://docs.nvidia.com/cupti/api/structCUpti__ActivityKernel10.html)

The earlier [H200](receipts/historical-events/h200.json) and [B300](receipts/historical-events/b300.json) CUDA-event runs measured **16.97×** and **12.33×** chain speedup. The historical H200 campaign estimated about **$0.008** in direct compute using CPU search plus one brief physical verification. That calculation excludes agent-model calls, provisioning, and developer time. The more recent [H200](receipts/h200-cupti.json) and [B300](receipts/b300-cupti.json) CUPTI captures estimate $0.0039 and $0.0053 for GPU wall time. These are rate-card calculations for the capture window.

![Simulated and physical per-kernel durations by target](plots/sim-vs-silicon.png)

The B300 archive stores predicted cycles. The parity plot converts them with the archived 2,032 MHz clock and 1.540 µs floor. Timing error is visible at small durations and within-operator rank is the relevant check for a search loop. The matched comparison is documented in the [paired-candidate table](plots/paired-candidates.csv).

## Production kernel walkthrough

The [Qwen3.5-27B vLLM capture](receipts/qwen35-vllm-h200.json) adds a reference from a running decode stack. Fused residual RMSNorm at one, four, and eight CTAs passed byte-for-byte against H200 capture outputs. The TSim times were 2.710, 2.645, and 2.667 µs, versus 2.783, 2.763, and 2.792 µs on silicon. The 17-CTA SiLU+Mul capture also passed exact bytes, with **1.174 µs simulated versus 1.544 µs on H200**, a 24% underestimate. TSim response wall times for these four archived checks were 0.348–1.040 s each. At the historical $0.08/hour CPU rate, their 2.87 s sum corresponds to about **$0.000064** of allocated CPU time. It is a rate-card illustration using request wall time.

The [public capture manifest](receipts/qwen35-capture-manifest.json) records launch geometry and Cubin digests for the four passing cases. The optional replay can use independently obtained matching captures. The generated code and device buffers are held in the local evidence archive pending redistribution clearance. A matched B300 physical baseline and optimization sweep remain open. The Qwen packed recurrent decode row also remains in the raw receipt because timing proximity (5.159 vs 5.239 µs) coexisted with a byte mismatch.

## Reproduce or inspect

Use the [offline and live reproduction guide](README.md). The [live residual RMSNorm preset](https://sim.theoric.com/playground?preset=campaign-rmsnorm-naive&hw=H200) opens the baseline now. The [round index](kernels/playground-links.json) maps all 80 campaign rounds to their source digests and catalog routes. The winning variants have the following routes for the Kernel Bank rollout.

| Operator | H200 selection | B300 selection |
| --- | --- | --- |
| Residual RMSNorm | [`r14_vec4_1pass_b512`](https://sim.theoric.com/playground/k/llm-fused-res-rmsnorm-d4096-r14-vec4-1pass-b512?hw=H200) | [`r14_vec4_1pass_b512`](https://sim.theoric.com/playground/k/llm-fused-res-rmsnorm-d4096-r14-vec4-1pass-b512?hw=B300) |
| SwiGLU | [`r08_vec4_fastexp_b256`](https://sim.theoric.com/playground/k/llm-fused-swiglu-d14336-r08-vec4-fastexp-b256?hw=H200) | [`r06_vec2_fastexp_b512`](https://sim.theoric.com/playground/k/llm-fused-swiglu-d14336-r06-vec2-fastexp-b512?hw=B300) |
| Decode projection | [`r11_warp_stream_smem_a_w8`](https://sim.theoric.com/playground/k/llm-decode-proj-m16-n256-k512-r11-warp-stream-smem-a-w8?hw=H200) | [`r11_warp_stream_smem_a_w8`](https://sim.theoric.com/playground/k/llm-decode-proj-m16-n256-k512-r11-warp-stream-smem-a-w8?hw=B300) |
