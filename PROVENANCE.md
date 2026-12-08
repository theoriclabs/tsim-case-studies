# Provenance and notices

## Correctness, safety & timing fidelity (Study 00)

The Study 00 receipts are exported from the TSim repository (`theoriclabs/tsim` at `0cfd0c9`): `docs/benchmarks/blackwell_the358_silicon_report.json` (THE-358), `h100_the347_racecheck_report.json` (THE-347), `blackwell_8w_fused_racecheck_report.json`, `tier3_probes_v1.json` (THE-273), `h100_attention_calibration_report.json`, `railway_load_v1.json`, the curated 89-kernel corpus benchmark run, and the 3,263-kernel TheoricKB timing audit summary. The export removes Modal call and app IDs, internal deployment URLs, and local paths. The 357-case probe suite is compacted to exact percentiles and sample counts in place of raw sample arrays. The [Study 00 provenance map](00-correctness-and-timing-fidelity/receipts/release-provenance.json) records the original and public SHA-256 for each file. The audit's outcome rollup and per-DSL breakdown are reproduced in the `theorickb_3263_timing_audit` section of [cpu-throughput-and-corpus.json](00-correctness-and-timing-fidelity/receipts/cpu-throughput-and-corpus.json).

## TSim campaigns (H200, B200, B300)

The historical inference campaign evidence comes from TSim revision `8aad534`. The CUPTI verifier and receipts were introduced at `6851642`. The earlier CUDA-event receipts came from `482aeec`. The round source reconstruction uses `b842c3e` for H200 and B200, and `482aeec` for B300. Each of the **57 matched physical receipts** (`20` H200, `19` B200, `18` B300) points to a Cubin compiled from an archived Theoric CUDA source. The public bundles retain these matched sources and Cubins. The compiled payloads are CUDA ELF device objects from the campaign source. Running the physical verifier requires either Modal (`modal_verify.py` / `modal_compare.py`) or a separately installed NVIDIA driver, CUDA toolkit, and CUPTI (`verify_silicon.py`). [CUDA Toolkit license](https://docs.nvidia.com/cuda/archive/12.9.1/eula/index.html)

The calibrated replay ([01-inference-optimization/receipts/calibrated-replay.json](01-inference-optimization/receipts/calibrated-replay.json)) originates from TSim revision `93320f7f6bd793757c80c1859582de29abf21813` (`docs/benchmarks/current_simulator_replay.json`, post-`THE-270..273` fair-share HBM queueing, warm L1.5 ICache, and predicated-off issue fixes) replaying the exact 57 immutable preregistered `.cubin` digests against their physical `32 ns` Modal CUPTI receipts without mutating any historical bundle or measurement.

The [release provenance map](01-inference-optimization/receipts/release-provenance.json) records original and public digests for the inference receipts, calibrated replay, and traces that had deployment URLs, provider call IDs, or temporary paths removed. The physical receipts retain the historical preregistration digest and identify the public bundle digest separately. Cubin bytes, per-candidate digests, and measurements are preserved.

## Qwen3.5 serving evidence

The public archive includes the [observed timing and correctness results](01-inference-optimization/receipts/qwen35-vllm-h200.json) and the [launch manifest](01-inference-optimization/receipts/qwen35-capture-manifest.json). The capture used synthetic token sequences with real model weights. The four H200 launch manifests, compiled payloads, and buffer files match the local Yellow replay archive. Its serving configuration records vLLM 0.33.0 at `4ba787ec9959e566d3b587a796dff07673324da5` and the Qwen model at `fc05daec18b0a78c049392ed2e771dde82bdf654`. [Pinned vLLM license](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/LICENSE) · [Pinned Qwen model license](https://huggingface.co/Qwen/Qwen3.5-27B/blob/fc05daec18b0a78c049392ed2e771dde82bdf654/LICENSE)

Those upstream license records cover the named projects. The exact generated-code redistribution chain and notice set for the archived copies remain unverified. The device buffers came from real-weight inference, and some compiler artifacts contain capture locators. The public release therefore excludes the Qwen Cubins, PTX, SASS, and buffers, along with the test descriptors that depend on them. The optional replay requires externally supplied captures.

## RL evidence

The archived RL results and original harness originate from TSim branch `inkling2-rl` at `572ef36`. The public harness adds a hosted API option for fresh runs. The archived measurements retain their original backend and protocol provenance. The public export preserves measurement, outcome, and billing fields. It removes generated policy source, verbose compiler diagnostics, private resource and checkpoint locators, and internal service configuration. The [RL provenance map](02-rl-env-inkling2-study/results/provenance.json) records original and public file digests and which original sidecars were checked. Shipped sidecars verify public bytes. Historical calibration references inside measurements still identify the original inputs.

The December 1 checkpoint and replay export originates at `9fa6d6c36cba24b792f73a55b68c1f737eb71b77`. It preserves per-task outcomes, timing data, published digests, and aggregate spend. The `physical_h200_export` entry in the provenance map records the source and public digests. The new physical timings came from Compute-provisioned RunPod H200s. Speed thresholds use the original Modal reference timings. [Public evaluation archive](02-rl-env-inkling2-study/results/physical_h200/README.md)

The task manifest and harness adapt KernelBench at `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`. Copyright © 2023 Anne Ouyang, Simon Guo, and Azalia Mirhoseini, Scaling Intelligence Lab, Stanford University. [Included KernelBench notice](licenses/KernelBench.txt) · [Pinned upstream license](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/LICENSE)

The SVG figures contain DejaVu Sans outlines generated by Matplotlib. [Included DejaVu notice](licenses/DejaVu.txt)

The root MIT license covers original case-study materials. Third-party material retains its applicable terms.
