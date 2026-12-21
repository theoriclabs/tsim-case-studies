# Provenance and License Notices

This repository packages sanitized, SHA-256-verified measurement receipts, figures, and runnable validation scripts for TSim across Studies 00, 01, 02, and 03, plus the MIT-licensed 4-task `harbor-tsim-template` `gpus = 0` starter suite.

## Study 00 — Correctness, safety & timing fidelity

The Study 00 receipts cover Blackwell 256-bit/TMEM silicon equivalence, H100 and Blackwell `compute-sanitizer` racecheck parity, the 357-case single-variable microarchitectural probe suite, the 24-variant H100 FlashAttention holdout, CPU concurrency/determinism soak testing, an 89-kernel curated multi-DSL benchmark, and a 3,263-kernel open-source GPU corpus audit. Public exports omit provider call/app IDs, internal deployment URLs, local filesystem paths, and personal CLI profiles, and compact the 200-sample probe arrays into exact percentiles and sample counts. Original and exported SHA-256 digests are recorded in [00-correctness-and-timing-fidelity/receipts/release-provenance.json](00-correctness-and-timing-fidelity/receipts/release-provenance.json).

## Study 01 — 3-chip inference optimization (H200, B200, B300)

Each of the **57 matched physical receipts** (`20` H200, `19` B200, `18` B300) pairs an immutable compiled `.cubin` (compiled from the archived CUDA sources in `01-inference-optimization/kernels/`) with `32 ns` device-side CUPTI measurements on physical silicon. Both the original campaign selection predictions and the calibrated simulator replay ([01-inference-optimization/receipts/calibrated-replay.json](01-inference-optimization/receipts/calibrated-replay.json)) are preserved side by side without mutating any historical binary or hardware measurement. Running physical verification locally requires either Modal (`modal_verify.py` / `modal_compare.py`) or a Linux CUDA host with CUPTI (`verify_silicon.py`). [CUDA Toolkit license](https://docs.nvidia.com/cuda/archive/12.9.1/eula/index.html)

Original and exported digests for sanitized inference receipts are tracked in [01-inference-optimization/receipts/release-provenance.json](01-inference-optimization/receipts/release-provenance.json).

## Qwen3.5-27B serving capture

The archive includes the [observed timing and exact-byte results](01-inference-optimization/receipts/qwen35-vllm-h200.json) and [launch manifest](01-inference-optimization/receipts/qwen35-capture-manifest.json) captured from vLLM 0.33.0 (`4ba787ec`) running Qwen3.5-27B (`fc05daec`) on H200 with synthetic token sequences and real model weights. To respect third-party model and framework redistribution terms, compiled Qwen device binaries and weight-derived tensor buffers are excluded from this public repository; `replay_qwen.py` accepts externally supplied captures.
- [Pinned vLLM license](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/LICENSE)
- [Pinned Qwen model license](https://huggingface.co/Qwen/Qwen3.5-27B/blob/fc05daec18b0a78c049392ed2e771dde82bdf654/LICENSE)

## Study 02 — Inkling 2 Mini RL environment study

The archived RL results preserve preflight correlation receipts, base-model and trained-checkpoint physical H200 evaluations, the Top-50 on-policy Goodhart replay, and aggregate resource snapshots. Public exports omit raw generated candidate text, verbose compiler diagnostics, private checkpoint/storage locators, and internal operational logs. Original and exported SHA-256 digests are recorded in [02-rl-env-inkling2-study/results/provenance.json](02-rl-env-inkling2-study/results/provenance.json).

Held-out checkpoint and Top-50 replay physical measurements ran on dedicated H200 SXM GPUs; naive reference timings use the frozen baseline evaluation. See [02-rl-env-inkling2-study/results/physical_h200/README.md](02-rl-env-inkling2-study/results/physical_h200/README.md).

## Study 03 — 4096³ Blackwell B200 calibration & Harbor CPU template

The Study 03 receipts archive all 39 unique passing `4096³` dense `tcgen05` GEMM schedules (`14` FP16, `14` FP8, `11` NVFP4) measured on physical NVIDIA B200 SXM hardware (`1965 MHz` SM, `126.5 MiB` L2, CUDA 13.0, `n = 31` timed repeats per kernel/regime across both warm-L2 and 253 MiB evicted-L2 protocols), alongside the frozen pre-calibration ledger for before/after comparison. Public exports omit only internal tracking metadata and ephemeral cloud call IDs; original and exported SHA-256 digests are recorded in [03-blackwell-4096-and-harbor/receipts/release-provenance.json](03-blackwell-4096-and-harbor/receipts/release-provenance.json). The companion [harbor-tsim-template](harbor-tsim-template/README.md) directory is an original MIT-licensed 4-task `gpus = 0` Harbor starter suite spanning CUDA C++ and Triton 3.x.

## Third-party attributions & licenses

- **KernelBench:** The Study 02 task manifest and harness adapt KernelBench (`423217d9`). Copyright © 2023 Anne Ouyang, Simon Guo, and Azalia Mirhoseini, Scaling Intelligence Lab, Stanford University. [Included KernelBench notice](licenses/KernelBench.txt) · [Upstream license](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/LICENSE)
- **DejaVu Fonts:** SVG figures embed DejaVu Sans outlines generated by Matplotlib. [Included DejaVu notice](licenses/DejaVu.txt)
- **Repository License:** Original case-study documentation, scripts, and kernels are licensed under the root [MIT License](LICENSE). Third-party materials retain their original licenses.
