# TSim Case Studies

Reproducible experiments testing whether deterministic CPU GPU simulation (**[TSim](https://sim.theoric.com/)**) can predict physical silicon latency, guide kernel optimization, and serve as a fast RL reward environment across **NVIDIA H200, B200, and B300** GPUs — complete with turnkey **Modal** verification scripts, archived SHA-256 receipts, and offline figure generators.

[TSim](https://sim.theoric.com/) · [API Keys](https://sim.theoric.com/keys) · [Interactive Playground](https://sim.theoric.com/playground) · [Full Methodology](01-inference-optimization/METHODOLOGY.md)

---

## Summary of Verified Results

| Study | Verified Results | Silicon / Hardware Protocol |
| :--- | :--- | :--- |
| **[01 — Inference Optimization & 3-Chip Silicon Parity](01-inference-optimization/WRITEUP.md)** | **57/57** preregistered kernels passed physical correctness across **H200, B200, & B300**. Calibrated replay MAE: **4.01% (H200)**, **2.57% (B200)**, **2.30% (B300)** with **0/133** `>10%` ranking inversions (`ρ = 0.943–1.000`). 3-launch CUPTI span speedup: **3.94× H200**, **8.55× B200**, **2.91× B300** (kernel-sum speedup **24.6× / 15.4× / 16.1×**). Qwen3.5-27B decode check: **1.46% mean error**. | Modal H200, B200, & B300 GPUs · `32 ns` CUPTI activity spans · `96/160 MiB` cold-L2 flush · `200` randomized interleaved trials · `~$0.012` total GPU compute ([Methodology](01-inference-optimization/METHODOLOGY.md)) |
| **[02 — Inkling 2 Mini RL Environment](02-rl-env-inkling2-study/WRITEUP.md)** | Preflight achieved **ρ = 0.9939** (`30/30` paired timings vs. physical H200). Pre-audit virtual checkpoint passed **42/56** held-out physical H200 tasks per turn; **50/50** replayed Top-50 kernels passed on physical H200 with **0/50** ghost speedups. | Modal H200 + Tinker RL harness + hosted TSim CPU API (`$9.45` clean 22-update physical run vs. `$4.51` historical 40-update virtual run; clean matched-update virtual rerun documented in [STATUS.md](02-rl-env-inkling2-study/STATUS.md)) |

---

## Try It Yourself Against Modal (2 Minutes)

Anyone with a free TSim API key ([sim.theoric.com/keys](https://sim.theoric.com/keys)) and a [Modal](https://modal.com) account can independently verify TSim's predictions on real H200, B200, and B300 silicon:

```sh
# 1. Verify all archived SHA-256 receipts & 57 locked binaries offline ($0, ~2s)
shasum -a 256 -c SHA256SUMS
python 01-inference-optimization/check_archive.py

# 2. Install Modal + Matplotlib and authenticate
python -m pip install -r 01-inference-optimization/requirements-modal.txt
modal setup
export TSIM_API_KEY="tsim_live_..."

# 3. Compare TSim CPU vs. physical Modal GPU side-by-side on the exact same CUBIN
modal run 01-inference-optimization/modal_compare.py --chip h200 --preset all
modal run 01-inference-optimization/modal_compare.py --chip b200 --preset all

# 4. Or test YOUR OWN CUDA kernel (.cu) on TSim CPU + Modal H200/B200/B300
modal run 01-inference-optimization/modal_compare.py \
  --chip h200 \
  --cu 01-inference-optimization/examples/custom_rmsnorm.cu \
  --spec 01-inference-optimization/examples/custom_rmsnorm.spec.json

# 5. Reproduce the full 57-kernel locked CUPTI verification across H200, B200 & B300 (~$0.012 total GPU compute)
modal run 01-inference-optimization/modal_verify.py --chip all
```

No Modal account? Pass `--tsim-only` to `modal_compare.py` (or open the [Playground](https://sim.theoric.com/playground?preset=campaign-rmsnorm-naive&hw=H200)) to run CPU compilation, timing, and per-PC stall profiling at `$0` GPU cost:

```sh
python 01-inference-optimization/modal_compare.py --chip h200 --preset rmsnorm --tsim-only
```

---

## Repository Guide

- **`01-inference-optimization/`** — 3-chip (`H200`, `B200`, `B300`) inference optimization & silicon parity study:
  - [WRITEUP.md](01-inference-optimization/WRITEUP.md) — results, plots, and Qwen3.5 production walkthrough
  - [METHODOLOGY.md](01-inference-optimization/METHODOLOGY.md) — full CPU search, SHA-256 preregistration, `32 ns` CUPTI cold-L2 protocol, calibration provenance, and scope boundaries
  - [README.md](01-inference-optimization/README.md) — complete offline, hosted API, and Modal reproduction commands
  - [`modal_verify.py`](01-inference-optimization/modal_verify.py) — one-command Modal H200/B200/B300 CUPTI verification of locked or fresh bundles
  - [`modal_compare.py`](01-inference-optimization/modal_compare.py) — side-by-side TSim CPU vs. Modal GPU benchmark for presets or custom `.cu` kernels
- **`02-rl-env-inkling2-study/`** — Inkling 2 Mini RL environment study (TSim virtual H200 vs. Modal physical H200):
  - [WRITEUP.md](02-rl-env-inkling2-study/WRITEUP.md), [spec.md](02-rl-env-inkling2-study/spec.md), [STATUS.md](02-rl-env-inkling2-study/STATUS.md), and [README.md](02-rl-env-inkling2-study/README.md)
- **[PROVENANCE.md](PROVENANCE.md)** & **[SHA256SUMS](SHA256SUMS)** — cryptographic digests, sanitization map, and third-party license notices.
