# TSim Case Studies

Reproducible evidence for **[TSim](https://sim.theoric.com/)**, a deterministic CPU simulator of NVIDIA **H100, H200, B200, and B300** GPUs. Every claim in this repository is backed by runnable verification code, SHA-256-locked silicon receipts, or a one-command head-to-head check against physical Modal GPUs.

[TSim](https://sim.theoric.com/) · [API keys](https://sim.theoric.com/keys) · [Playground](https://sim.theoric.com/playground) · [Provenance & Licenses](PROVENANCE.md)

---

## Start here by use case

- **Evaluating TSim as an RL reward environment?** Start with **[Study 02: RL Policy Transfer](02-rl-env-inkling2-study/WRITEUP.md)** (`46.4% → 75.0%` held-out physical H200 `pass@1`, `0/50` ghost speedups, `ρ = 0.985`), **[Harbor CPU Template](harbor-tsim-template/README.md)** (`gpus = 0` 2-stage + symbolic grading), and **[Study 00: Safety & Determinism](00-correctness-and-timing-fidelity/WRITEUP.md)**.
- **Evaluating TSim on production `1–11 ms` Blackwell `4096³` GEMMs?** Start with **[Study 03: 4096³ Blackwell B200 Calibration](03-blackwell-4096-and-harbor/WRITEUP.md)** (`39` physical B200 `tcgen05` kernels across `FP16`/`FP8`/`NVFP4`, `9.1–12.2%` MAE, `τ_b = 0.82–0.95`, `0.0%` top-1 regret, `0` fitted parameters).
- **Evaluating TSim for kernel optimization & benchmarking?** Start with **[Study 01: 3-Chip Inference Optimization](01-inference-optimization/WRITEUP.md)** (`2.3–4.0%` calibrated MAE across H200/B200/B300, `0/133` `>10%` inversions) and run **`modal_compare.py`** on your own `.cu` kernel.

---

## Results at a glance

| Study | Core question | Verified highlights |
| :--- | :--- | :--- |
| **[00: Correctness, Safety & Timing Fidelity](00-correctness-and-timing-fidelity/WRITEUP.md)** | Does TSim compute bit-exact outputs, catch races/OOB like hardware sanitizers, fail closed, and track silicon timing? | **32/32** bit-exact vs. physical B200/B300 (incl. `tcgen05` & FlashAttention fwd/bwd) · race verdicts match `compute-sanitizer` on 19 H100 launches · **0.000%** cycle variance · held-out H100 FlashAttention **ρ = 1.0**, top-3 recall **100%** · 357 single-variable silicon probes · **964** real-world kernels across 8 DSLs · **89/89** curated kernels in **2.09 s** on an 8-core laptop CPU |
| **[01: 3-Chip Inference Optimization](01-inference-optimization/WRITEUP.md)** | Can TSim's timing and stall diagnostics select faster kernels on CPU that hold up on H200, B200, and B300 silicon? | **57/57** locked kernels numerically verified on physical silicon · calibrated MAE **4.01% / 2.57% / 2.30%**, **0/133** `>10%` inversions (within-task **ρ = 0.94–1.00**) · 3-launch kernel-sum speedup **24.6× / 15.4× / 16.1×** (serial span **3.94× / 8.55× / 2.91×**) · Qwen3.5-27B vLLM decode **1.46%** mean error |
| **[02: RL Policy Transfer (Inkling 2 Mini)](02-rl-env-inkling2-study/WRITEUP.md)** | Do CUDA kernel policies trained purely on CPU virtual H200 rewards transfer to physical H200 without reward hacking? | Preflight **ρ = 0.9939** (`0/404` inversions) · held-out physical H200 `pass@1` lifted from **26/56 (46.4%) → 42/56 (75.0%)** · Top-50 on-policy replay: **50/50** correct, **0/50** ghost speedups, latency **ρ = 0.9854** (up to **137.3×** physical speedup) · **0** CUDA crashes vs. `3` IMA crashes & `201` infra errors on physical GPU |
| **[03: 4096³ Blackwell B200 & Harbor Template](03-blackwell-4096-and-harbor/WRITEUP.md)** | Does TSim track production `1–11 ms` `4096³` Blackwell `tcgen05` GEMMs and drop cleanly into `gpus = 0` Harbor RL tasks? | **39/39** physical B200 `4096³` `tcgen05` GEMMs (`FP16`/`FP8`/`NVFP4`, `0.16–11.44 ms`, **0** fitted params) · full FP16 `tc-32-2-4-async` **`-8.23% / -8.42%`** in **`1.35 s`** CPU · MAE **9.11–12.24%**, **τ_b = 0.824–0.954**, **0.0%** top-1 regret across all 3 precisions · drop-in MIT **[`harbor-tsim-template`](harbor-tsim-template/README.md)** (`verify_and_time` + full-scale `timing_only` + `sampled_cta` symbolic verification) |

---

## Validate the claims yourself

Requires Python 3.9+ for offline archive verification (Python 3.10+ for plotting/Modal scripts).

### 1. Offline archive & self-test (no accounts, ~5 seconds)

```sh
shasum -a 256 -c SHA256SUMS
python3 00-correctness-and-timing-fidelity/check_archive.py
python3 00-correctness-and-timing-fidelity/validate_tsim_claims.py --mock-selftest --all-targets
python3 01-inference-optimization/check_archive.py
python3 03-blackwell-4096-and-harbor/check_archive.py
python3 harbor-tsim-template/tests/grade.py --offline-selftest
```

### 2. Live on TSim's CPU simulator (free API key, $0 GPU)

```sh
export TSIM_API_KEY="tsim_live_..."   # https://sim.theoric.com/keys

# 8 correctness, safety, and determinism checks across H200, B200, and B300
python3 00-correctness-and-timing-fidelity/validate_tsim_claims.py --all-targets
```

### 3. Head-to-head on physical Modal GPUs (~$0.01 per chip)

```sh
python3 -m pip install -r 01-inference-optimization/requirements-modal.txt
modal setup

# Same CUBINs on TSim and silicon: compute-sanitizer parity + 4-regime 32 ns CUPTI ladder
modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip h200

# Re-measure all 57 locked study kernels on H200, B200, and B300 (~$0.01 total)
modal run 01-inference-optimization/modal_verify.py --chip all

# Compare TSim vs. real GPU on your own CUDA kernel (.cu)
modal run 01-inference-optimization/modal_compare.py --chip b200 \
  --cu 01-inference-optimization/examples/custom_rmsnorm.cu \
  --spec 01-inference-optimization/examples/custom_rmsnorm.spec.json
```

Every Modal script supports `--dry-run` (prints the plan, spends `$0`) and `--tsim-only` (runs only the CPU side, no Modal account needed).

---

## Repository guide

- **`00-correctness-and-timing-fidelity/`**: bit-exact semantics, sanitizer parity, fail-closed safety, silicon micro-probes, and held-out generalization.
  - [WRITEUP.md](00-correctness-and-timing-fidelity/WRITEUP.md) · [METHODOLOGY.md](00-correctness-and-timing-fidelity/METHODOLOGY.md) · [README.md](00-correctness-and-timing-fidelity/README.md)
  - [`validate_tsim_claims.py`](00-correctness-and-timing-fidelity/validate_tsim_claims.py) · [`modal_validate_claims.py`](00-correctness-and-timing-fidelity/modal_validate_claims.py)
- **`01-inference-optimization/`**: zero-GPU stall-guided kernel search and 3-chip H200/B200/B300 CUPTI verification.
  - [WRITEUP.md](01-inference-optimization/WRITEUP.md) · [METHODOLOGY.md](01-inference-optimization/METHODOLOGY.md) · [README.md](01-inference-optimization/README.md)
  - [`modal_verify.py`](01-inference-optimization/modal_verify.py) · [`modal_compare.py`](01-inference-optimization/modal_compare.py)
- **`02-rl-env-inkling2-study/`**: training a 26B MoE CUDA kernel generator purely on virtual H200 rewards and auditing transfer on physical H200.
  - [WRITEUP.md](02-rl-env-inkling2-study/WRITEUP.md) · [README.md](02-rl-env-inkling2-study/README.md) · [Physical H200 tables](02-rl-env-inkling2-study/results/physical_h200/README.md)
- **`03-blackwell-4096-and-harbor/`**: production `4096³` (`0.16–11.44 ms`) NVIDIA B200 `tcgen05` calibration across `FP16`, `FP8`, and `NVFP4`.
  - [WRITEUP.md](03-blackwell-4096-and-harbor/WRITEUP.md) · [METHODOLOGY.md](03-blackwell-4096-and-harbor/METHODOLOGY.md) · [README.md](03-blackwell-4096-and-harbor/README.md) · [`check_archive.py`](03-blackwell-4096-and-harbor/check_archive.py)
- **`harbor-tsim-template/`**: MIT-licensed drop-in `gpus = 0` Harbor RL task template (`task.toml`, CPU `Dockerfile`, baseline + optimized CUDA kernels, and 2-stage + `symbolic_verification` grader).
  - [README.md](harbor-tsim-template/README.md) · [`task.toml`](harbor-tsim-template/task.toml) · [`tests/grade.py`](harbor-tsim-template/tests/grade.py)
- **[PROVENANCE.md](PROVENANCE.md)** and **[SHA256SUMS](SHA256SUMS)**: cryptographic receipt mapping, redaction scope, and third-party license notices.

---

## Run a blind check on your own kernels

Want to validate TSim on your own production shapes (including `≥1 ms` prefill/GEMM kernels) or discuss custom RL environments for **Hopper, Blackwell (B200/B300), or AMD**? Use [`modal_compare.py`](01-inference-optimization/modal_compare.py) directly or reach out at [sim.theoric.com](https://sim.theoric.com/).
