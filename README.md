# TSim Case Studies

Reproducible evidence and runnable `gpus = 0` Harbor RL tasks for **[TSim](https://sim.theoric.com/)**, a deterministic CPU simulator of NVIDIA **H100, H200, B200, and B300** GPUs. Every claim in this repository is backed by runnable verification code, SHA-256-locked silicon receipts, or a one-command head-to-head check against physical Modal GPUs.

[TSim](https://sim.theoric.com/) · [One-Click Agent Skill (`SKILL.md`)](https://sim.theoric.com/SKILL.md) · [API keys](https://sim.theoric.com/keys) · [Python SDK (`tsim-client`)](https://sim.theoric.com/sdk/tsim_client.py) · [Playground](https://sim.theoric.com/playground) · [Provenance & Licenses](PROVENANCE.md)

> **Try TSim with your coding agent in one step:** Point Claude Code, Codex, Cursor, or Antigravity at [`https://sim.theoric.com/SKILL.md`](https://sim.theoric.com/SKILL.md) (or install directly from this repo via `npx skills add theoriclabs/tsim-case-studies` — [`skills/tsim/SKILL.md`](skills/tsim/SKILL.md)). Includes 1-click browser device login (`tsim login`), a 60-second virtual silicon proof, and kernel profiling workflows.

---

## Start here by use case

- **Want runnable `gpus = 0` Harbor RL sample tasks right now?** Jump to **[`harbor-tsim-template/`](harbor-tsim-template/README.md)** — **4 live-verified MIT-licensed Harbor tasks** (CUDA C++ Fused Residual RMSNorm, Vectorized SwiGLU, Shared-Memory Tiled GEMM, and CPU AOT-compiled Triton 3.x Row Softmax) plus an anti-cheat negative control, all grading on CPU (`gpus = 0`, `0.000%` CV) via `tsim-client`.
- **Evaluating TSim as an RL reward environment?** Start with **[Study 02: RL Policy Transfer](02-rl-env-inkling2-study/WRITEUP.md)** (`46.4% → 75.0%` held-out physical H200 `pass@1`, `0/50` ghost speedups, `ρ = 0.985`), **[`harbor-tsim-template/`](harbor-tsim-template/README.md)**, and **[Study 00: Safety & Determinism](00-correctness-and-timing-fidelity/WRITEUP.md)**.
- **Evaluating TSim on production `1–11 ms` Blackwell `4096³` GEMMs?** Start with **[Study 03: 4096³ Blackwell B200 Calibration](03-blackwell-4096-and-harbor/WRITEUP.md)** (`39` physical B200 `tcgen05` kernels across `FP16`/`FP8`/`NVFP4`, `9.1–12.2%` MAE, `τ_b = 0.82–0.95`, `0.0%` top-1 regret, `0` fitted parameters).
- **Evaluating TSim for inference & kernel optimization?** Start with **[Study 01: 3-Chip Inference Optimization](01-inference-optimization/WRITEUP.md)** (`2.3–4.0%` calibrated MAE across H200/B200/B300, `0/133` `>10%` inversions, causal critical-path/DWARF attribution, multi-grid PDL) and run **`modal_compare.py`** on your own `.cu` kernel.

---

## Results at a glance

| Study / Suite | Core question | Verified highlights |
| :--- | :--- | :--- |
| **[`harbor-tsim-template/`](harbor-tsim-template/README.md)** | How do you drop TSim into a `gpus = 0` Harbor RL environment today? | **4 live-verified `gpus = 0` tasks** on virtual B200 (`CUDA C++` + `Triton 3.x` CPU AOT): RMSNorm **`1.79×`** (`5.3 s`), SwiGLU **`1.24×`** (`14.7 s`), Tiled GEMM **`1.67×`** (`26.4 s`), Triton Softmax **`2.13×`** (`26.4 s`) + anti-cheat negative control (`3.5 s`) · 2-stage concrete + `sampled_cta` symbolic grading · Hosted `allowlist` → air-gapped `no-network` `tsim-cli` parity |
| **[00: Correctness, Safety & Timing Fidelity](00-correctness-and-timing-fidelity/WRITEUP.md)** | Does TSim compute bit-exact outputs, catch races/OOB like hardware sanitizers, fail closed, and track silicon timing? | **504** dual-verified B200 workloads (**578/578** mutated refs rejected) · **32/32** bit-exact Blackwell 256-bit/TMEM & FlashAttention fwd/bwd · race verdicts match `compute-sanitizer` on 19 H100 launches · **0.000%** cycle variance · held-out H100 FlashAttention **ρ = 1.0**, top-3 recall **100%** · 357 single-variable silicon probes · **964** real-world kernels across 8 DSLs · **89/89** curated kernels in **2.09 s** on an 8-core laptop CPU |
| **[01: 3-Chip Inference Optimization](01-inference-optimization/WRITEUP.md)** | Can TSim's timing and stall diagnostics select faster kernels on CPU that hold up on H200, B200, and B300 silicon? | **57/57** locked kernels numerically verified on physical silicon · calibrated MAE **4.01% / 2.57% / 2.30%**, **0/133** `>10%` inversions (within-task **ρ = 0.94–1.00**) · 3-launch kernel-sum speedup **24.6× / 15.4× / 16.1×** (serial span **3.94× / 8.55× / 2.91×**) · Qwen3.5-27B vLLM decode **1.46%** mean error · extended to **Qwen3.8-27B** E2E serving (**`+7.60%`** vLLM / **`+7.34%`** SGLang on H200), `4096³` B200 `tcgen05`, causal critical-path/DWARF, & multi-grid PDL |
| **[02: RL Policy Transfer (Inkling 2 Mini)](02-rl-env-inkling2-study/WRITEUP.md)** | Do CUDA kernel policies trained purely on CPU virtual H200 rewards transfer to physical H200 without reward hacking? | Preflight **ρ = 0.9939** (`0/404` inversions) · held-out physical H200 `pass@1` lifted from **26/56 (46.4%) → 42/56 (75.0%)** · Top-50 on-policy replay: **50/50** correct, **0/50** ghost speedups, latency **ρ = 0.9854** (up to **137.3×** physical speedup) · **0** CUDA crashes vs. `3` IMA crashes & `201` infra errors on physical GPU |
| **[03: 4096³ Blackwell B200 & Harbor Template](03-blackwell-4096-and-harbor/WRITEUP.md)** | Does TSim track production `1–11 ms` `4096³` Blackwell `tcgen05` GEMMs and drop cleanly into `gpus = 0` Harbor RL tasks? | **39/39** physical B200 `4096³` `tcgen05` GEMMs (`FP16`/`FP8`/`NVFP4`, `0.16–11.44 ms`, **0** fitted params) · full FP16 `tc-32-2-4-async` **`-8.23% / -8.42%`** in **`1.35 s`** CPU · MAE **9.11–12.24%**, **τ_b = 0.824–0.954**, **0.0%** top-1 regret across all 3 precisions |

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
python3 harbor-tsim-template/run_all_tasks.py --offline-selftest
```

### 2. Live on TSim's CPU simulator (free API key, $0 GPU)

```sh
pip install https://sim.theoric.com/sdk/tsim_client-0.1.0-py3-none-any.whl
export TSIM_API_KEY="tsim_live_..."   # https://sim.theoric.com/keys

# Run all 4 gpus=0 Harbor RL sample tasks + anti-cheat negative control on virtual B200 (~75 s)
python3 harbor-tsim-template/run_all_tasks.py --target nvidia/b200_sxm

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

- **`harbor-tsim-template/`**: MIT-licensed **4-task `gpus = 0` Harbor RL sample suite** (CUDA C++ & Triton 3.x CPU AOT, each with `task.toml`, CPU `Dockerfile`, baseline + optimized kernels, and 2-stage + `symbolic_verification` grader).
  - [README.md](harbor-tsim-template/README.md) · [`run_all_tasks.py`](harbor-tsim-template/run_all_tasks.py) · [Task 01 (RMSNorm)](harbor-tsim-template/tasks/01-fused-residual-rmsnorm/instruction.md) · [Task 02 (SwiGLU)](harbor-tsim-template/tasks/02-fused-swiglu-mlp/instruction.md) · [Task 03 (Tiled GEMM)](harbor-tsim-template/tasks/03-tiled-gemm-smem/instruction.md) · [Task 04 (Triton Softmax)](harbor-tsim-template/tasks/04-triton-row-softmax/instruction.md)
- **`00-correctness-and-timing-fidelity/`**: bit-exact semantics, sanitizer parity, fail-closed safety, silicon micro-probes, and held-out generalization.
  - [WRITEUP.md](00-correctness-and-timing-fidelity/WRITEUP.md) · [METHODOLOGY.md](00-correctness-and-timing-fidelity/METHODOLOGY.md) · [README.md](00-correctness-and-timing-fidelity/README.md)
  - [`validate_tsim_claims.py`](00-correctness-and-timing-fidelity/validate_tsim_claims.py) · [`modal_validate_claims.py`](00-correctness-and-timing-fidelity/modal_validate_claims.py)
- **`01-inference-optimization/`**: zero-GPU stall-guided kernel search, 3-chip H200/B200/B300 CUPTI verification, and Qwen3.5-27B serving replay.
  - [WRITEUP.md](01-inference-optimization/WRITEUP.md) · [METHODOLOGY.md](01-inference-optimization/METHODOLOGY.md) · [README.md](01-inference-optimization/README.md)
  - [`modal_verify.py`](01-inference-optimization/modal_verify.py) · [`modal_compare.py`](01-inference-optimization/modal_compare.py)
- **`02-rl-env-inkling2-study/`**: training a 26B MoE CUDA kernel generator purely on virtual H200 rewards, auditing transfer on physical H200, and deploying `gpus = 0` Harbor RL environments.
  - [WRITEUP.md](02-rl-env-inkling2-study/WRITEUP.md) · [README.md](02-rl-env-inkling2-study/README.md) · [Physical H200 tables](02-rl-env-inkling2-study/results/physical_h200/README.md)
- **`03-blackwell-4096-and-harbor/`**: production `4096³` (`0.16–11.44 ms`) NVIDIA B200 `tcgen05` calibration across `FP16`, `FP8`, and `NVFP4`.
  - [WRITEUP.md](03-blackwell-4096-and-harbor/WRITEUP.md) · [METHODOLOGY.md](03-blackwell-4096-and-harbor/METHODOLOGY.md) · [README.md](03-blackwell-4096-and-harbor/README.md) · [`check_archive.py`](03-blackwell-4096-and-harbor/check_archive.py)
- **[PROVENANCE.md](PROVENANCE.md)** and **[SHA256SUMS](SHA256SUMS)**: cryptographic receipt mapping, redaction scope, and third-party license notices.

---

## Run a blind check on your own kernels

Want to validate TSim on your own production shapes (including `1–11 ms` prefill/GEMM kernels) or port existing GPU RL environments to `gpus = 0` CPU containers for **Hopper, Blackwell (B200/B300), or AMD**? Run [`harbor-tsim-template/run_all_tasks.py`](harbor-tsim-template/run_all_tasks.py) or [`modal_compare.py`](01-inference-optimization/modal_compare.py) directly, or reach out at [sim.theoric.com](https://sim.theoric.com/).
