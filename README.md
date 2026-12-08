# TSim Case Studies

Reproducible evidence for what **[TSim](https://sim.theoric.com/)**, a deterministic CPU simulator of NVIDIA **H100, H200, B200, and B300** GPUs, gets right, where it stops, and what it is useful for. Each claim comes with code you can run, an archived SHA-256 receipt, or a one-command check on physical Modal GPUs.

[TSim](https://sim.theoric.com/) · [API keys](https://sim.theoric.com/keys) · [Playground](https://sim.theoric.com/playground) · [Provenance](PROVENANCE.md)

---

## Results at a glance

| Study | What it shows | Key verified numbers |
| :--- | :--- | :--- |
| **[00: Correctness, Safety & Timing Fidelity](00-correctness-and-timing-fidelity/WRITEUP.md)** | Whether TSim computes the right answer, catches races and OOB like hardware sanitizers do, refuses rather than guesses, and times kernels the way the silicon does | **32/32** bit-exact vs. physical B200/B300 (incl. `tcgen05` + FlashAttention fwd/bwd) · race verdicts match `compute-sanitizer` on 19 H100 launches · **0.000%** cycle variance · held-out H100 FlashAttention **ρ = 1.0**, top-3 recall 100% · 357 silicon microarch probes · **964** real-world kernels across 8 DSLs · **89/89** in **2.09 s** on a laptop CPU · known gaps listed |
| **[01: Inference Optimization](01-inference-optimization/WRITEUP.md)** | Whether TSim's timing and stall profile, used alone, can pick faster kernels that hold up on real GPUs | **57/57** preregistered kernels correct on H200/B200/B300 · calibrated MAE **4.01% / 2.57% / 2.30%**, **0/133** >10% inversions · 3-launch span **3.94× / 8.55× / 2.91×** (kernel-sum **24.6× / 15.4× / 16.1×**) · Qwen3.5-27B decode **1.46%** mean error |
| **[02: Inkling 2 Mini RL Environment](02-rl-env-inkling2-study/WRITEUP.md)** | Whether TSim can replace a physical GPU as an RL reward environment | Preflight **ρ = 0.9939** (30/30 paired timings vs. physical H200) · virtual checkpoint **42/56** held-out physical tasks · Top-50 replay **50/50** correct, **0/50** ghost speedups · clean matched-update rerun pending ([STATUS](02-rl-env-inkling2-study/STATUS.md)) |

---

## Validate the claims yourself

### Offline: no accounts, about 5 seconds

```sh
shasum -a 256 -c SHA256SUMS
python 00-correctness-and-timing-fidelity/check_archive.py
python 00-correctness-and-timing-fidelity/validate_tsim_claims.py --mock-selftest --all-targets
python 01-inference-optimization/check_archive.py
```

### Live on TSim's CPU simulator: free API key, $0 GPU

```sh
export TSIM_API_KEY="tsim_live_..."   # https://sim.theoric.com/keys

# 8 correctness, safety, and determinism checks on H200, B200, and B300
python 00-correctness-and-timing-fidelity/validate_tsim_claims.py --all-targets
```

### Head-to-head on physical Modal GPUs: about $0.01 per chip

```sh
python -m pip install -r 01-inference-optimization/requirements-modal.txt
modal setup

# Same CUBINs on TSim and silicon: compute-sanitizer parity + 4-regime 32 ns CUPTI timing ladder
modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip h200

# Re-measure all 57 locked study kernels on H200, B200, and B300 (~$0.012 total)
modal run 01-inference-optimization/modal_verify.py --chip all

# Try your own CUDA kernel on TSim and a real GPU side by side
modal run 01-inference-optimization/modal_compare.py --chip b200 \
  --cu 01-inference-optimization/examples/custom_rmsnorm.cu \
  --spec 01-inference-optimization/examples/custom_rmsnorm.spec.json
```

Every Modal script accepts `--dry-run` (shows the plan, spends $0) and `--tsim-only` (runs only the CPU side, no Modal account needed).

---

## Repository guide

- **`00-correctness-and-timing-fidelity/`**: functional, safety, determinism, and timing-fidelity evidence.
  - [WRITEUP.md](00-correctness-and-timing-fidelity/WRITEUP.md): results and known limitations
  - [METHODOLOGY.md](00-correctness-and-timing-fidelity/METHODOLOGY.md): equivalence, sanitizer, and CUPTI protocols plus the calibration ledger
  - [README.md](00-correctness-and-timing-fidelity/README.md): commands for the three tiers
  - [`validate_tsim_claims.py`](00-correctness-and-timing-fidelity/validate_tsim_claims.py): live CPU claims harness (stdlib only, with offline self-test)
  - [`modal_validate_claims.py`](00-correctness-and-timing-fidelity/modal_validate_claims.py): TSim vs. Modal GPU sanitizer and timing head-to-head
- **`01-inference-optimization/`**: stall-guided optimization and 3-chip silicon parity.
  - [WRITEUP.md](01-inference-optimization/WRITEUP.md), [METHODOLOGY.md](01-inference-optimization/METHODOLOGY.md), [README.md](01-inference-optimization/README.md)
  - [`modal_verify.py`](01-inference-optimization/modal_verify.py), [`modal_compare.py`](01-inference-optimization/modal_compare.py)
- **`02-rl-env-inkling2-study/`**: TSim virtual H200 vs. Modal physical H200 as an RL environment.
  - [WRITEUP.md](02-rl-env-inkling2-study/WRITEUP.md), [spec.md](02-rl-env-inkling2-study/spec.md), [STATUS.md](02-rl-env-inkling2-study/STATUS.md), [README.md](02-rl-env-inkling2-study/README.md)
- **[PROVENANCE.md](PROVENANCE.md)** and **[SHA256SUMS](SHA256SUMS)**: source revisions, sanitization maps, and license notices.
