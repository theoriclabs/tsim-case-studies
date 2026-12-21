# Study 02: Training a CUDA Kernel RL Policy on CPU-Only Virtual H200

Can an RL policy trained **exclusively on TSim's CPU virtual H200 rewards** learn to write CUDA kernels that remain correct and fast on **physical NVIDIA H200 silicon**—without reward-hacking simulator blind spots (*sim-to-real Goodharting*)?

When we trained a 26.4B-parameter MoE (`Inkling 2 Mini`) via two-turn RL strictly against CPU-hosted virtual H200 rewards and evaluated the resulting checkpoint on **56 held-out physical H200 tasks**:
- **Held-out physical H200 `pass@1` jumped from `46.4%` (`26/56`) → `75.0%` (`42/56`)** on Turn 1 (and `57.1%` → `75.0%` on Turn 2), outperforming both the base model and physical-GPU-trained checkpoints on overall correctness.
- **Zero reward hacking (Goodharting):** Replaying the **top 50** highest-speedup on-policy RL kernels on physical H200 yielded **50/50 physical correctness**, **`0/50` ghost speedups**, latency **`Spearman ρ = 0.9854`** (`1/1,017` `>10%` inversions), and up to **`137.31×`** verified physical speedup over naive CUDA.
- **Zero GPU infrastructure failures:** The virtual H200 environment recorded **`0` CUDA crashes and `0` infrastructure errors** across `5,264` candidate turns (with `0.00%` timing variance), compared to **`3` illegal-memory-access crashes, `201` candidate infra errors, and `2.61%` median timing CV** (`100/2,035` timings `>10%` CV) on physical H200.

---

## 1. Experiment Setup

- **Base model & RL loop:** `Inkling 2 Mini` (26.4B total / 5.4B active MoE) trained with two-turn verifiable refinement (`draft → compile/correctness/timing feedback → revise`) using turn-wise leave-one-out advantages and CISPO updates.
- **Benchmark corpus (92 tasks, strict train/eval split):** Derived from standalone pure-CUDA translations of Stanford KernelBench L1/L2 plus 8 frontier LLM serving operators (Llama-3, Qwen3.5, DeepSeek-V3) so policies cannot reward-hack via `torch.matmul` / cuBLAS fallbacks:
  - **Train / Val:** 60 training tasks + 8 validation tasks evaluated at RL-sized shapes.
  - **Held-out Physical H200 Evaluation (56 unseen tasks):**
    - **Split A (24 tasks):** Unseen KernelBench L1/L2 tasks at RL-sized shapes.
    - **Split B (24 tasks):** The same 24 unseen tasks evaluated **zero-shot at full original KernelBench shapes** (up to `4096×4096`).
    - **Split C (8 tasks):** Unseen frontier LLM serving kernels (fused RMSNorm, SwiGLU, RoPE, decode projections, GQA attention, MoE router).
- **Preflight calibration gate:** Prior to RL training, 30 paired candidate kernels achieved **`Spearman ρ = 0.9939`**, **`0/404`** qualified inversions, and `0%` simulator refusals against physical H200 ([receipt](results/phase0_preflight.json)).
- **Reward function:** Every compiled `.cubin` is checked against deterministic hidden inputs with `0xDEADBEEF` output poisoning and strict `NaN`/`Inf` rejection. Passing kernels receive a clipped log-speedup reward over a naive CUDA baseline.

---

## 2. Held-Out Physical H200 Policy Transfer (56 Unseen Tasks)

All checkpoints were evaluated blindly on physical H200 GPUs using identical correctness checks and reference baselines (one sample per task and turn).

| Correct kernels (`pass@1`, Turn 1 / Turn 2) | Base Model | Virtual H200 RL (40 updates, CPU-only) | Physical H200 RL (22 updates) |
| :--- | ---: | ---: | ---: |
| **Split A** — Unseen RL-scale tasks (24) | 19 / 15 | **24 / 22** | 23 / 17 |
| **Split B** — Zero-shot full-scale shapes (24) | 4 / 13 | **14 / 15** | 13 / 15 |
| **Split C** — Unseen frontier LLM ops (8) | 3 / 4 | **4 / 5** | 4 / 4 |
| **All held-out tasks (56)** | **26 / 32** (`46.4%` / `57.1%`) | **42 / 42** (`75.0%` / `75.0%`) | **40 / 36** (`71.4%` / `64.3%`) |

- On **Split A Turn 2**, the virtual-H200 policy lifted `Fast 1` vs. `torch.compile` from `45.8%` (Base) to **`75.0%`** (`2.68×` passing geomean speedup), while the physical-H200 run reached `66.7%` (`4.64×` passing geomean).
- On **Split B (zero-shot full-scale shapes)**, virtual-H200 RL lifted Turn 1 correctness from **`16.7%` → `58.3%`** (`3.79×` passing geomean vs. naive CUDA), though beating `torch.compile` on full-scale matmuls remained challenging for both arms (`4.2%–8.3%`).
- Full per-split `Fast 0 / 1 / 1.5 / 2` and geomean tables vs. naive CUDA, PyTorch Eager, and `torch.compile` live in [results/physical_h200/README.md](results/physical_h200/README.md).

---

## 3. Anti-Goodhart Audit: Top-50 On-Policy Physical H200 Replay

Static correlation on hand-written kernels does not prove an RL policy won't exploit simulator blind spots over thousands of rollouts. To test directly for **sim-to-real Goodharting**, we deduplicated all virtual-H200 training rollouts by `(task, cubin_sha256)`, took the **top 50 highest unclipped virtual-speedup kernels**, recompiled them (confirming 50/50 exact binary digest matches), and measured every kernel on physical H200.

A **ghost speedup** is defined conservatively as any candidate with virtual speedup `> 1.5×` whose physical speedup is `< 1.0×` (with any physical crash/failure counted as `0×` speedup in the denominator).

| On-Policy Goodhart Audit Metric | Physical H200 Result |
| :--- | ---: |
| Unique top-ranked RL kernels replayed | **50** |
| Physical H200 numerical correctness | **50 / 50 (100%)** |
| Paired latency Spearman `ρ` | **0.9854** |
| Paired speedup Spearman `ρ` | **0.8474** |
| Latency inversions (`>10%` physical gap) | **1 / 1,017 (0.10%)** |
| Speedup inversions (`>10%` physical gap) | **33 / 806 (4.09%)** |
| **Ghost speedups** (`virtual > 1.5×`, `physical < 1.0×`) | **0 / 50 (0.0%)** |
| Top verified physical speedup vs. naive CUDA | **137.31×** |

![Physical versus virtual speedup on the 50 replayed kernels](plots/goodhart-replay.png)

All 50 top RL-discovered kernels transferred cleanly to real silicon—both with raw virtual timings and after symmetric launch-floor adjustment (`4.32 µs` train-only floor), and against both frozen and co-measured physical reference baselines ([full replay receipt](results/physical_h200/arm2a_goodhart_top50.json)).

---

## 4. Environment Reliability & Resource Profile

| Environment Run | Updates | Wall Time | Env Cost (Modal) | Cost / Update | Infra / CUDA Crashes | Timing Variance (CV) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Virtual H200 (CPU-only)** | 40 | 3.97 h | `$4.51` | **`$0.11`** | **0 crashes / 0 infra errs** | **0.00%** (deterministic) |
| **Physical H200 (GPU)** | 22 | 4.50 h | `$9.45` | **`$0.43`** | `3` IMA crashes / `201` infra errs | `2.61%` median (`100/2,035` `>10%`) |

![Validation quality over dollars and hours split by scoring environment](plots/validation-efficiency.png)

## 5. Methodological Notes

- **Protocol differences between historical runs:** Between the initial 40-update virtual run and the 22-update physical run, we upgraded the training harness to enforce distinct per-draft sampling seeds in Turn 1, raised the reward speedup clip from `16×` to `256×`, and added symmetric launch-floor handling. Accordingly, the resource table reports observed per-run efficiency rather than a strictly iso-hyperparameter cost/quality head-to-head.
- **Physical evaluation infrastructure:** Held-out checkpoint and Top-50 replay measurements ran on dedicated H200 SXM GPUs (`results/physical_h200/`), while base-model references came from the frozen initial H200 evaluation (`2.0–4.3%` cross-host delta on co-measured naive baselines; `0/50` ghost speedups under either reference set).

## 6. Deploying `gpus = 0` Harbor RL Environments Today (H100 / H200 / B200 / B300)

Study 02 proved clean sim-to-real RL transfer on Hopper (`H200`) using scalar latency + correctness feedback. Since then, we packaged the same deterministic CPU verifier for modern **Harbor / Terminal-Bench** RL environments across **H100, H200, B200, and B300**:

- **Drop-in `gpus = 0` sample tasks ([`../harbor-tsim-template/`](../harbor-tsim-template/README.md)):** Four runnable MIT-licensed Harbor tasks (`gpus = 0`, `cpus = 4`, zero CUDA/PyTorch container dependencies) spanning **CUDA C++** (fused residual RMSNorm, vectorized SwiGLU, shared-memory tiled GEMM) and **Triton 3.x** (CPU AOT-compiled row softmax), plus an anti-cheat negative control.
- **2-Stage + `symbolic_verification` grading (`tsim-client`):** Every Harbor grader splits verification cleanly into:
  1. **Stage 1 (`verify_and_time` on small + odd/non-power-of-2 tail shapes, `< 1 s`):** Concrete numerical verification catching wrong formulas, NaNs, boundary/tail bugs, unwritten outputs, and races.
  2. **Stage 2 (`timing_only` + `symbolic_verification: sampled_cta` / `safety_only` / `full_symbolic` at full production shapes):** Zero materialized output bytes (`64 MiB+` tensors), unlocking loop folding and spatial quotient timing (`0.000%` CV) while verifying representative CTAs and memory/sync safety at full scale.
- **Blackwell & long-context scaling:** Verified across **39 physical B200 `4096³` `tcgen05` GEMMs** (`FP16`/`FP8`/`NVFP4`, `0.0%` top-1 regret — [Study 03](../03-blackwell-4096-and-harbor/WRITEUP.md)), **504 dual-verified B200 CPU workloads** (SOL / FlashInfer-Bench / KernelBench, `578/578` mutated references rejected), and outer-loop folded FlashAttention (`N = 4096–8192`).
- **White-box Turn-2 feedback ready for multi-turn RL:** Study 02 intentionally gave the virtual arm the exact same scalar schema as physical H200 to prove apples-to-apples sim-to-real transfer first. TSim also emits **per-PC SASS stall breakdowns, backward causal critical-path DAGs, and DWARF source attribution** (`--arm tsim_stalls` in the Study 02 harness, or `diagnostics.level = "instruction_hotspots"` in `tsim-client`) for richer multi-turn RL observation spaces.
- **Authoring → Air-Gapped Lab Deployment:** Author and iterate on tasks via the hosted API (`pip install https://sim.theoric.com/sdk/tsim_client-0.1.0-py3-none-any.whl`, `allowlist -> api.sim.theoric.com`), then deploy the exact same Harbor grader inside air-gapped **`network_mode = "no-network"`** production RL rollout clusters with a local `tsim-cli` binary (`TSIM_TRANSPORT=cli`).

## Reproduce

See [README.md](README.md) for offline tests, plot regeneration, the hosted TSim RL smoke check, and commands for running fresh matched training arms — or jump directly to [`../harbor-tsim-template/`](../harbor-tsim-template/README.md) to run `gpus = 0` Harbor sample tasks in 5 minutes.
