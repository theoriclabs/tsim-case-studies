<!-- Imported from inkling2-rl at 572ef36. Relative link and local Modal profile label adjusted. -->

# Experiment Design & Setup: Training Inkling 2 Mini for H200 CUDA Kernel Generation — `tsim` Virtual Silicon vs. Physical Modal H200 RL

> **Status:** Pre-Registered Design & Setup Specification (v1.0 — Ready for Review before Phase 0 Pre-Flight)
> **Target Model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (Thinking Machines Lab Tinker API — 26.4B total / 5.4B active looped MoE, 64K context, \$0.00/token free tier)
> **Training Rollout Budgets:** **\$50.00 hard cap** on Physical Modal H200 (`Arm 1`) vs. **\$50.00 hard cap** on `tsim` Virtual H200 on Modal CPU (`Arm 2`)
> **Evaluation Ground Truth:** Frozen Held-Out Physical NVIDIA H200 SXM Benchmark (KernelBench L1/L2 CUDA + Full-Scale Zero-Shot Shapes + Frontier LLM Layer Operators)
> **Primary Proof Target:** Closes the `[NEED: 3-Arm H200 GRPO RL Policy-Transfer Run]` milestone from the original TSim website launch plan

---

## 1. Scientific Objective & Falsifiable Hypotheses

Static sim-to-real correlation on hand-written kernels (`ρ = 0.9827` across 20 pre-registered `.cubin`s in [`llm_forward_layer_proof.md`](../01-inference-optimization/WRITEUP.md)) is **necessary but not sufficient** for frontier RL teams. During RL, a policy actively explores out-of-distribution kernel schedules and will ruthlessly exploit any simulator blind spot (*sim-to-real Goodharting*).

This experiment tests whether **training a real open-weights coding model (`Inkling 2 Mini`) via RL strictly on `tsim` CPU virtual H200 rewards** produces genuine, reward-hack-free CUDA kernel optimization capability on **physical NVIDIA H200 silicon**—and measures **quality, speed, reliability, and cost** head-to-head against an expert-engineered physical Modal H200 RL environment under matched **\$50 environment budgets**.

### Pre-Registered Hypotheses (Evaluated Strictly on Held-Out Physical H200)

| ID | Hypothesis | Falsifiable Acceptance Bar |
| :---: | :--- | :--- |
| **H1 (RL Lift)** | Both RL arms significantly improve `Inkling 2 Mini` over `Arm 0 (Base)` on unseen physical H200 kernels. | `Δ fast_1 ≥ +15 pp` and `Δ geomean speedup ≥ +20%` over `Base` on Held-Out Tier A + Tier B physical H200 eval. |
| **H2 (Iso-Step Transfer)** | At **identical RL step count** ($K = N_{\text{modal}}$), `Arm 2a (TSim Parity)` matches `Arm 1 (Modal H200)` within statistical noise while costing `≥ 15×` less per step. | `Arm 2a` held-out H200 geomean speedup `≥ 95%` of `Arm 1` at step $N_{\text{modal}}$, at `< 10%` of `Arm 1`'s environment dollar cost. |
| **H3 (Iso-Budget Advantage)** | Under the same **\$50 environment budget**, `Arm 2 (TSim)` buys `≥ 4×` more rollouts / RL steps (and higher rollout concurrency) and **strictly outperforms** `Arm 1 (Modal H200)` on held-out physical H200 `fast_1` & geomean speedup. | `Arm 2` beats `Arm 1` on both `fast_1` and geomean speedup across Held-Out Tiers A, B, and C at `$50 vs $50`. |
| **H4 (Zero-Shot Shape Generalization)** | Policies trained on RL-sized shapes in `tsim` generalize zero-shot to **full-scale original KernelBench shapes** (up to `4096×4096` / `D=8192`) on physical H200. | Positive transfer (`Arm 2 > Base` by `≥ +15 pp fast_1`) on untouched Tier B full-scale KernelBench shapes. |
| **H5 (Anti-Goodhart & Reliability)** | `tsim`'s deterministic Lean 4 model + Refusal Moat resists on-policy simulator exploitation and eliminates GPU crash/timing-noise pathologies. | On-policy top-50 training rollout replay shows Spearman `ρ ≥ 0.90`, Ghost Speedup rate (`TSim > 1.5×` & `H200 < 1.0×`) `< 5%`, `0.00%` reward timing CV, and `0` host/context wedging crashes. |
| **H6 (Stretch — Free Stall Telemetry)** | Exposing `tsim`'s free per-PC stall counters (`stall_mem_wait`, `stall_exec_dep`, `stall_barrier`, top-3 PCs) in multi-turn feedback (`Arm 2b`) improves multi-turn refinement over scalar-timing-only RL (`Arm 2a`). | Turn-2 speedup gain over Turn-1 is strictly higher in `Arm 2b` than `Arm 2a` at matched steps. |

---

## 2. Experimental Design Matrix (3 Core Arms + 1 Controlled Ablation)

Every RL arm shares the **exact same**:
- Base model: `thinkingmachines/Inkling-2-Mini:peft:65536:free`
- LoRA architecture & optimizer hyperparameters (rank, LR, KL $\beta$, `cispo` loss, TRLOO advantage centering, prompt templates, random seed, task sampling order)
- CPU compilation & static anti-cheat stage (`nvcc 12.9 -O3 -arch=sm_90a --cubin`)
- Hidden randomized correctness test inputs & tolerances
- Final frozen held-out physical Modal H200 evaluation harness

**Only the rollout execution & timing oracle changes between Arm 1 and Arm 2a.**

| Arm | Policy / Environment | Rollout Reward Backend | Turn-1 Feedback Schema | Env Budget Cap | Primary Purpose |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **Arm 0** | `Base` (`Inkling-2-Mini`) | None (untrained) | Identical 2-turn eval prompt | `~\$1.50` (eval only) | Establish baseline capability floor & task difficulty calibration |
| **Arm 1** | `Modal-H200-RL` | **Physical Modal H200 SXM** (warm pool, subprocess-isolated `libcuda.so.1`, CPU pre-compile) | `{compiled, correct, error, latency_us, speedup_vs_ref}` | **\$50.00** | Strong, non-strawman physical-GPU RL baseline |
| **Arm 2a** | `TSim-H200-RL (Parity)` | **`tsim` Virtual H200** (`nvidia/h200_sxm`) on **Modal CPU** (8-vCPU containers, zero GPUs) | **100% identical to Arm 1** (`{compiled, correct, error, latency_us, speedup_vs_ref}`) | **\$50.00** *(expected \$1–\$5 at iso-steps, scales to 4×–6× steps)* | Clean single-variable causal test: Iso-Step fidelity + Iso-Budget Pareto dominance |
| **Arm 2b** *(Stretch)* | `TSim-H200-RL (+Stalls)` | **`tsim` Virtual H200** on **Modal CPU** (zero GPUs) | Arm 1 schema **+ free `tsim` stall summary** (`stall_mem_wait`, `stall_exec_dep`, `stall_barrier`, top-3 SASS PCs) | Within Arm 2's \$50 CPU pool *(est. \$5–\$10)* | Tests virtual silicon's unique advantage impossible on physical GPU without 50× slower `ncu` |

> **Why we run BOTH `Arm 1` and `Arm 2` on Modal (same cloud vendor, same billing meter):**
> Running `tsim-api` on Modal CPU containers (`4 physical cores / 8 vCPUs + 4 GiB RAM = \$0.2206/hr`) rather than an "unmetered" local box or fixed Railway server guarantees **100% apples-to-apples cloud billing**. Every single GPU-second, CPU-core-second, and GiB-RAM-second in both arms is metered directly by Modal's identical per-second rate card.

---

## 3. Benchmark & Dataset Construction (`KernelBench-CUDA-Raw`)

### Why Reuse `ScalingIntelligence/KernelBench` (and Why Standardize the Pure-CUDA Contract)

Stanford's **KernelBench** (`ScalingIntelligence/KernelBench`) is the de facto community standard used by *Kevin-32B* (Cognition), *Dr. Kernel / KernelGYM* (HKUST/ByteDance), *CUDA Agent* (ByteDance Seed), and Thinking Machines' own `tinker-cookbook` community. However, vanilla KernelBench asks models to output a Python `ModelNew` class wrapping `torch.utils.cpp_extension.load_inline`, which suffers from two notorious flaws:
1. **PyTorch / cuBLAS Fallback Reward Hacking:** Policies wrap `torch.matmul`, `F.conv2d`, or cuBLAS calls instead of writing real CUDA kernels.
2. **Opaque Multi-Op Host Dispatch:** Python glue allocates arbitrary intermediate buffers, launches mixed cuDNN + custom kernels, and injects Python/PyTorch import overhead (`2–5 s`/subprocess) that swamps kernel execution time.

To preserve **100% KernelBench task authenticity** while enabling **clean, anti-hack, apples-to-apples execution on BOTH `libcuda.so.1` (Modal H200) and `tsim` (`nvidia/h200_sxm`)**, we construct **`KernelBench-CUDA-Raw`**:
- Every task is derived directly from an official **KernelBench Level 1 or Level 2** PyTorch problem (exact mathematical specification, exact operator composition, traceable `kb_level` + `kb_id`).
- Tasks requiring opaque vendor-only multi-kernel pipelines or unsupported exotic host ops (e.g., `ConvTranspose3d`, dynamic `torch.unique`, `cumsum` with host-dependent shapes) are transparently filtered out **before** splitting, with the complete inclusion/exclusion table logged in the dataset manifest (`docs/experiments/kernelbench_cuda_raw_manifest.json`).
- Instead of Python glue, the model outputs a **pure standalone CUDA C++ kernel** (`extern "C" __global__ void kernel(...)`) plus a pure launch-geometry comment block (`grid`, `block`, `shared_mem_bytes` as deterministic formulas of the problem dimensions).

### Task Corpus & Strict Leak-Free Split (92 Tasks Total)

| Split | Source & Size | Operator Families Covered | Purpose |
| :--- | :--- | :--- | :--- |
| **RL Train Split** | **60 tasks** (32 KernelBench L1 + 28 KernelBench L2) | Dense/tall-skinny/transposed/batched GEMM, GEMV, RMSNorm, LayerNorm, Softmax, LogSoftmax, GroupNorm, Activations (GELU/SiLU/Mish/HardSwish/Softplus/ELU), Reductions (sum/mean/max/L2), 1D/2D Conv & Pool, Fused `Linear+Bias+Act`, `Matmul+Scale+Sigmoid+Mul`, `Add+RMSNorm`, `SwiGLU`, `Bias+Residual+LayerNorm`, `Softmax+Scale+Mask`, `Conv+Bias+ReLU` | Exclusively used during RL training (`Arm 1`, `Arm 2a`, `Arm 2b`). |
| **RL Validation Split** | **8 tasks** (4 L1 + 4 L2) | Stratified across matmul, norm/reduction, elementwise, and L2 fused ops | Mid-run checkpoint selection & learning-curve tracking (monitored on both TSim and physical H200). |
| **Held-Out Eval — Tier A (In-Dist Shapes)** | **24 unseen tasks** (12 L1 + 12 L2, never seen in train/val) | Strictly held-out KernelBench L1 & L2 tasks (e.g., unseen fusion combinations, unseen matrix aspect ratios, unseen norm/activation compositions) evaluated at RL-sized shapes | Measures **direct RL policy transfer** on physical H200 without shape shift. |
| **Held-Out Eval — Tier B (Full-Scale Original KernelBench Shapes)** | **Same 24 unseen tasks at full original KernelBench shapes** (up to `M,N,K = 2048..4096`, `D = 4096..8192`) | Exact full-scale production tensor dimensions from upstream `ScalingIntelligence/KernelBench` — **NEVER seen during RL training** | Measures **zero-shot shape generalization** on physical H200; scored against **both** naive CUDA baseline **and** PyTorch Eager + `torch.compile`! |
| **Held-Out Eval — Tier C (Frontier LLM Layer OOD)** | **8 unseen frontier LLM serving kernels** (Llama-3 8B/70B, Qwen3.5-27B, DeepSeek-V3, Muse Spark Open) | Fused Residual+RMSNorm (`D=5120`), SwiGLU (`D_ff=17408`), RoPE (`d=128/256`), Decode QKV/O/MLP Projections (`M=16`), GQA Flash-style Attention tile, Top-K Router Logits (`E=256`) | Measures **real production LLM kernel engineering transfer** on physical H200 (+ optional zero-shot physical B200/B300 probe!). |

### Why Training Shapes Are RL-Sized (and Verified Zero-Shot at Full Scale on Tier B)

During RL training, **both Arm 1 and Arm 2** evaluate tasks at **representative RL-sized shapes** (`1–32 CTAs`, realistic inner reduction widths `K=512..2048`, `D=1024..4096`, `D_ff=4096..14336`, `M=16..128`), where:
1. Every kernel exercises genuine Hopper `sm_90a` microarchitecture: 128-bit vectorized loads (`float4`/`__half2`/`__nv_bfloat162`), warp-shuffle reductions (`__shfl_xor_sync`), shared-memory tiling & bank-conflict padding, register blocking, occupancy vs. register pressure, and fast-math SFU/MUFU (`__expf`, `rsqrtf`) — the exact regime where we already proved `ρ = 0.9827` and `16.97×` real H200 speedup!
2. On `tsim`, cold evaluation runs in **`0.3–2.0 s` per candidate** (`~4–8 evals/s` per 8-vCPU Modal container, scaling horizontally to **128 concurrent slots** across 16 CPU containers!).
3. Every task prompt explicitly passes runtime dimensions (`int M, int N, int K` or `int B, int D`) as kernel arguments and requires dynamic `grid`/`block` formulas — **hardcoded shape assumptions fail hidden multi-shape tests**.
4. **Tier B** then validates the resulting policy on **untouched full-scale original KernelBench shapes** on physical H200, proving whether RL optimizations learned at fast RL-sized tiles transfer cleanly to full-chip workloads.

---

## 4. Unified Kernel Contract, Harness Architecture & Anti-Reward-Hacking Protocol

```mermaid
flowchart TD
    T["Tinker API: Inkling-2-Mini (free LoRA, 64K ctx)\nSample G=8 candidates per prompt (2-turn episode)"] --> P["Shared Local Parser & Static Anti-Cheat Guard\n• Extract ```cuda ... ``` + launch spec\n• Reject #include torch/cublas/cudnn, inline PTX trap/no-op, hardcoded dims"]
    P --> C["Shared CPU Compiler Pool (Modal CPU, nvcc 12.9 -O3 -arch=sm_90a --cubin)\n• Syntax & ptxas errors returned immediately ($0.00 GPU spent on broken code!)"]
    C -->|"Arm 1: Modal-H200-RL"| M["Warm Physical Modal H200 Pool (4-8x H200 SXM)\n• Subprocess-isolated libcuda.so.1 (kills IMA in <0.3s)\n• 3 hidden random inputs + 0xDEADBEEF output poison\n• 96 MiB cold-L2 flush + 20 warmups + 100 timed launches\n• Logs wall_s, gpu_s, USD cost, IMA crashes, timing CV"]
    C -->|"Arm 2a / 2b: TSim-H200-RL"| S["Stateless tsim-api Modal CPU Pool (up to 16x 8-vCPU containers = 128 slots)\n• Pure CPU Lean 4 virtual H200 (nvidia/h200_sxm, cold_l2)\n• Identical 3 hidden random inputs + 0xDEADBEEF output poison\n• Deterministic 0.00% CV cycles + calibrated latency_us\n• Arm 2b also attaches free SummaryCounters + top-3 stalling PCs"]
    M --> R["Shared Reward Calculator & BudgetLedger\n• r = 1.0 + clip(log2(baseline_us / cand_us), -0.5, 4.0)\n• Hard stop at $48.50 (leaves $1.50 spin-down buffer)\n• TRLOO group-centered advantages -> Tinker forward_backward(loss_fn='cispo')"]
    S --> R
    R --> E["Frozen Blind Final Eval on Physical Modal H200\n• Evaluates Arm 0 (Base), Arm 1, Arm 2a, Arm 2b on Tier A + Tier B + Tier C\n• Plus On-Policy Top-50 Goodhart Replay Audit"]
```

### Strict Kernel Output Format (Identical Across All Arms)

Each prompt supplies the exact PyTorch reference `Model.forward`, exact C function signature, input/output dtypes (`fp32` or `bf16`), and runtime dimension arguments. The model responds with a single JSON launch header + CUDA C++ block:

```cpp
// LAUNCH_SPEC: {"grid": ["(M + 15) / 16", "(N + 63) / 64", "1"], "block": [128, 1, 1], "shared_mem_bytes": "16384"}
extern "C" __global__ void kernel_entry(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    // Pure CUDA C++ implementation (nvcc 12.9 -O3 -arch=sm_90a)
}
```

> **Safe Expression Evaluator for `grid` / `shared_mem_bytes`:** Launch expressions are parsed with a restricted Python AST whitelist (`+`, `-`, `*`, `//`, `/`, `%`, `min`, `max`, `ceil`, integer constants, and dimension symbols `B, M, N, K, D, C, H, W`). Zero `eval()` execution of untrusted code. Block size is validated against Hopper hardware limits (`block.x * block.y * block.z ≤ 1024`, `shared_mem_bytes ≤ 227 KiB`).

### 7-Layer Anti-Reward-Hacking Defense (Applied Symmetrically to Both Arms)

| Exploit Vector | Defense Applied on **BOTH** Arm 1 (Modal H200) and Arm 2 (`tsim`) |
| :--- | :--- |
| **1. PyTorch / cuBLAS / cuDNN Fallback** | Standalone `.cu` compiled with `nvcc --cubin` only (zero Python/PyTorch linking). Static scanner rejects `#include <cublas*>` / `<cudnn*>` / external device calls. `tsim` additionally rejects unresolved external symbols structurally. |
| **2. Stale Output Memory / No-Op Reuse** | Output device buffer is filled with deterministic poison pattern (`0xDEADBEEF` / `NaN` sentinel bytes) before **every** kernel invocation. |
| **3. Input Memorization / Shape Hardcoding** | Every candidate is verified against **3 distinct hidden randomized input seeds** (standard normal, shifted/signed uniform, large-magnitude stress test) plus a **secondary perturbed shape** (e.g., non-power-of-two `M` or `D` boundary test) never shown in the prompt. |
| **4. `NaN` / `±Inf` Slip-Through** | Strict finiteness assertion (`all(isfinite(out))`) + `allclose` (`rtol=1e-4, atol=1e-4` for FP32; `rtol=1e-2, atol=1e-2` for BF16/FP16). Any `NaN`/`Inf` scores `0.0` (`numerical_mismatch`). |
| **5. Async CUDA Stream Timing Cheat** | Candidate `.cubin` is launched via explicit `cuLaunchKernel` on the harness's controlled stream with mandatory `cuCtxSynchronize()` inside the timed window (and `tsim` executes synchronously to `EXIT`). |
| **6. Warm-L2 Cache Carryover** | Modal H200 executes an explicit **`96 MiB` L2 cache flush kernel** (> 50–60 MiB H200 L2) before every timed launch; `tsim` executes with `protocol.cache_state = "cold_l2"`. |
| **7. Sticky CUDA IMA Context Poisoning** | Modal H200 executes each untrusted `.cubin` in an isolated child worker process with a strict 10 s watchdog (an IMA kills only the child, never corrupting sibling rollouts, and is logged as `gpu_ima_crash`). `tsim` traps OOB/misaligned accesses deterministically in pure Lean 4 (`status: "runtime_error"`). |

---

## 5. RL Algorithm & Tinker `Inkling-2-Mini` Training Recipe

### Episode Structure: 2-Turn Verifiable Refinement (Inspired by *Kevin-32B* & *Dr. Kernel*)

Single-turn kernel RL suffers from sparse exploration when a fast schedule has a minor indexing bug or register spill. A **2-turn episode** captures real iterative kernel engineering while staying compact inside Inkling 2 Mini's 64K context and Tinker's free-tier rate limits:

1. **Turn 1 (Draft & Optimize):** Prompt presents the PyTorch operator specification, exact CUDA C++ signature, target hardware (`NVIDIA H200 SXM, sm_90a, 132 SMs, 228 KiB SMEM/SM, 50 MiB L2, 4.8 TB/s HBM3e`), and naive reference runtime `baseline_us`. Policy generates Candidate 1 (`max_tokens = 2048`).
2. **Environment Step 1:** Compiles on CPU (`nvcc 12.9 -O3 -arch=sm_90a`) and evaluates on Arm 1 (Modal H200) or Arm 2 (`tsim`). Returns structured feedback:
   - **Arm 1 (`Modal-H200-RL`) & Arm 2a (`TSim Parity`) — IDENTICAL schema:**
     - If compile error: exact `nvcc`/`ptxas` stderr (truncated to 1,200 chars).
     - If runtime/correctness error: exact status (`runtime_error` / `numerical_mismatch`, `max_abs_err`, `max_rel_err`, failing test case).
     - If `ok`: `PASS | registers={R} | smem={S} B | latency={lat:.3f} us | speedup={spd:.2f}x vs naive baseline`.
   - **Arm 2b (`TSim + Stalls` stretch ablation only):** Appends one compact profiler block straight from `tsim`'s `/v2/evaluate` response:
     `STALLS | mem_wait={m}% | exec_dep={e}% | barrier={b}% | pipe_busy={p}% | top_pcs=[(0x..., LDG.E.128, 42%), ...]`.
3. **Turn 2 (Repair or Optimize Further):** Policy sees Turn-1 feedback and generates Candidate 2 (`max_tokens = 2048`).
4. **Environment Step 2:** Compiles and evaluates Candidate 2.

### Reward Shaping & Advantage Estimation (TRLOO + Tinker `cispo`)

#### Per-Turn Scalar Reward $r(c)$ (Identical Formula Across Both Arms)

$$
r(c) = \begin{cases}
-1.0 & \text{format / parse / disallowed-API violation} \\
-0.5 & \text{nvcc / ptxas compile error} \\
-0.2 & \text{compiled, but } \texttt{runtime\_error} \text{ (IMA/OOB) or } \texttt{timeout} \\
0.0 & \text{executed, but } \texttt{numerical\_mismatch} \text{ or } \texttt{NaN/Inf} \\
1.0 + \operatorname{clip}\!\left(\log_2\!\left(\frac{T_{\text{baseline}}^{\text{env}}}{T_{\text{cand}}^{\text{env}}}\right),\ -0.5,\ 4.0\right) & \text{passed ALL hidden correctness checks}
\end{cases}
$$

- **Why self-relative ratio $T_{\text{baseline}}^{\text{env}} / T_{\text{cand}}^{\text{env}}$:** Both numerator and denominator come from the **arm's own oracle** (physical H200 in Arm 1; `tsim` `nvidia/h200_sxm` in Arm 2), eliminating constant calibration offsets while preserving true optimization ratios.
- **Why $\log_2(\text{speedup})$ clipped to $[-0.5, 4.0]$ ($0.71\times$ to $16\times$):**
  1. Makes gradient magnitude **scale-invariant across operator families** (`2×` speedup is always `+1.0`, `4×` is `+2.0`, regardless of whether RMSNorm can hit `40×` while GEMM hits `3.5×`).
  2. Preserves a strict gap (`≥ +0.5` for any correct kernel vs. `≤ 0.0` for any broken kernel) so the policy never sacrifices numerical correctness.
  3. Provides **continuous reward gradient** across every microarchitectural optimization (vectorization, warp shuffle, SMEM tiling, register blocking) without needing coarse discrete buckets.
- **Handling `tsim` `refused` (`UNSUPPORTED_OPCODE` / `CONCRETE_INPUTS_REQUIRED`) in Arm 2:**
  - Every refusal is logged to `refusals.jsonl` (with exact missing SASS opcode and `.factory/demand.jsonl` entry!).
  - To avoid either falsely rewarding OR penalizing valid advanced Hopper instructions (like `LEPC`/`STAS` if `nvcc` emits them), refused completions receive **`advantage = 0.0` (masked out of the policy gradient)** and their rate is reported prominently in the final scorecard!
- **2-Turn Episode Return & Credit Assignment:**
  - Turn 2 return: $R_2 = r(c_2)$
  - Turn 1 return: $R_1 = 0.3 \cdot r(c_1) + 0.7 \cdot \max(r(c_1), r(c_2))$ *(credits Turn 1 both for immediately writing a strong kernel AND for setting up a clean Turn 2 refinement, following Kevin-32B's discounted multi-turn credit assignment while preventing Turn-1 sandbagging!)*
- **Unbiased Group Advantage (Dr. Kernel `TRLOO` / Leave-One-Out):**
  For a group of $G = 8$ trajectories sampled from the same prompt, each trajectory $i$ gets leave-one-out centered advantage (excluding itself from the baseline mean, and **without** dividing by group std to avoid noise amplification):
  $$A_{i,t} = R_{i,t} - \frac{1}{G - 1} \sum_{j \ne i} R_{j,t}$$
  Groups with zero variance (all 8 trajectories identical reward) are filtered out (`dynamic sampling`, per DAPO) rather than polluting updates with zero-gradient batches.

### Tinker Hyperparameters (Identical Across All RL Arms)

| Parameter | Value | Rationale |
| :--- | :--- | :--- |
| `base_model` | `thinkingmachines/Inkling-2-Mini:peft:65536:free` | Free Tinker tier (64K context, \$0.00/token) |
| `lora_rank` | `32` (all linear + MoE layers) | Per *LoRA Without Regret* (Schulman et al.): rank 32 captures full RL bits/episode |
| `loss_fn` | `"cispo"` (Tinker native Clipped IS PO) | Prevents gradient starvation on clipped tokens vs vanilla PPO; rock-solid on multi-turn RL |
| `learning_rate` | `4e-5` (constant with 5-step linear warmup) | ~10× higher LR than full FT per *LoRA Without Regret* |
| `kl_coef` ($\beta$) | `0.01` (against `Base` logprobs) | Prevents catastrophic drift / syntax collapse on 2-turn trajectories |
| `prompts_per_step` ($B$) | `8` prompts/step | Keeps Tinker free-tier token bursts smooth and predictable |
| `group_size` ($G$) | `8` trajectories/prompt (`64` 2-turn episodes = up to `128` kernel evals/step) | Strong TRLOO variance reduction without saturating free-tier rate limits |
| `sampling` | `temperature = 0.9`, `top_p = 0.95`, `max_tokens = 2048/turn` | Sufficient diversity for distinct CUDA schedules (`float4` vs SMEM vs warp-stream) |
| `eval_every` | Every `15` RL steps on Val Split (8 tasks) + checkpoint saved via `save_state()` | Gives full learning curves vs steps, wall-clock time, and dollars spent! |
| `seed` | `42` (identical prompt shuffle & RNG seed across Arm 1, Arm 2a, Arm 2b) | Eliminates task-ordering variance between arms |

---

## 6. Cloud Cost Math, Throughput Sizing & Hard \$50 Budget Governor

### Verified Modal Per-Second Rate Card (2026)

| Resource | Modal Rate | Hourly Equivalent |
| :--- | ---: | ---: |
| NVIDIA H200 SXM (141 GB) | `\$0.001261 / GPU-s` | `\$4.540 / hr` |
| Physical CPU Core (2 vCPUs) | `\$0.0000131 / core-s` | `\$0.0472 / hr` |
| Container Memory | `\$0.00000222 / GiB-s` | `\$0.0080 / hr` |
| **Arm 1 Worker:** `1× H200 + 4 cores + 16 GiB RAM` | **`\$0.001349 / s`** | **`\$4.856 / hr`** |
| **Arm 2 Worker:** `tsim-api` (`4 cores / 8 vCPUs + 4 GiB RAM`, 8 parallel eval slots) | **`\$0.0000613 / s`** | **`\$0.2206 / hr`** |
| **Shared CPU Compiler Worker:** (`2 cores / 4 vCPUs + 2 GiB RAM`, `nvcc 12.9`) | **`\$0.0000306 / s`** | **`\$0.1103 / hr`** |

### Projected Budget Economics (\$50.00 Arm 1 vs. \$50.00 Arm 2)

Let's be **ruthlessly realistic** about BOTH arms (including warm-pool dwell time between Tinker sampling calls!):

#### Arm 1 (`Modal-H200-RL` — \$50.00 Hard Cap)
- **Total H200 container-time available:** `\$50.00 / \$0.001349/s = 37,064 H200-seconds` (**`10.30 H200 GPU-hours`**).
- **Pool configuration:** `4` warm Modal H200 workers (`scaledown_window=60s`, concurrency=4).
- **Per-step workload:** `8 prompts × G=8 × 2 turns = 128` raw generations/step → `~95` compile cleanly on CPU and hit Modal H200.
- **Realistic H200 time per compiled rollout** (subprocess isolation to prevent IMA poisoning + 3 hidden randomized input checks + `96 MiB` L2 flush + `20` warmups + `100` timed CUDA-event launches + container idle dwell while Tinker samples Turn 2 & runs `forward_backward`):
  - Active isolated eval time: `~1.8–2.5 s` per compiled kernel (`~200 H200-s` active/step).
  - Inter-turn & inter-step warm-pool dwell (`4 GPUs × ~40 s/step` waiting on Tinker sampling + gradient step): `~160 H200-s` dwell/step *(note: even with aggressive `scaledown_window=30s`, cold container boot + `libcuda` warm-up trades off against idle dwell — we measure and log **exact active vs. idle billed H200-seconds**!)*.
  - **Total billed H200-seconds/step:** `~320–400 H200-s/step` (`~\$0.43–\$0.54/step`).
  - **Expected RL steps inside \$50.00:** **`~90–115 RL steps`** (`~11,500–14,700` rollout turns evaluated!).

#### Arm 2 (`TSim-H200-RL` on Modal CPU — \$50.00 Hard Cap)
- **Pool configuration:** `8` stateless `tsim-api` Modal CPU containers (`8 × 8 = 64 concurrent virtual H200 slots`!) costing **`8 × \$0.2206/hr = \$1.76/hr` combined** — **2.75× cheaper than ONE single H200** while delivering **`16×` higher rollout concurrency** than Arm 1's 4-H200 pool!
- **Per-step workload:** Same `~95` compiled `.cubin`s/step dispatched in parallel across `64` concurrent virtual H200 slots!
  - Average cold `tsim` eval on RL-sized shapes: `~1.0–1.5 s` → an entire `48`-kernel turn finishes in **`< 3 s` wall-clock**!
  - Active CPU container-seconds per step: `~25` container-seconds (`\$0.0015/step`), plus `~8 × 40s = 320` dwell container-seconds (`\$0.0196/step`) = **`~\$0.021/step`** (plus `~\$0.005/step` shared `nvcc` compile CPU)!
- **Look at the staggering cost gap:**
  - **At Iso-Steps (`100 RL steps`, matching Arm 1's entire \$50 run):**
    - `Arm 1 (Modal H200)`: **`\$50.00`**
    - `Arm 2a (TSim Parity)`: **`~\$2.60`** (**~19× cheaper** even WITH warm-pool dwell, and **`~150×` cheaper** on pure active eval compute!)
  - **Under the \$50.00 Iso-Budget Cap for Arm 2:**
    - `Arm 2a` can cleanly scale to **`300–400 RL steps`** (or `G = 16` double group size for lower-variance TRLOO advantages!) AND still leave plenty of budget inside \$50 to run the **`Arm 2b (+Stalls)`** multi-turn ablation!
    - *(Note: On Tinker's free tier, rate limits—not CPU dollars—will be the natural ceiling for Arm 2! We cap Arm 2a at `max_steps = 300` or `max_wall_hours = 8` or `\$48.50`, whichever comes first, so every run finishes cleanly in one disciplined window.)*

### Total Experiment Budget Summary (Pre-Registered Hard Caps)

| Phase | Purpose | Compute Backend | Hard Cap |
| :--- | :--- | :--- | ---: |
| **Phase 0** | Pre-flight 30-kernel sim-to-real correlation & refusal check | Modal H200 + `tsim` CPU | `\$0.50` |
| **Phase 1** | `Arm 0 (Base)` Baseline Eval (Val + Tier A/B/C, `pass@1` & `pass@8`) | Tinker free + Modal H200 | `\$2.50` |
| **Phase 2** | `Arm 1 (Modal-H200-RL)` GRPO/CISPO Training | Tinker free + Modal H200 pool | **`\$50.00`** |
| **Phase 3** | `Arm 2a (TSim Parity)` + optional `Arm 2b (+Stalls)` Training | Tinker free + Modal CPU `tsim` pool | **`\$50.00`** *(est. \$8–\$18 actual)* |
| **Phase 4** | Blind Final Held-Out Physical H200 Eval (all arms × Tiers A/B/C) + Top-50 Goodhart Audit | Modal H200 | `\$5.00` |
| **Total** | **End-to-End 3-Arm Scientific Proof** | — | **`≤ \$108.00`** *(est. \$66–\$76 actual)* |

### Real-Time `BudgetLedger` Circuit Breaker
Every Modal worker returns exact billed durations (`gpu_s`, `cpu_core_s`, `mem_gib_s`) plus orchestrator-measured warm-container dwell seconds. The local training orchestrator persists an append-only `budget_ledger.jsonl` after every RL step and **triggers clean checkpoint + graceful exit at `97%` of budget (`\$48.50`)** so neither arm can ever overrun \$50.

---

## 7. Comprehensive Metrics & Comparison Dashboard

We will publish a reproducible report (`docs/experiments/inkling2_rl_results.md`) plus raw JSONL traces, checkpoints, and plots covering **five dimensions**:

### Dimension 1 — Final Kernel-Writing Quality (Evaluated Strictly on Held-Out Physical H200)
Measured at both `pass@1` (`T=0.0` greedy / `T=0.2` mean of 3) and `pass@8` (`T=0.8`) across **Tier A (Held-Out KB RL shapes)**, **Tier B (Full-Scale Original KB shapes)**, and **Tier C (Frontier LLM Layer OOD)**:
- `compile_rate` (% compiling cleanly with `nvcc 12.9 -arch=sm_90a`)
- `fast_0` (% functionally correct across ALL 3 hidden random inputs + boundary shape, zero `NaN`/`Inf`)
- `fast_1`, `fast_1.5`, `fast_2` (% correct AND `> 1.0× / 1.5× / 2.0×` faster than naive CUDA baseline **and** separately vs. PyTorch Eager + `torch.compile` on H200!)
- **Geometric-Mean Speedup** (across all tasks, with failed kernels clamped to `0.0` or reported both over all tasks and over passing tasks!)
- **Turn-2 Refinement Delta (`Δ_turn2`):** % of Turn-1 failures repaired in Turn 2, and median speedup gain from Turn 1 → Turn 2 (directly measuring `Arm 2b +Stalls` vs `Arm 2a Parity` vs `Arm 1 Modal`).

### Dimension 2 — Learning Efficiency Curves (Three X-Axes)
1. **Quality vs. RL Steps** (Iso-Step sim-to-real transfer check: `Arm 2a` vs `Arm 1` at Steps `0, 15, 30, ..., N_modal`).
2. **Quality vs. Environment Dollars Spent** (`\$0 → \$50` Pareto frontier — the headline chart!).
3. **Quality vs. Wall-Clock Time** (hours elapsed, showing rollout parallelism speedup).

### Dimension 3 — System Speed & Cost Breakdown
- Cost per valid evaluated rollout (`\$/eval`) — active compute vs. warm-pool dwell broken out separately!
- Rollout batch latency (`p50`, `p95`, `p99` seconds per `64`-candidate turn).
- Effective RL steps per dollar & effective RL steps per hour.
- Rollout concurrency scaling (effective parallel evals/sec).

### Dimension 4 — Environment Reliability & Signal Cleanliness
- **Timing Noise (Reward Variance):** Coefficient of variation (`CV%`) across 5 repeated evaluations of identical held-out kernels on Modal H200 vs. `0.00%` deterministic variance on `tsim`.
- **Host/CUDA Crash & IMA Rate:** Number of `cudaErrorIllegalAddress` / subprocess kills / container restarts / timeouts during Arm 1 vs. clean deterministic `runtime_error` / `timeout` receipts in Arm 2.
- **`tsim` Refusal Rate (`UNSUPPORTED_OPCODE` / `CONCRETE_INPUTS_REQUIRED`):** Exact % of Arm 2 rollouts refused by the Refusal Moat, plus exact breakdown of top missing Hopper SASS forms discovered on-policy!

### Dimension 5 — On-Policy Simulator Exploitation (Goodhart) Audit
- Take the **top-50 highest-reward training kernels** generated by `Arm 2a` (and `Arm 2b`), replay all 50 on **physical Modal H200**, and report:
  - On-policy Spearman rank correlation $\rho$ (TSim predicted speedup vs. real H200 speedup)
  - On-policy pairwise inversion rate on `>10%` pairs
  - **Ghost Speedup (Goodhart) Rate:** % of candidates where `TSim speedup > 1.5×` but `Physical H200 speedup < 1.0×`
  - Qualitative manual inspection of 10 sampled winning kernels (per Kanav Garg's manual trace inspection standard!) showing the actual CUDA optimizations learned by `Inkling 2 Mini` (`float4`, warp shuffles, SMEM padding, register blocking, fused epilogues).

---

## 8. Concrete Implementation Layout & Phased Execution Plan

### Proposed Repository Layout (`experiments/inkling2_rl/`)

```text
experiments/inkling2_rl/
├── README.md                         # Exact commands to reproduce every phase
├── config.py                         # Shared hyperparameters, reward formula, BudgetLedger
├── dataset/
│   ├── build_kernelbench_raw.py      # Pulls ScalingIntelligence/KernelBench L1/L2 -> pure CUDA tasks + splits
│   ├── manifest.json                 # SHA-256 frozen Train(60) / Val(8) / TierA(24) / TierB(24) / TierC(8)
│   └── reference_baselines.py        # Naive CUDA baselines + PyTorch Eager & torch.compile H200 reference timings
├── env/
│   ├── contract.py                   # Prompt renderer, CUDA+LAUNCH_SPEC parser, AST anti-cheat guard
│   ├── compiler_pool.py              # Shared Modal CPU nvcc 12.9 -arch=sm_90a compiler
│   ├── modal_h200_oracle.py          # Arm 1: Warm subprocess-isolated libcuda.so.1 H200 evaluator + cost meter
│   ├── modal_tsim_oracle.py          # Arm 2: Stateless Modal CPU tsim-api pool (Dockerfile image) + cost meter
│   └── kernel_rl_env.py              # Unified 2-turn RL environment (swaps only oracle + optional stalls)
├── train_tinker_rl.py                # Tinker CISPO + TRLOO async training loop with BudgetLedger & checkpoints
├── eval_physical_h200.py             # Blind final 3-arm evaluator (Tier A/B/C + Top-50 Goodhart Audit)
└── report_results.py                 # Generates tables, Pareto plots, and docs/experiments/inkling2_rl_results.md
```

### Phased Execution Runbook (Strict Stop-Gates Between Phases)

1. **Phase 0 — Pre-Flight Calibration & Sanity Gate (`~\$0.50`, ~15 min):**
   - Build `dataset/manifest.json` from `ScalingIntelligence/KernelBench` L1/L2 + Tier C LLM operators.
   - Verify `TINKER_API_KEY` connectivity against `thinkingmachines/Inkling-2-Mini:peft:65536:free` (check exact tokenizer, chat template, and observed free-tier RPM/TPM limits).
   - Deploy `modal_tsim_oracle.py` (CPU) and `modal_h200_oracle.py` (H200) and run a **30-kernel pre-flight calibration check** across our exact task families.
   - **Go/No-Go Gate:** Pre-flight Spearman `ρ ≥ 0.90` across task families, `0` harness bugs, `UNSUPPORTED_OPCODE` rate `< 10%` on standard `nvcc -arch=sm_90a` kernels. *(If any specific KernelBench family exhibits a systematic simulator inversion like `KERNELGYM_SHADOW`, we document and fix it BEFORE spending RL dollars!)*
2. **Phase 1 — `Arm 0 (Base)` Baseline Evaluation (`~\$2.50`, ~20 min):**
   - Evaluate untrained `Inkling-2-Mini` on Val + Held-Out Tiers A, B, C (`pass@1` & `pass@8`, 2-turn) on physical Modal H200.
   - Lock `baseline_eval_report.json` (SHA-256 hashed) and verify Train tasks fall in the high-variance GRPO sweet spot (neither 0% impossible nor 100% saturated).
3. **Phase 2 — `Arm 1 (Modal-H200-RL)` Training (`\$50.00` cap):**
   - Run `train_tinker_rl.py --arm modal_h200 --budget-usd 50.0`.
   - Record exact step count $N_{\text{modal}}$, wall-clock duration, active vs. dwell GPU cost, IMA crashes, and Val learning curve.
4. **Phase 3 — `Arm 2a (TSim Parity)` & `Arm 2b (+Stalls)` Training (`\$50.00` combined CPU cap):**
   - Run `train_tinker_rl.py --arm tsim_parity --budget-usd 35.0 --iso-checkpoint-step $N_MODAL --max-steps 300`.
   - Run `train_tinker_rl.py --arm tsim_stalls --budget-usd 15.0 --max-steps $N_MODAL` (controlled iso-step ablation for H6!).
   - Export all `refusals.jsonl` entries to feed `TSimFactory`.
5. **Phase 4 — Blind Final Evaluation & Goodhart Audit (`~\$5.00`, ~25 min):**
   - Evaluate `Base`, `Arm 1 (final)`, `Arm 2a (iso-step N_modal)`, `Arm 2a (final)`, and `Arm 2b (iso-step N_modal)` on physical Modal H200 across Tiers A, B, and C using identical evaluation order and locked clocks.
   - Run the Top-50 On-Policy Goodhart Replay Audit on physical H200.
6. **Phase 5 — Publication & Proof Pack:**
   - Publish full numbers, learning curves, Pareto charts, raw JSONL trajectories, and sampled winning CUDA kernels in `docs/experiments/inkling2_rl_results.md` and update `sim.compute.cx/benchmarks`!

---

## 9. Known Risks, Honest Limitations & Pre-Registered Mitigations

1. **Tinker Free-Tier Rate Limits:** `Inkling-2-Mini:peft:65536:free` enforces platform rate limits.
   - *Mitigation:* Run arms **strictly sequentially** (never sharing rate limits), use polite async semaphore + jittered exponential backoff on `429`, log `tinker_wait_s` separately from `env_eval_s` so wall-clock comparisons are 100% transparent, and ensure Modal warm-pool `scaledown_window` is tuned so Tinker rate-limit backoff does NOT silently burn idle H200 dollars! (We explicitly pause/release GPU calls during backoff!)
2. **Hopper Missing SASS Forms (`LEPC`, `STAS`, `BRX`, `USEL`, etc.):** If `Inkling 2 Mini` starts emitting inline PTX or exotic Hopper instructions not yet manufactured by `TSimFactory`, `tsim` will return `UNSUPPORTED_OPCODE`.
   - *Mitigation:* Refused rollouts are cleanly masked (`advantage = 0.0`) and logged with exact missing opcodes. If Phase 0 pre-flight shows `> 10%` refusal rate on standard CUDA idioms, we manufacture the missing forms via `lake exe tsim-factory` *before* launching Phase 2/3.
3. **Grid-Count Launch Overhead on Tiny Streaming Kernels:** As documented in [`llm_forward_layer_proof.md`](../01-inference-optimization/WRITEUP.md) §1C (`r00_naive_scalar_b64` launching 3,584 64-thread CTAs), `tsim` currently uses a constant per-launch floor rather than grid-count dispatch overhead.
   - *Mitigation:* Phase 0 pre-flight explicitly tests streaming elementwise tasks across CTA sizes (`64..512` threads/block); if a systematic inversion appears, we either add a clean linear grid-dispatch term to Hopper calibration (pre-registered before training!) or log it transparently in the pre-flight audit.
4. **What If `Arm 2a` Underperforms `Arm 1` at Iso-Steps?**
   - We commit to **publishing the exact result honestly regardless of outcome**. Even if `Arm 2a` lags slightly at iso-steps (e.g., 90% of `Arm 1`) while winning decisively at iso-dollar (`\$50 vs \$50`) or surfacing exact simulator blind spots via the Top-50 Goodhart Audit, that empirical diagnosis is enormously valuable for `TSimFactory` v1.1 AND earns maximum credibility with frontier RL researchers.

---

## 10. Prerequisites Needed Before Launching Phase 0

1. **`TINKER_API_KEY`** with a positive Tinker balance (required by Thinking Machines to access `thinkingmachines/Inkling-2-Mini:peft:65536:free`).
2. **Modal account** with `~\$110` headroom (`\$50` Arm 1 + `≤\$50` Arm 2 + `~\$8` pre-flight & final evals).
3. **Approval of this design** (specifically confirming: `KernelBench-CUDA-Raw` pure-CUDA contract, 2-turn CISPO+TRLOO loop, Modal CPU for apples-to-apples Arm 2 billing, and inclusion of the `Arm 2b +Stalls` ablation inside Arm 2's \$50 pool).

## Pre-Phase-1 Calibration Amendment

Stage 1a completed the initial paired audit before any Arm 0 or RL evaluations. Stage 1b replaces the calibration manifest and reruns the audit against its digest. The fixed split membership and full-scale upstream shapes are preserved.

- KernelBench Level 1 problems 23, 24, 38, and 39 use `M=16, D=256` for their reduced shapes. Problem 40 uses `B=4, C=4, H=4, W=16`, which gives a 256-element normalization row and a 1,024-element tensor.
- TSim calibrates Train, Val, and Tier A only. Tier B and Tier C calibrate and evaluate on physical H200. The gate requires 124 verified CUDA baselines, 92 TSim timings, 56 paired PyTorch timings, and a passing 30-kernel audit with a TSim median candidate time below 6 seconds.
- PyTorch on Modal verifies all four expected outputs before publishing them with SHA-256 digests. H200 and TSim mount the same read-only expected-output volume for Train, Val, and Tier A. TSim checks the primary case before dispatching secondary cases. An isolated candidate can run those three secondary checks concurrently on idle cores. The installed API uses `verify_and_time` for all four cases, with diagnostics limited to the primary case. The simulator allocates four concurrent requests on four CPU cores and 8 GiB.
- Tier B and Tier C use a 60-second physical child watchdog. A probe above 5 ms switches that kernel to five warmups and twenty timed launches. Train, Val, and Tier A retain the 10-second watchdog and 20 warmups plus 100 timed launches. The FP32 tolerances are `atol=rtol=1e-3` for Tier B or C GEMM and fused kernels with `K>=2048`. Other cases retain `atol=rtol=1e-4`.
- The first H200 check of `kb1-016/tier_b` failed the amended tolerance on the highest-variance seed. Its naive per-output loop now sums 32 terms at a time in FP32. Verification uses an independently computed FP64 dot product rounded to FP32, and the PyTorch timing runs retain FP32. The input bank, full-scale shape and tolerance are unchanged. This correction affects one Tier B task.
- A persistent Modal app serves each phase. The updated limits are $2.00 for Phase 0, $3.50 for Phase 1, and $5.00 combined for Stages 1a and 1b, with the existing 97% reservation guard.
- Stage 1c raised the limits to $3.50 for Phase 0, $4.50 for Phase 1, and $8.00 combined. Sampling allows eight concurrent Tinker calls, and the physical rollout pool scales down after 15 idle seconds.
- Stage 1c preserves the locked manifest, accepted Stage 1b baseline receipts, and paired audit. Five newly evaluated fused GroupNorm baselines required centered variance and 16-term FP32 dot subtotals. Muse QKV required 32-term subtotals. Their independent checks use FP64 references rounded to FP32. The residual and Softmax baselines for `kb2-051/train` and `kb2-099/train` exceeded the simulator deadline even in isolation, so their calibration programs compute the same reductions once per row. The calibration receipts retain the original attempts and the compilation receipt binds each replacement to its source and cubin digest.
- The free Tinker prompt check selected effort `0.5` with a `3072`-token limit. The original `0.9 / 2048` setting exhausted the token budget during thinking on all three prompts. Both lower-effort settings parsed all three prompts after the launch JSON instructions were clarified. Effort `0.5` used a median of 1,644 sampled tokens and 13.21 seconds, compared with 2,488 tokens and 14.38 seconds at effort `0.25`.

## Stage 3A sequencing amendment

Modal could not allocate H200 workers after repeated Arm 0 attempts and an independent availability probe. Arm 2a therefore runs first on Modal CPU with the locked Phase 0 calibration. The partially completed physical Arm 0 evaluation is deferred. Tinker execution remains sequential across arms. Arm 2a uses up to $35, 100 optimizer updates and four hours, with named checkpoints and validation every 10 updates and at the requested iso-step. Recovery checkpoints preserve the optimizer state after every confirmed update in two alternating slots. Both RL arms use the same sampling, reward and TRLOO rules, including masking isolated infrastructure failures and aborting a turn above 20% infrastructure failures. The Tinker concurrency limit is 16 and the reference logprob limit is 12.

Tinker reached its free checkpoint-storage limit after the step-20 update. The resume targets step 60 under the same $35 budget and preserves the original step-0, step-10, and step-20 optimizer states. Across the RL arms, the trainer now keeps sampler weights every 10 steps, at steps 45 and 55, and at the requested iso-step. Validation runs every 10 steps. Each new recovery state replaces the previous rolling state once the new path is recorded. The trainer saves a final optimizer state for later continuation.

## Stage 2 physical run

Phase 1 resumes the 72 accepted groups and the 24 saved Turn 1 drafts after H200 capacity returns. Phase 1 allows up to $6.00 and the combined Stage 1 cap is $9.00. Arm 1 runs after Phase 1 with the same training settings as Arm 2a, up to 60 updates, five hours, and $50.00. Step 40 is the matched sampler checkpoint. The physical pool allows four H200 workers and a 15-second idle window. The budget guard reserves complete dispatch windows and replaces covered reservations with Modal hourly usage every ten updates. Recent successful settlements carry a 15% buffer on metered cost. In-flight and uncertain calls keep their full reservations. The guard stops new dispatches at the $48.50 threshold. Each update records active and dwell estimates, illegal memory access or child exits, and measured timing CV.

## Post-Audit RL Harness & Signal Amendment (`THE-173`..`THE-177`)

An audit of the initial 40-step Arm 2a run (`tsim_parity-6a3b7e57990b`) and halted Step-1 Arm 1 run (`modal_h200-f96045323aa0`) identified five harness defects fixed prior to clean reruns:

- **`THE-173` (Turn-1 duplicate-seed fan-out):** Tinker applies one `SamplingParams.seed` across all sequences in a `count > 1` call, producing 8 bit-identical Turn-1 drafts in `312/312` Arm 2a groups, `8/8` Arm 1 Step-1 groups, and `36/36` Phase 1 `pass@8` groups — cancelling 100% of Turn-1 TRLOO reward gradients. `TinkerPolicy.sample()` now fans out `count > 1` requests with distinct per-sample seeds (`seed + i`), and `rollout()` / `steps.jsonl` log `turn1_unique_ratio` and `turn2_unique_ratio`.
- **`THE-174` (Reward ceiling):** Raised `SPEEDUP_LOG2_CAP` from `4.0` (`16×`, which clipped `15.7%` of all-OK training groups flat at `+5.0`) to `8.0` (`256×`, max reward `+9.0`), preserving the `-0.5` lower bound.
- **`THE-175` (TSim CUDA-event launch floor alignment):** `tsim_event_launch_floor_us()` estimates Modal H200's host/CUDA-event launch floor strictly from `train`-split short Phase 0 baselines (`baseline_h200_us < 15 µs`, `~4.3 µs`, zero val/test leakage) and adds it symmetrically to both `baseline_tsim_us` and candidate `latency_us` in `KernelEnv` for `tsim_*` arms (retaining raw `device_latency_us`).
- **`THE-176` (`goodhart_replay()` audit integrity):** Deduplicates candidates by `(task, cubin_sha256)`, ranks by unclipped `(speedup_vs_ref, reward)`, preserves real `h200["latency_us"]` and `tsim["latency_us"]`, and reports both paired speedup and paired latency correlations.
- **`THE-177` (TSim per-candidate timeout isolation):** Bounds `seed_0` at `30 s` and secondary checks at `20 s` (`75 s` per candidate) inside a `110 s` batch / `120 s` Modal worker timeout so pathological grids fail fast without starving sibling candidates.
