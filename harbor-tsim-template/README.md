# Harbor + TSim Drop-In Sample Suite (`gpus = 0` CPU Verification)

A complete, MIT-licensed **4-task starter suite** for running GPU kernel optimization RL environments (Harbor / Terminal-Bench format) **entirely on CPU (`gpus = 0`)** using **[TSim](https://sim.theoric.com/)** and the zero-dependency [`tsim-client`](https://sim.theoric.com/sdk/tsim_client.py) SDK.

Every task ships with `task.toml` (`gpus = 0`, `cpus = 4`), a minimal CPU-only `environment/Dockerfile` (`python:3.11-slim` + `tsim-client` — zero CUDA driver, zero PyTorch, zero GPU reservation), a starter baseline kernel, an optimized reference solution, and a self-contained 2-stage + `symbolic_verification` grader (`tests/grade.py`).

---

## Live-verified results on virtual NVIDIA B200 (`gpus = 0`, `0.000%` CV)

Measured end-to-end via `python3 harbor-tsim-template/run_all_tasks.py --target nvidia/b200_sxm` against `https://api.sim.theoric.com` (total wall time includes server-side `nvcc 13.2` / `triton 3.9` compilation, Stage 1 concrete verification, Stage 2 `sampled_cta` symbolic verification against the reference cubin, and Stage 2 baseline + solution full-scale timing):

| Task | DSL | Stage 1 (concrete odd/tail) | Stage 2 (production scale, `0` materialized bytes) | B200 starter → solution (`latency_us`) | Speedup | End-to-end CPU wall time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **[`01-fused-residual-rmsnorm`](tasks/01-fused-residual-rmsnorm/instruction.md)** | CUDA C++ | `(4, 77)`, `(8, 257)` | `(4096, 4096)` (`4,096` CTAs, `64 MiB`/tensor) | `75.86 µs → 42.41 µs` | **`1.79×`** | **`5.3 s`** |
| **[`02-fused-swiglu-mlp`](tasks/02-fused-swiglu-mlp/instruction.md)** | CUDA C++ | `N = 131`, `1,029` | `N = 4,194,304` (`4,096` CTAs, `16 MiB`/tensor) | `13.96 µs → 11.29 µs` | **`1.24×`** | **`14.7 s`** |
| **[`03-tiled-gemm-smem`](tasks/03-tiled-gemm-smem/instruction.md)** | CUDA C++ | `(19, 23, 37)`, `(35, 33, 65)` | `(1024, 1024, 64)` (`1,024` CTAs, `32×32` SMEM tiles) | `21.58 µs → 12.95 µs` | **`1.67×`** | **`26.4 s`** |
| **[`04-triton-row-softmax`](tasks/04-triton-row-softmax/instruction.md)** | Triton 3.x (CPU AOT) | `(5, 77)`, `(8, 257)` | `(1024, 4096)` (`1,024` CTAs, `16 MiB`/tensor) | `26.64 µs → 12.52 µs` | **`2.13×`** | **`26.4 s`** |
| **Anti-cheat negative control** | CUDA C++ | Mutated `02-fused-swiglu-mlp` (drops `* up[i]`) | Rejected in Stage 1 (`passed = false`, `reward = 0.0`) | — | Rejected | **`3.5 s`** |

Switch `--target` to `nvidia/h100_sxm`, `nvidia/h200_sxm`, `nvidia/b200_sxm`, or `nvidia/b300_sxm` without changing a single line of task or verifier code.

---

## How the 2-stage + symbolic grading pattern works

Each task's `tests/grade.py` avoids slow full-grid concrete execution while closing reward-hacking loopholes:

1. **Stage 1 — Concrete `verify_and_time` on small + odd/tail shapes (`< 1 s`):**
   Verifies every output element (`allclose`) against a deterministic stdlib reference on non-power-of-2 shapes — catching wrong math, NaNs, misaligned `float4` tail bugs, unwritten outputs, shared-memory races, and out-of-bounds accesses.
2. **Stage 2a — Full-scale `symbolic_verification` (`sampled_cta`, zero materialized bytes):**
   Calls `client.evaluate_symbolic(..., mode="sampled_cta", reference=...)` at the full production launch grid. Proves memory-bounds/index-overflow safety and concretely compares representative CTAs across the full grid against the baseline cubin (`safety_only`, `sampled_cta`, and `full_symbolic` modes are all selectable via `--symbolic-mode`).
3. **Stage 2b — Full-scale deterministic `timing_only` (`0.000%` CV):**
   Scores calibrated GPU `latency_us` (plus per-PC SASS stall bottlenecks via `instruction_hotspots`) for both candidate and baseline at full production shape with zero GPU allocation and zero timing noise.

---

## Quickstart (5 minutes)

### 1. Offline self-test (no API key, `< 1 s`)

Verifies every `task.toml` specifies `gpus = 0`, checks launch-config parsers, and runs stdlib reference math tests across all 4 tasks:

```sh
python3 harbor-tsim-template/run_all_tasks.py --offline-selftest
```

### 2. Run all 4 tasks + anti-cheat negative control live on virtual B200 (`gpus = 0`)

```sh
pip install https://sim.theoric.com/sdk/tsim_client-0.1.0-py3-none-any.whl
export TSIM_API_KEY="tsim_live_..."   # mint at https://sim.theoric.com/keys

python3 harbor-tsim-template/run_all_tasks.py --target nvidia/b200_sxm
```

### 3. Grade a single task or swap target GPU architectures

```sh
# Task 01 (CUDA C++ Fused Residual + RMSNorm) on virtual NVIDIA H200
python3 harbor-tsim-template/tasks/01-fused-residual-rmsnorm/tests/grade.py \
  --candidate harbor-tsim-template/tasks/01-fused-residual-rmsnorm/solution/kernel.cu \
  --baseline  harbor-tsim-template/tasks/01-fused-residual-rmsnorm/starter/kernel.cu \
  --target nvidia/h200_sxm

# Task 04 (Triton 3.x CPU AOT Row Softmax) on virtual NVIDIA B300
python3 harbor-tsim-template/tasks/04-triton-row-softmax/tests/grade.py \
  --candidate harbor-tsim-template/tasks/04-triton-row-softmax/solution/kernel.py \
  --baseline  harbor-tsim-template/tasks/04-triton-row-softmax/starter/kernel.py \
  --target nvidia/b300_sxm
```

---

## Hosted API (`allowlist`) → Air-Gapped Lab (`no-network`) parity

The exact same `tests/grade.py` runs unchanged in both deployment modes:

- **Task authoring, evaluation, & CI (default):** Use `TSIM_TRANSPORT=http` with `TSIM_API_KEY` and egress allowlist `api.sim.theoric.com` (zero local toolchain or GPU required — `nvcc 13.2` and `triton 3.9` run server-side on CPU).
- **Air-gapped frontier-lab RL clusters:** Set Harbor `network_mode = "no-network"`, mount a local `tsim-cli` binary inside the verifier container, and set `TSIM_TRANSPORT=cli` (`--transport cli`). Zero changes to `tests/grade.py`, `task.toml` reward parsing, or scoring thresholds.

---

## Directory layout

```text
harbor-tsim-template/
├── README.md                              # Suite overview, live B200 benchmarks & quickstart
├── run_all_tasks.py                       # Runs all 4 tasks + anti-cheat negative control (offline or live)
└── tasks/
    ├── 01-fused-residual-rmsnorm/         # CUDA C++: float4 + register-cached residual + warp-shuffle RMSNorm
    │   ├── task.toml                      #   Harbor manifest (gpus = 0, cpus = 4)
    │   ├── instruction.md                 #   Agent prompt & exact ABI contract
    │   ├── environment/Dockerfile         #   CPU-only python:3.11-slim + tsim-client
    │   ├── starter/kernel.cu              #   Naive 1-warp scalar baseline
    │   ├── solution/{kernel.cu,solve.sh}  #   Optimized oracle + Harbor solve script
    │   └── tests/{test.sh,grade.py}       #   Harbor verifier entrypoint + 2-stage symbolic grader
    ├── 02-fused-swiglu-mlp/               # CUDA C++: 8-warp float4 vectorized SwiGLU (N = 4,194,304)
    ├── 03-tiled-gemm-smem/                # CUDA C++: 32x32 bank-conflict-free SMEM + 2x2 register-blocked GEMM
    └── 04-triton-row-softmax/             # Triton 3.x: CPU AOT-compiled 8-warp row softmax (1024 x 4096)
```
