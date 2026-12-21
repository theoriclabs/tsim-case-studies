# Harbor + TSim Drop-In Template (`gpus = 0` CPU Verification)

A complete, MIT-licensed starter template for running GPU kernel optimization RL tasks (Harbor / Terminal-Bench format) **entirely on CPU (`gpus = 0`)** using **[TSim](https://sim.theoric.com/)** and the zero-dependency [`tsim-client`](https://sim.theoric.com/sdk/tsim_client.py) SDK.

## What this template demonstrates

1. **Zero-GPU container (`environment/Dockerfile`):** Pure `python:3.11-slim` + `tsim_client-0.1.0-py3-none-any.whl` — no CUDA driver, no PyTorch, no GPU reservation.
2. **2-Stage + Symbolic CPU grading (`tests/grade.py`):**
   - **Stage 1 — Concrete `verify_and_time` on small + odd/tail shapes (`(4, 77)`, `(8, 257)`):** Runs in `< 1 s`; verifies bit-level/allclose numerical outputs (`out` and `residual_out`) against a deterministic stdlib reference, catching wrong math, NaNs, misaligned `float4` tail bugs, unwritten outputs, and shared-memory races.
   - **Stage 2 — Full-scale `timing_only` + `symbolic_verification` (`sampled_cta`) at `(4096, 4096)` (`4,096` CTAs, `64 MiB`/tensor, `0` materialized bytes):** Proves full-grid memory bounds, index-overflow freedom, and race/barrier safety while verifying representative CTAs concretely against the reference cubin and scoring deterministic `0.000%`-CV calibrated latency (`latency_us`).
3. **Hosted API (`allowlist`) → Air-Gapped Lab (`no-network`) parity:**
   - **Task authoring / CI:** Set `TSIM_API_KEY` (mint at [sim.theoric.com/keys](https://sim.theoric.com/keys)) and allowlist `api.sim.theoric.com`.
   - **Production RL clusters:** Switch to `network_mode = "no-network"`, mount a local `tsim-cli` binary, and set `TSIM_TRANSPORT=cli` — zero changes to `tests/grade.py`.

---

## Quickstart (5 minutes)

### 1. Offline self-test (no API key, `< 1 s`)

```sh
python3 harbor-tsim-template/tests/grade.py --offline-selftest
```

### 2. Live CPU grading on virtual NVIDIA B200 (`gpus = 0`)

```sh
pip install https://sim.theoric.com/sdk/tsim_client-0.1.0-py3-none-any.whl
export TSIM_API_KEY="tsim_live_..."

# Grade the starter baseline (expect speedup ≈ 1.0x)
python3 harbor-tsim-template/tests/grade.py \
  --candidate harbor-tsim-template/starter/kernel.cu \
  --baseline harbor-tsim-template/starter/kernel.cu \
  --target nvidia/b200_sxm

# Grade the optimized register-cached + float4 + warp-shuffle solution
# (verified live on nvidia/b200_sxm: 75.86 µs -> 42.41 µs, 1.79x speedup at 4096x4096 in ~16 s wall time, 0.000% CV)
python3 harbor-tsim-template/tests/grade.py \
  --candidate harbor-tsim-template/solution/kernel.cu \
  --baseline harbor-tsim-template/starter/kernel.cu \
  --target nvidia/b200_sxm
```

Change `--target` to `nvidia/h100_sxm`, `nvidia/h200_sxm`, `nvidia/b200_sxm`, or `nvidia/b300_sxm` without changing a single line of code.

---

## Directory layout

```text
harbor-tsim-template/
├── task.toml                  # Harbor task manifest (gpus = 0, cpus = 4)
├── instruction.md             # Agent prompt & exact kernel ABI contract
├── environment/
│   └── Dockerfile             # CPU-only container (python:3.11-slim + tsim-client)
├── starter/
│   └── kernel.cu              # Naive baseline CUDA kernel
├── solution/
│   ├── kernel.cu              # Optimized float4 + warp-shuffle CUDA kernel
│   └── solve.sh               # Harbor oracle solution script
└── tests/
    ├── test.sh                # Harbor verifier entrypoint (writes /logs/verifier/reward.txt)
    └── grade.py               # Zero-dependency 2-stage + symbolic_verification grader
```
