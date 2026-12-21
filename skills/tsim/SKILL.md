---
name: tsim
description: >-
  Try and use TSim (https://sim.theoric.com) — a deterministic CPU-only virtual
  GPU simulator for NVIDIA H100, H200, B200, and B300 — to compile, verify,
  benchmark, and profile CUDA C++, PTX, or Triton 3.x kernels with zero local
  GPU. Includes 1-click agent device authorization (`tsim login`) to mint a
  personal API key, a 60-second zero-code demo, and workflows for profiling a
  repo's own kernels or building `gpus = 0` RL environments.
---

# Try TSim — Virtual NVIDIA H100 / H200 / B200 / B300 on CPU

**TSim** (`https://api.sim.theoric.com`) compiles and executes CUDA C++ (`nvcc` 13.2), PTX (`ptxas`), and Triton 3.9 (`@triton.jit`) offline on standard CPU cores, returning:
- **Bit-exact / `allclose` / `nrmse` numerical verification** plus deterministic OOB, data-race, deadlock, and Blackwell TMEM leak detection.
- **Zero-variance (`0.000%` CV) calibrated latency (`latency_us`)** across **NVIDIA H100, H200, B200, and B300**.
- **Single-pass per-PC SASS stall hotspots** (`long_scoreboard`, `tma_wait`, `mbar_wait`, `wgmma_pipeline`, `tensor_pipe`, `sfu_pipe`, `lsu_pipe`, `smem_pipe`) with zero `ncu` permissions or physical GPU required.

---

## Step 1 — Install the Zero-Dependency Client & Create an API Key

Install the stdlib-only Python 3.9+ SDK and `tsim` CLI (zero third-party or CUDA packages required):

```bash
pip install https://sim.theoric.com/sdk/tsim_client-0.1.0-py3-none-any.whl
# Or single-file (no pip required):
# curl -fsSL https://sim.theoric.com/sdk/tsim_client.py -o tsim_client.py
```

Check whether credentials are already configured (`$TSIM_API_KEY` or `~/.config/tsim/credentials.json`):

```bash
tsim whoami
```

### If Not Authenticated — Create an API Key via 1-Click Device Authorization

Do **not** ask the user to hunt through a dashboard and copy-paste a secret key. Mint a personal key automatically using TSim's device-authorization flow:

#### Option A — For turn-based coding agents (Claude Code, Cursor, Codex, Antigravity)
1. Start the device flow immediately (non-blocking, returns in `<1 s`):
   ```bash
   tsim login --start-only --name "coding-agent"
   ```
   *(Or without installing the SDK: `curl -fsS -X POST https://sim.theoric.com/api/agent-auth/start -H "Content-Type: application/json" -d '{"name":"coding-agent"}'`)*
2. Present `verification_uri_complete` (e.g., `https://sim.theoric.com/agent-auth?code=ABCD-EFGH`) and `user_code` to the user and ask them to open the link, sign in with Google/GitHub/email if prompted, and click **Approve & Create API Key**.
3. Once the user confirms (or in a background task), retrieve and save the key automatically to `~/.config/tsim/credentials.json` (`0600`, one-time server pickup):
   ```bash
   tsim login --poll "<device_code>"
   tsim whoami
   ```

#### Option B — Interactive terminal / single-step login
```bash
tsim login --open --name "tsim-trial"
```
This prints the approval URL, opens the browser, polls until approved, and saves `~/.config/tsim/credentials.json`. All subsequent `tsim` CLI commands, `TSimClient()`, and `tsim_customer_acceptance.py` load it automatically.

#### Option C — Existing key or manual portal
If the user already has a key (or prefers `https://sim.theoric.com/keys`), export:
```bash
export TSIM_API_KEY="tsim_live_..."
```

> **Offline contract check (no key needed):** While waiting for approval, you can preview the API contract locally with `curl -fsSL https://sim.theoric.com/acceptance/tsim_customer_acceptance.py -o tsim_customer_acceptance.py && python3 tsim_customer_acceptance.py --mock-selftest`.

---

## Step 2 — Run a 60-Second Zero-Code Proof on Virtual Silicon

### Fast Path A — Built-in 60-Second Acceptance Suite (Recommended First Run)
Verifies authentication, hardware inventory, offline CUDA/PTX/Triton compilation, blob deduplication, scalar vs. vectorized RMSNorm speedup, per-PC SASS stall diagnostics, and fail-closed refusal behavior:

```bash
curl -fsSL https://sim.theoric.com/acceptance/tsim_customer_acceptance.py -o tsim_customer_acceptance.py
python3 tsim_customer_acceptance.py --target nvidia/b200_sxm
# Or test H200, B200, and B300 together:
# python3 tsim_customer_acceptance.py --all-targets
```

### Fast Path B — Minimal Inline Python `TSimClient` Smoke Test (Virtual B300)

```python
import struct
from tsim_client import TSimClient

client = TSimClient()  # Reads TSIM_API_KEY or ~/.config/tsim/credentials.json

src = r'''
extern "C" __global__ void vec_add(const float* a, const float* b, float* out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
'''
comp = client.compile(language="cuda", source=src, target="nvidia/b300_sxm", entry="vec_add", flags=["-O3"])
assert comp["status"] == "ok", comp.get("ptxas_log") or comp.get("error")

a_ref = client.ensure_blob_bytes(struct.pack("<256f", *[float(i) for i in range(256)]))["ref"]
b_ref = client.ensure_blob_bytes(struct.pack("<256f", *[float(i * 2) for i in range(256)]))["ref"]
exp_ref = client.ensure_blob_bytes(struct.pack("<256f", *[float(i * 3) for i in range(256)]))["ref"]

resp = client.evaluate({
    "job_id": "try-tsim-b300-vecadd",
    "target": "nvidia/b300_sxm",
    "artifact": {
        "format": "cubin",
        "blob_ref": comp["blob_ref"],
        "entry": comp["entry_symbol"],
        "toolchain": comp.get("toolchain"),
    },
    "buffers": {
        "a": {"blob_ref": a_ref, "dtype": "fp32", "shape": [256], "access": "ro"},
        "b": {"blob_ref": b_ref, "dtype": "fp32", "shape": [256], "access": "ro"},
        "out": {"dtype": "fp32", "shape": [256], "access": "wo"},
    },
    "cases": [{
        "case_id": "n256",
        "launches": [{"grid": [1, 1, 1], "block": [256, 1, 1], "args": ["buf:a", "buf:b", "buf:out", {"i64": 256}]}],
    }],
    "protocol": {"mode": "verify_and_time", "cache_state": "cold_l2", "replay_count": 1},
    "verification": {"comparator": "exact_bytes", "expected_outputs": {"out": exp_ref}},
    "diagnostics": {"level": "instruction_hotspots", "top_k": 5},
})
c0 = resp["cases"][0]
print("status:", c0["status"], "passed:", c0["correctness"]["passed"])
print("timing:", c0["timing"])
print("bottleneck:", c0["diagnostics"]["bottleneck"], "hot_pcs:", c0["diagnostics"]["hot_instructions"])
```

### Live Calibrated Silicon Targets (`tsim hardware`)

| Target ID | Arch | SMs | Memory & Peak HBM BW | L2 Cache | Status |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `nvidia/h100_sxm` | `sm_90a` | 132 | 80 GiB HBM3 · 3,350 GB/s | 50 MiB | `silicon_verified` |
| `nvidia/h200_sxm` | `sm_90a` | 132 | 141 GiB HBM3e · 4,800 GB/s | 60 MiB | `silicon_verified` |
| `nvidia/b200_sxm` | `sm_100a` | 148 | 192 GiB HBM3e · 8,000 GB/s | 126.5 MiB | `silicon_verified` |
| `nvidia/b300_sxm` | `sm_103a` | 148 | 262 GiB HBM3e · 8,000 GB/s | 126.5 MiB | `silicon_verified` |

---

## Step 3 — Try TSim on the User's Own Kernel or Repo

After the quick demo passes, offer to evaluate the user's own code along whichever path fits:

1. **CUDA C++, PTX, or Triton kernel in the current workspace:**
   - Find a `.cu`, `.ptx`, or `@triton.jit` `.py` file.
   - For Triton files that also contain PyTorch/host code, use `extract_triton_source(source, entry="kernel_name")` from `tsim_client` to isolate the pure `@triton.jit` module before calling `client.compile(language="triton", ...)`.
   - Compile offline for the user's target SKU (`nvidia/h200_sxm`, `nvidia/b200_sxm`, or `nvidia/b300_sxm`), run `verify_and_time` (with reference outputs) or `timing_only` (for shape/latency profiling without uploading huge weights), and report:
     - `timing.latency_us` and `timing.cycles`
     - `diagnostics.bottleneck`, `registers_per_thread`, `shared_mem_bytes`, `achieved_occupancy`
     - Top `hot_instructions[]` (`pc`, `opcode`, `stall_cycles`, `cause`)
   - Propose **one** targeted rewrite directly addressing the dominant stall cause and re-verify both correctness and speedup.
2. **Large production-scale grids (multi-thousand CTAs / `4096³` GEMMs):**
   - Use `protocol.timing_fidelity = "sampled_cta"` (with `sample_budget` in `4..64`) and `client.evaluate_symbolic(..., mode="sampled_cta")` to check full-grid safety + representative CTA correctness + calibrated timing in seconds on CPU.
3. **RL training environments & `gpus = 0` Harbor tasks:**
   - Clone or inspect the 4 live-verified MIT-licensed `gpus = 0` Harbor tasks at `https://github.com/theoriclabs/tsim-case-studies/tree/main/harbor-tsim-template` and load the full RL skill at `https://sim.theoric.com/skills/tsim-kernel-rl/SKILL.md`.

---

## Step 4 — Essential Wire & Sandbox Rules (Avoid Common 422 / Compile Errors)

1. **`buffers` is ALWAYS a JSON object map, never an array:** `{"x": {"blob_ref": "sha256:...", "dtype": "fp32", "shape": [1024], "access": "ro"}, "out": {"dtype": "fp32", "shape": [1024], "access": "wo"}}`.
2. **`LaunchArg` & `DType` rules:**
   - Valid `LaunchArg` forms: `"buf:<name>"`, `{"i64": n}`, `{"u64": n}` (`{"i32": n}` / `{"u32": n}` aliases accepted), `{"f32": v}`, `{"f64": v}`, `{"bytes_ref": "sha256:...", "align": 16}`, `{"tensor_map": {"blob_ref": "sha256:...", "base_buf": "<name>", "align": 64}}`.
   - Valid `dtype` values: `fp16`, `bf16`, `fp32`, `fp64`, `fp8_e4m3`, `fp8_e5m2`, `int8`, `int32`, `int64`, `uint8` (use `"int32"`, never `"i32"`).
3. **Offline CPU compiler sandbox (`POST /v2/compile`):**
   - **CUDA C++:** System/CUDA `#include <...>` headers only (inline local `#include "..."` helpers, or compile locally and upload the `.cubin` via `client.ensure_blob_file(...)`).
   - **Triton 3.9:** Top-level module may contain only safe imports (`triton`, `triton.language`, `math`, `typing`), constants, and `@triton.jit` functions — use `extract_triton_source()`. Always pass `triton_signature` and launch with `block: [num_warps * 32, 1, 1]` (default `[128, 1, 1]`).
4. **Fail-closed statuses & refusals:**
   - `compile_error` → fix syntax/flags from `ptxas_log` / `error`.
   - `runtime_error` / `timeout` → real OOB access, data race (`race_fault`), barrier deadlock, or Blackwell TMEM leak.
   - `numerical_mismatch` → inspect `correctness.max_abs_err` / `max_rel_err`; never claim speedup on failing math.
   - `refused` → inspect `refusal.code` (`CONCRETE_INPUTS_REQUIRED`, `UNSUPPORTED_OPCODE`, `PAYLOAD_LIMIT_EXCEEDED`, `UNSUPPORTED_EXECUTION_SCOPE`). If `CONCRETE_INPUTS_REQUIRED`, attach concrete routing/index tensor blobs and retry; never fabricate timing.
5. **Workload logging & commercial ZDR:** Free API access logs and retains authenticated workload requests, responses, and artifacts to operate, debug, and improve TSim. For Zero Data Retention (ZDR), custom retention, or dedicated VPC-peered endpoints under commercial terms, contact `harsh@theoric.com` before submitting proprietary kernels.

---

## Companion Skills & Full References

- **Inference Kernel Optimization Loop:** `https://sim.theoric.com/skills/tsim-inference/SKILL.md`
- **Kernel-Writing RL Environment (GRPO/PPO/RLVR):** `https://sim.theoric.com/skills/tsim-kernel-rl/SKILL.md`
- **Full Wire Specification:** `https://sim.theoric.com/llms-full.txt`
- **OpenAPI 3.1 Schema:** `https://api.sim.theoric.com/openapi.json`
- **Reproducible Case Studies & `gpus = 0` Harbor Templates:** `https://github.com/theoriclabs/tsim-case-studies`
- **Manage / Revoke API Keys:** `https://sim.theoric.com/keys`
