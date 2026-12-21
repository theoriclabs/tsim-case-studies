# Task: Optimize Fused Residual Add + RMSNorm for NVIDIA B200 (`sm_100a`)

Optimize `/workspace/kernel.cu` to minimize calibrated execution latency on NVIDIA B200 SXM (`nvidia/b200_sxm`) while preserving numerical accuracy and memory/synchronization safety across all shapes.

## Required Kernel ABI

Keep the exact C linkage, symbol name, and parameter order:

```cuda
extern "C" __global__ void fused_residual_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ out,
    float* __restrict__ residual_out,
    long long rows,
    long long hidden,
    float eps
);
```

For every row `r in [0, rows)` and column `c in [0, hidden)`:
- `h[r, c] = x[r, c] + residual[r, c]`
- `residual_out[r, c] = h[r, c]`
- `rms[r] = sqrt((1 / hidden) * sum_{j=0}^{hidden-1} h[r, j]^2 + eps)`
- `out[r, c] = (h[r, c] / rms[r]) * weight[c]`

## Launch Contract

The verifier launches one thread block per row (`grid = [rows, 1, 1]`, `block = [256, 1, 1]`, unless you specify `#define TSIM_BLOCK_X <threads>` as a top-level macro between `32` and `1024`, multiple of `32`).

## Verification & Scoring

1. **Stage 1 (Concrete small + odd/tail shapes):** `(4, 77)` and `(8, 257)` must pass `allclose` (`rtol = 1e-4`, `atol = 1e-4`) on both `out` and `residual_out` with zero NaNs, races, or out-of-bounds accesses.
2. **Stage 2 (Production shape `(4096, 4096)`):** Must pass full-grid symbolic safety + `sampled_cta` verification against the reference binary and beat the starter baseline's calibrated `latency_us`.
3. You may run `python3 /tests/grade.py --candidate /workspace/kernel.cu --baseline /opt/baseline/kernel.cu` at any time to inspect calibrated timing and per-PC SASS stall hotspots.
