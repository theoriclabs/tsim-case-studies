# Task: Optimize Fused SwiGLU Activation for NVIDIA B200 (`sm_100a`)

Optimize `/workspace/kernel.cu` to minimize calibrated latency on NVIDIA B200 SXM (`nvidia/b200_sxm`) while preserving numerical accuracy across arbitrary (including non-multiple-of-4) tensor sizes.

## Required Kernel ABI

```cuda
extern "C" __global__ void fused_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    long long n
);
```

For every index `i in [0, n)`:
- `out[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i]`

## Launch Contract

Each thread block owns a contiguous 1,024-element tile (`grid = [ceil(n / 1024), 1, 1]`).
Optional top-level macro in `/workspace/kernel.cu`:
- `#define TSIM_BLOCK_X <threads>` (multiple of 32 in `[32, 1024]`, default `256`)

## Verification & Scoring

1. **Stage 1 (Concrete small + odd/tail shapes):** `N = 131` and `N = 1,029` must pass `allclose` (`rtol = 1e-4`, `atol = 1e-4`) with zero NaNs or out-of-bounds accesses.
2. **Stage 2 (Production shape `N = 4,194,304`, `4,096` CTAs, `16 MiB`/tensor):** Must pass full-grid `symbolic_verification` (`sampled_cta`) against the reference cubin and beat the starter baseline's calibrated `latency_us`.
