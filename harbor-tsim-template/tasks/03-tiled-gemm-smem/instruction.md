# Task: Optimize Shared-Memory Tiled FP32 GEMM for NVIDIA B200 (`sm_100a`)

Optimize `/workspace/kernel.cu` to minimize calibrated latency on NVIDIA B200 SXM (`nvidia/b200_sxm`) while preserving numerical accuracy and barrier/memory safety across arbitrary non-power-of-2 shapes.

## Required Kernel ABI

```cuda
extern "C" __global__ void tiled_gemm_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    long long M,
    long long N,
    long long K
);
```

Computes `C[row, col] = sum_{k=0}^{K-1} A[row, k] * B[k, col]` in row-major order.

## Launch Contract

Optional top-level macros in `/workspace/kernel.cu`:
- `#define TSIM_TILE_M <int>` (default `16`)
- `#define TSIM_TILE_N <int>` (default `16`)
- `#define TSIM_BLOCK_X <int>` (default `16`)
- `#define TSIM_BLOCK_Y <int>` (default `16`)
- Grid is `[ceil(N / TSIM_TILE_N), ceil(M / TSIM_TILE_M), 1]`, block is `[TSIM_BLOCK_X, TSIM_BLOCK_Y, 1]`.

## Verification & Scoring

1. **Stage 1 (Concrete odd/non-power-of-2 shapes):** `(19, 23, 37)` and `(35, 33, 65)` must pass `allclose` (`rtol = 1e-3`, `atol = 1e-3`) with zero shared-memory races or out-of-bounds accesses.
2. **Stage 2 (Production shape `(1024, 1024, 64)`, `1,024` CTAs):** Must pass full-grid `symbolic_verification` (`sampled_cta`) against the starter cubin and beat the starter baseline's calibrated `latency_us`.
