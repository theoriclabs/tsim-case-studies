# Task: Optimize Triton 3.x Row Softmax for NVIDIA B200 (`sm_100a`, CPU AOT-Compiled)

Optimize `/workspace/kernel.py` (pure Python `@triton.jit`, compiled AOT on CPU via TSim `POST /v2/compile`) to minimize calibrated latency on NVIDIA B200 SXM (`nvidia/b200_sxm`) while preserving numerical accuracy across arbitrary odd row widths.

## Required Kernel Signature

```python
import triton
import triton.language as tl

TSIM_NUM_WARPS = 4  # power of 2 in {1, 2, 4, 8, 16}

@triton.jit
def row_softmax(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    ...
```

For each row `r = tl.program_id(0)` and column `c in [0, n_cols)`:
- `m = max_j x[r, j]`
- `out[r, c] = exp(x[r, c] - m) / sum_j exp(x[r, j] - m)`

## Verification & Scoring

1. **Stage 1 (Concrete small + odd/tail shapes):** `(5, 77)` (`BLOCK_SIZE = 128`) and `(8, 257)` (`BLOCK_SIZE = 512`) must pass `allclose` (`rtol = 1e-4`, `atol = 1e-4`) with zero NaNs or out-of-bounds accesses.
2. **Stage 2 (Production shape `(1024, 4096)`, `BLOCK_SIZE = 4096`, `16 MiB`/tensor):** Must pass full-grid `symbolic_verification` (`sampled_cta`) against the starter Triton cubin and beat the starter baseline's calibrated `latency_us`.
