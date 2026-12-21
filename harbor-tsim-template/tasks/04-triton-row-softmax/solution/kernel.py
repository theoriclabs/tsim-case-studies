# Optimized solution: 8-warp Triton 3.x row softmax with register-friendly
# warp partitioning over 4,096-element rows (native MUFU.EX2 lowering via tl.exp).
import triton
import triton.language as tl

TSIM_NUM_WARPS = 8


@triton.jit
def row_softmax(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    offs = row * n_cols + cols
    x = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))
    x_max = tl.max(x, axis=0)
    num = tl.exp(x - x_max)
    num = tl.where(mask, num, 0.0)
    denom = tl.sum(num, axis=0)
    tl.store(out_ptr + offs, num / denom, mask=mask)
