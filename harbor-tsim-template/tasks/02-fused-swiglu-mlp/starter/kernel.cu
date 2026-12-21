// Starter baseline: naive 1-warp (32-thread) scalar loop over a uniform 1024-element CTA tile.
#define TSIM_BLOCK_X 32

#include <math.h>

extern "C" __global__ void fused_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    long long n
) {
    long long tile_base = (long long)blockIdx.x * 1024LL;
    for (int c = threadIdx.x; c < 1024; c += 32) {
        long long i = tile_base + c;
        if (i < n) {
            float g = gate[i];
            float u = up[i];
            float silu = g / (1.0f + expf(-g));
            out[i] = silu * u;
        }
    }
}
