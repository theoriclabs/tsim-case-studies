// Optimized solution: 256 threads/CTA, float4 vectorized loads/stores across the 1024-element CTA tile
// with fast hardware exponential (__expf) and clean scalar tail handling.
#define TSIM_BLOCK_X 256

#include <math.h>

__device__ __forceinline__ float silu_fast(float g) {
    return g / (1.0f + __expf(-g));
}

extern "C" __global__ void fused_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    long long n
) {
    long long tile_base = (long long)blockIdx.x * 1024LL;
    if ((n & 1023LL) == 0) {
        long long vidx = (tile_base >> 2) + threadIdx.x;
        float4 g = reinterpret_cast<const float4*>(gate)[vidx];
        float4 u = reinterpret_cast<const float4*>(up)[vidx];
        reinterpret_cast<float4*>(out)[vidx] = make_float4(
            silu_fast(g.x) * u.x,
            silu_fast(g.y) * u.y,
            silu_fast(g.z) * u.z,
            silu_fast(g.w) * u.w
        );
    } else {
        for (int c = threadIdx.x; c < 1024; c += 256) {
            long long i = tile_base + c;
            if (i < n) {
                out[i] = silu_fast(gate[i]) * up[i];
            }
        }
    }
}
