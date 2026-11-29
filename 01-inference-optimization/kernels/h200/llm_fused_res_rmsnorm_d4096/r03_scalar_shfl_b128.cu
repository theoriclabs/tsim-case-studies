
#include <math.h>
extern "C" __global__ void fused_res_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ res,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols)
{
    unsigned long long r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * cols;
    const float* rr = res + r * cols;
    float* yr = out + r * cols;
    float sq = 0.0f;
    for (unsigned long long c = threadIdx.x; c < cols; c += 128) {
        float v = xr[c] + rr[c];
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    float tot = (threadIdx.x < (128 / 32)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1)
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)cols + 1e-6f);
    }
    __syncthreads();
    float inv = smem[0];
    for (unsigned long long c = threadIdx.x; c < cols; c += 128) {
        yr[c] = (xr[c] + rr[c]) * inv * w[c];
    }
}
