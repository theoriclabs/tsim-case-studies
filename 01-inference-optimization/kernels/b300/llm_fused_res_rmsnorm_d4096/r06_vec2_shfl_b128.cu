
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
    const float2* xr = reinterpret_cast<const float2*>(x + r * cols);
    const float2* rr = reinterpret_cast<const float2*>(res + r * cols);
    const float2* wr = reinterpret_cast<const float2*>(w);
    float2* yr = reinterpret_cast<float2*>(out + r * cols);
    unsigned long long vecs = cols >> 1;
    float sq = 0.0f;
    for (unsigned long long i = threadIdx.x; i < vecs; i += 128) {
        float2 xv = xr[i];
        float2 rv = rr[i];
        float a = xv.x + rv.x;
        float b = xv.y + rv.y;
        sq += a * a + b * b;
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
    for (unsigned long long i = threadIdx.x; i < vecs; i += 128) {
        float2 xv = xr[i];
        float2 rv = rr[i];
        float2 wv = wr[i];
        float2 yv;
        yv.x = (xv.x + rv.x) * inv * wv.x;
        yv.y = (xv.y + rv.y) * inv * wv.y;
        yr[i] = yv;
    }
}
