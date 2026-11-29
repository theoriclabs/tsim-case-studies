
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
    const float4* xr = reinterpret_cast<const float4*>(x + r * cols);
    const float4* rr = reinterpret_cast<const float4*>(res + r * cols);
    const float4* wr = reinterpret_cast<const float4*>(w);
    float4* yr = reinterpret_cast<float4*>(out + r * cols);
    unsigned long long vecs = cols >> 2;
    float sq = 0.0f;
    for (unsigned long long i = threadIdx.x; i < vecs; i += 512) {
        float4 xv = xr[i];
        float4 rv = rr[i];
        float a = xv.x + rv.x, b = xv.y + rv.y, c = xv.z + rv.z, d = xv.w + rv.w;
        sq += a * a + b * b + c * c + d * d;
    }
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    float tot = (threadIdx.x < (512 / 32)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1)
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)cols + 1e-6f);
    }
    __syncthreads();
    float inv = smem[0];
    for (unsigned long long i = threadIdx.x; i < vecs; i += 512) {
        float4 xv = xr[i];
        float4 rv = rr[i];
        float4 wv = wr[i];
        float4 yv;
        yv.x = (xv.x + rv.x) * inv * wv.x;
        yv.y = (xv.y + rv.y) * inv * wv.y;
        yv.z = (xv.z + rv.z) * inv * wv.z;
        yv.w = (xv.w + rv.w) * inv * wv.w;
        yr[i] = yv;
    }
}
