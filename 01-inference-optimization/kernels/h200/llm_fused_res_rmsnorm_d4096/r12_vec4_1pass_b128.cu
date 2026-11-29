
#include <math.h>
extern "C" __global__ void __launch_bounds__(128) fused_res_rmsnorm(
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
    float4 cache[8];
    int cnt = 0;
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        unsigned long long i = (unsigned long long)threadIdx.x + (unsigned long long)k * 128;
        if (i < vecs) {
            float4 xv = xr[i];
            float4 rv = rr[i];
            float4 s;
            s.x = xv.x + rv.x; s.y = xv.y + rv.y; s.z = xv.z + rv.z; s.w = xv.w + rv.w;
            cache[k] = s;
            sq += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
            cnt = k + 1;
        }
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
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < cnt) {
            unsigned long long i = (unsigned long long)threadIdx.x + (unsigned long long)k * 128;
            float4 wv = __ldg(&wr[i]);
            float4 s = cache[k];
            float4 yv;
            yv.x = s.x * inv * wv.x;
            yv.y = s.y * inv * wv.y;
            yv.z = s.z * inv * wv.z;
            yv.w = s.w * inv * wv.w;
            yr[i] = yv;
        }
    }
}
