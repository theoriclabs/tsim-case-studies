// Example custom CUDA kernel for trying TSim CPU vs Modal GPU side-by-side:
//   modal run 01-inference-optimization/modal_compare.py \
//     --chip h200 \
//     --cu 01-inference-optimization/examples/custom_rmsnorm.cu \
//     --spec 01-inference-optimization/examples/custom_rmsnorm.spec.json
//
// Try changing blockDim.x (e.g. 128, 256, 512 in custom_rmsnorm.spec.json) or
// switching between scalar loads and float4 loads, then re-run to watch both
// TSim's simulated latency + stall profile and Modal's 32 ns CUPTI timing track together.

#include <cuda_runtime.h>
#include <math.h>

extern "C" __global__ void custom_fused_res_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ res,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned long long row = blockIdx.x;
    if (row >= rows) return;

    const float4* x4 = reinterpret_cast<const float4*>(x + row * cols);
    const float4* r4 = reinterpret_cast<const float4*>(res + row * cols);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out + row * cols);
    unsigned long long cols4 = cols >> 2;

    float sum_sq = 0.0f;
    for (unsigned long long c = threadIdx.x; c < cols4; c += blockDim.x) {
        float4 xv = x4[c];
        float4 rv = r4[c];
        float4 s = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
        o4[c] = s;
        sum_sq += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, offset);
    }

    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    int num_warps = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        total = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, offset);
        }
        if (lane == 0) warp_sums[0] = rsqrtf(total / static_cast<float>(cols) + 1e-6f);
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    for (unsigned long long c = threadIdx.x; c < cols4; c += blockDim.x) {
        float4 s = o4[c];
        float4 wv = w4[c];
        o4[c] = make_float4(
            s.x * inv_rms * wv.x,
            s.y * inv_rms * wv.y,
            s.z * inv_rms * wv.z,
            s.w * inv_rms * wv.w
        );
    }
}
