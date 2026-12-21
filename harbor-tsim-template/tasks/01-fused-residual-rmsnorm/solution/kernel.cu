// Optimized solution: 256 threads/CTA, float4 vectorized global loads/stores,
// single-pass register-cached residual sum (zero second global read of x/residual for hidden <= 4096),
// and hierarchical warp-shuffle reduction.
#define TSIM_BLOCK_X 256

#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float warp_reduce_sum(float v) {
    unsigned mask = 0xffffffffu;
    v += __shfl_down_sync(mask, v, 16);
    v += __shfl_down_sync(mask, v, 8);
    v += __shfl_down_sync(mask, v, 4);
    v += __shfl_down_sync(mask, v, 2);
    v += __shfl_down_sync(mask, v, 1);
    return v;
}

extern "C" __global__ void fused_residual_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ out,
    float* __restrict__ residual_out,
    long long rows,
    long long hidden,
    float eps
) {
    long long row = (long long)blockIdx.x;
    if (row >= rows) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    long long base = row * hidden;
    const float* x_row = x + base;
    const float* r_row = residual + base;
    float* ro_row = residual_out + base;
    float* o_row = out + base;

    float sq_sum = 0.0f;
    // Device tensor base addresses are 256-byte aligned; row alignment only requires hidden % 4 == 0.
    bool vec4_ok = ((hidden & 3LL) == 0);

    // Register-cache up to 4 float4 vectors per thread (4096 floats/row at 256 threads/CTA).
    float4 h_cache[4];
    bool cached = vec4_ok && (hidden <= 4096);

    if (cached) {
        long long n4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* r4 = reinterpret_cast<const float4*>(r_row);
        float4* ro4 = reinterpret_cast<float4*>(ro_row);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            long long i = (long long)k * 256 + tid;
            if (i < n4) {
                float4 xv = x4[i];
                float4 rv = r4[i];
                float4 hv = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
                h_cache[k] = hv;
                ro4[i] = hv;
                sq_sum = fmaf(hv.x, hv.x, sq_sum);
                sq_sum = fmaf(hv.y, hv.y, sq_sum);
                sq_sum = fmaf(hv.z, hv.z, sq_sum);
                sq_sum = fmaf(hv.w, hv.w, sq_sum);
            }
        }
    } else if (vec4_ok) {
        long long n4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* r4 = reinterpret_cast<const float4*>(r_row);
        float4* ro4 = reinterpret_cast<float4*>(ro_row);
        for (long long i = tid; i < n4; i += 256) {
            float4 xv = x4[i];
            float4 rv = r4[i];
            float4 hv = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
            ro4[i] = hv;
            sq_sum = fmaf(hv.x, hv.x, sq_sum);
            sq_sum = fmaf(hv.y, hv.y, sq_sum);
            sq_sum = fmaf(hv.z, hv.z, sq_sum);
            sq_sum = fmaf(hv.w, hv.w, sq_sum);
        }
    } else {
        for (long long c = tid; c < hidden; c += 256) {
            float h = x_row[c] + r_row[c];
            ro_row[c] = h;
            sq_sum = fmaf(h, h, sq_sum);
        }
    }

    __shared__ float warp_sums[8];
    float wsum = warp_reduce_sum(sq_sum);
    if (lane == 0) warp_sums[warp] = wsum;
    __syncthreads();

    __shared__ float inv_rms_s;
    if (warp == 0) {
        float v = (lane < 8) ? warp_sums[lane] : 0.0f;
        float total = warp_reduce_sum(v);
        if (lane == 0) {
            inv_rms_s = rsqrtf(total / (float)hidden + eps);
        }
    }
    __syncthreads();

    float inv_rms = inv_rms_s;
    if (cached) {
        long long n4 = hidden >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* o4 = reinterpret_cast<float4*>(o_row);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            long long i = (long long)k * 256 + tid;
            if (i < n4) {
                float4 hv = h_cache[k];
                float4 wv = w4[i];
                o4[i] = make_float4(
                    hv.x * inv_rms * wv.x,
                    hv.y * inv_rms * wv.y,
                    hv.z * inv_rms * wv.z,
                    hv.w * inv_rms * wv.w
                );
            }
        }
    } else if (vec4_ok) {
        long long n4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* r4 = reinterpret_cast<const float4*>(r_row);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* o4 = reinterpret_cast<float4*>(o_row);
        for (long long i = tid; i < n4; i += 256) {
            float4 xv = x4[i];
            float4 rv = r4[i];
            float4 wv = w4[i];
            o4[i] = make_float4(
                (xv.x + rv.x) * inv_rms * wv.x,
                (xv.y + rv.y) * inv_rms * wv.y,
                (xv.z + rv.z) * inv_rms * wv.z,
                (xv.w + rv.w) * inv_rms * wv.w
            );
        }
    } else {
        for (long long c = tid; c < hidden; c += 256) {
            float h = x_row[c] + r_row[c];
            o_row[c] = h * inv_rms * weight[c];
        }
    }
}
