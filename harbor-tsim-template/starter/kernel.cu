// Starter baseline: intentionally naive 1-warp (32-thread) scalar two-pass kernel.
// Reads x and residual twice from global memory and reduces serially on lane 0.
#define TSIM_BLOCK_X 32

#include <math.h>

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

    __shared__ float partial[32];
    int tid = threadIdx.x;
    long long base = row * hidden;

    float sq_sum = 0.0f;
    for (long long c = tid; c < hidden; c += 32) {
        float h = x[base + c] + residual[base + c];
        residual_out[base + c] = h;
        sq_sum += h * h;
    }
    partial[tid] = sq_sum;
    __syncthreads();

    __shared__ float inv_rms_s;
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < 32; ++i) {
            total += partial[i];
        }
        inv_rms_s = rsqrtf(total / (float)hidden + eps);
    }
    __syncthreads();

    float inv_rms = inv_rms_s;
    for (long long c = tid; c < hidden; c += 32) {
        float h = x[base + c] + residual[base + c];
        out[base + c] = h * inv_rms * weight[c];
    }
}
