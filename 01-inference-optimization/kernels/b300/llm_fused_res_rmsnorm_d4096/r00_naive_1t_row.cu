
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
    if (r >= rows || threadIdx.x != 0) return;
    const float* xr = x + r * cols;
    const float* rr = res + r * cols;
    float* yr = out + r * cols;
    float sq = 0.0f;
    for (unsigned long long c = 0; c < cols; ++c) {
        float v = xr[c] + rr[c];
        sq += v * v;
    }
    float inv = rsqrtf(sq / (float)cols + 1e-6f);
    for (unsigned long long c = 0; c < cols; ++c) {
        yr[c] = (xr[c] + rr[c]) * inv * w[c];
    }
}
