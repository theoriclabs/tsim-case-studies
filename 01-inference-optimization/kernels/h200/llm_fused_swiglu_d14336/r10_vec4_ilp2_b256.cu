
extern "C" __global__ void __launch_bounds__(256) fused_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    unsigned long long n)
{
    unsigned long long vecs = n >> 2;
    unsigned long long base = ((unsigned long long)blockIdx.x * 2) * 256 + threadIdx.x;
    float4 gs[2], us[2];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        unsigned long long i = base + (unsigned long long)k * 256;
        if (i < vecs) {
            gs[k] = reinterpret_cast<const float4*>(gate)[i];
            us[k] = reinterpret_cast<const float4*>(up)[i];
        }
    }
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        unsigned long long i = base + (unsigned long long)k * 256;
        if (i < vecs) {
            float4 g = gs[k], u = us[k], y;
            y.x = (g.x * __frcp_rn(1.0f + __expf(-g.x))) * u.x;
            y.y = (g.y * __frcp_rn(1.0f + __expf(-g.y))) * u.y;
            y.z = (g.z * __frcp_rn(1.0f + __expf(-g.z))) * u.z;
            y.w = (g.w * __frcp_rn(1.0f + __expf(-g.w))) * u.w;
            reinterpret_cast<float4*>(out)[i] = y;
        }
    }
}
