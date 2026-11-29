
extern "C" __global__ void __launch_bounds__(512) fused_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    unsigned long long n)
{
    unsigned long long vecs = n >> 2;
    unsigned long long i = (unsigned long long)blockIdx.x * 512 + threadIdx.x;
    if (i < vecs) {
        float4 g = reinterpret_cast<const float4*>(gate)[i];
        float4 u = reinterpret_cast<const float4*>(up)[i];
        float4 y;
        y.x = (g.x / (1.0f + __expf(-g.x))) * u.x;
        y.y = (g.y / (1.0f + __expf(-g.y))) * u.y;
        y.z = (g.z / (1.0f + __expf(-g.z))) * u.z;
        y.w = (g.w / (1.0f + __expf(-g.w))) * u.w;
        reinterpret_cast<float4*>(out)[i] = y;
    }
}
