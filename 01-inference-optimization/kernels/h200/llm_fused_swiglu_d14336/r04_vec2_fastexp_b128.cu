
extern "C" __global__ void fused_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    unsigned long long n)
{
    unsigned long long vecs = n >> 1;
    unsigned long long i = (unsigned long long)blockIdx.x * 128 + threadIdx.x;
    if (i < vecs) {
        float2 g = reinterpret_cast<const float2*>(gate)[i];
        float2 u = reinterpret_cast<const float2*>(up)[i];
        float2 y;
        y.x = (g.x / (1.0f + __expf(-g.x))) * u.x;
        y.y = (g.y / (1.0f + __expf(-g.y))) * u.y;
        reinterpret_cast<float2*>(out)[i] = y;
    }
}
