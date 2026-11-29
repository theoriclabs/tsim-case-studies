
extern "C" __global__ void __launch_bounds__(128) proj_gemm_nt(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    unsigned long long M,
    unsigned long long N,
    unsigned long long K)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    unsigned long long col = (unsigned long long)blockIdx.x * 4 + wid;
    if (col >= N) return;
    const float4* brow = reinterpret_cast<const float4*>(B + col * K);
    unsigned long long kv = K >> 2;
    float acc[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    for (unsigned long long k = lane; k < kv; k += 32) {
        float4 bv = __ldg(&brow[k]);
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if ((unsigned long long)r < M) {
                float4 av = reinterpret_cast<const float4*>(A + (unsigned long long)r * K)[k];
                acc[r] = fmaf(av.x, bv.x, acc[r]);
                acc[r] = fmaf(av.y, bv.y, acc[r]);
                acc[r] = fmaf(av.z, bv.z, acc[r]);
                acc[r] = fmaf(av.w, bv.w, acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        if ((unsigned long long)r < M) {
            float v = acc[r];
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) C[(unsigned long long)r * N + col] = v;
        }
    }
}
