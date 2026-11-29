
extern "C" __global__ void proj_gemm_nt(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    unsigned long long M,
    unsigned long long N,
    unsigned long long K)
{
    unsigned long long col = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = (unsigned long long)blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    const float4* ar = reinterpret_cast<const float4*>(A + row * K);
    const float4* br = reinterpret_cast<const float4*>(B + col * K);
    unsigned long long kv = K >> 2;
    float acc = 0.0f;
    for (unsigned long long k = 0; k < kv; ++k) {
        float4 a = ar[k];
        float4 b = br[k];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    C[row * N + col] = acc;
}
