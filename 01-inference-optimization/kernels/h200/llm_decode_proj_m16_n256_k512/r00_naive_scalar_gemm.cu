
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
    float acc = 0.0f;
    const float* ar = A + row * K;
    const float* br = B + col * K;
    for (unsigned long long k = 0; k < K; ++k) {
        acc += ar[k] * br[k];
    }
    C[row * N + col] = acc;
}
