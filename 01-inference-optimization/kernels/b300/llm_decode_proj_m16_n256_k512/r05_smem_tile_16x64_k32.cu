
extern "C" __global__ void proj_gemm_nt(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    unsigned long long M,
    unsigned long long N,
    unsigned long long K)
{
    constexpr int BM = 16;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int BX = 32;
    constexpr int COLS_PER_T = 2;
    __shared__ float As[BM][BK + 1];
    __shared__ float Bs[BN][BK + 1];
    int tid = threadIdx.y * BX + threadIdx.x;
    constexpr int nthreads = BX * 16;
    unsigned long long row0 = (unsigned long long)blockIdx.y * BM;
    unsigned long long col0 = (unsigned long long)blockIdx.x * BN;
    float acc[COLS_PER_T];
    #pragma unroll
    for (int c = 0; c < COLS_PER_T; ++c) acc[c] = 0.0f;
    for (unsigned long long k0 = 0; k0 < K; k0 += BK) {
        for (int i = tid; i < BM * BK; i += nthreads) {
            int r = i / BK, c = i % BK;
            As[r][c] = (row0 + r < M && k0 + c < K) ? A[(row0 + r) * K + k0 + c] : 0.0f;
        }
        for (int i = tid; i < BN * BK; i += nthreads) {
            int r = i / BK, c = i % BK;
            Bs[r][c] = (col0 + r < N && k0 + c < K) ? B[(col0 + r) * K + k0 + c] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float av = As[threadIdx.y][kk];
            #pragma unroll
            for (int c = 0; c < COLS_PER_T; ++c) {
                int lc = threadIdx.x + c * BX;
                acc[c] = fmaf(av, Bs[lc][kk], acc[c]);
            }
        }
        __syncthreads();
    }
    unsigned long long row = row0 + threadIdx.y;
    if (row < M) {
        #pragma unroll
        for (int c = 0; c < COLS_PER_T; ++c) {
            unsigned long long col = col0 + threadIdx.x + c * BX;
            if (col < N) C[row * N + col] = acc[c];
        }
    }
}
