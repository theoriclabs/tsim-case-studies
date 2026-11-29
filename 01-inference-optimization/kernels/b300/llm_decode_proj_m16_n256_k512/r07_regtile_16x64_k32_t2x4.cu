
extern "C" __global__ void __launch_bounds__(128) proj_gemm_nt(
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
    constexpr int TM = 2;
    constexpr int TN = 4;
    __shared__ float As[BM][BK + 4];
    __shared__ float Bs[BN][BK + 4];
    int tid = threadIdx.y * 16 + threadIdx.x;
    constexpr int NT = 128;
    unsigned long long row0 = (unsigned long long)blockIdx.y * BM;
    unsigned long long col0 = (unsigned long long)blockIdx.x * BN;
    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    constexpr int BKV = BK / 4;
    for (unsigned long long k0 = 0; k0 < K; k0 += BK) {
        for (int iv = tid; iv < BM * BKV; iv += NT) {
            int r = iv / BKV;
            int cv = iv % BKV;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (row0 + r < M && k0 + cv * 4 < K)
                v = reinterpret_cast<const float4*>(A + (row0 + r) * K + k0)[cv];
            As[r][cv * 4 + 0] = v.x; As[r][cv * 4 + 1] = v.y;
            As[r][cv * 4 + 2] = v.z; As[r][cv * 4 + 3] = v.w;
        }
        for (int iv = tid; iv < BN * BKV; iv += NT) {
            int r = iv / BKV;
            int cv = iv % BKV;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (col0 + r < N && k0 + cv * 4 < K)
                v = reinterpret_cast<const float4*>(B + (col0 + r) * K + k0)[cv];
            Bs[r][cv * 4 + 0] = v.x; Bs[r][cv * 4 + 1] = v.y;
            Bs[r][cv * 4 + 2] = v.z; Bs[r][cv * 4 + 3] = v.w;
        }
        __syncthreads();
        #pragma unroll 8
        for (int kk = 0; kk < BK; ++kk) {
            float a_reg[TM];
            float b_reg[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) a_reg[i] = As[threadIdx.y * TM + i][kk];
            #pragma unroll
            for (int j = 0; j < TN; ++j) b_reg[j] = Bs[threadIdx.x * TN + j][kk];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        unsigned long long gr = row0 + threadIdx.y * TM + i;
        if (gr < M) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                unsigned long long gc = col0 + threadIdx.x * TN + j;
                if (gc < N) C[gr * N + gc] = acc[i][j];
            }
        }
    }
}
