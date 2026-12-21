// Optimized solution: 32x32 output tile per CTA with 16x16 threads (2x2 register blocking)
// and 16-wide K shared-memory staging with bank-conflict-free padding (+1 stride).
#define TSIM_TILE_M 32
#define TSIM_TILE_N 32
#define TSIM_BLOCK_X 16
#define TSIM_BLOCK_Y 16

extern "C" __global__ void tiled_gemm_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    long long M,
    long long N,
    long long K
) {
    __shared__ float As[32][17];
    __shared__ float Bs[16][33];

    int tx = threadIdx.x;  // 0..15
    int ty = threadIdx.y;  // 0..15
    long long row0 = (long long)blockIdx.y * 32 + ty * 2;
    long long col0 = (long long)blockIdx.x * 32 + tx * 2;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    for (long long kt = 0; kt < K; kt += 16) {
        // Load 32x16 tile of A (2 rows per thread)
        long long a_col = kt + tx;
        long long a_r0 = (long long)blockIdx.y * 32 + ty;
        long long a_r1 = a_r0 + 16;
        As[ty][tx] = (a_r0 < M && a_col < K) ? A[a_r0 * K + a_col] : 0.0f;
        As[ty + 16][tx] = (a_r1 < M && a_col < K) ? A[a_r1 * K + a_col] : 0.0f;

        // Load 16x32 tile of B (2 cols per thread)
        long long b_row = kt + ty;
        long long b_c0 = (long long)blockIdx.x * 32 + tx;
        long long b_c1 = b_c0 + 16;
        Bs[ty][tx] = (b_row < K && b_c0 < N) ? B[b_row * N + b_c0] : 0.0f;
        Bs[ty][tx + 16] = (b_row < K && b_c1 < N) ? B[b_row * N + b_c1] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a0 = As[ty * 2][k];
            float a1 = As[ty * 2 + 1][k];
            float b0 = Bs[k][tx * 2];
            float b1 = Bs[k][tx * 2 + 1];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }

        __syncthreads();
    }

    if (row0 < M && col0 < N) C[row0 * N + col0] = c00;
    if (row0 < M && col0 + 1 < N) C[row0 * N + col0 + 1] = c01;
    if (row0 + 1 < M && col0 < N) C[(row0 + 1) * N + col0] = c10;
    if (row0 + 1 < M && col0 + 1 < N) C[(row0 + 1) * N + col0 + 1] = c11;
}
