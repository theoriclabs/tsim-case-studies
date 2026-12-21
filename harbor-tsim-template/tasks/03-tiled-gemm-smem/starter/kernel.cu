// Starter baseline: naive global-memory FP32 GEMM over a 32x32 CTA output tile
// (16x16 threads, each computing a 2x2 sub-block directly from global memory with zero shared-memory reuse).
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
    long long row0 = (long long)blockIdx.y * 32 + threadIdx.y * 2;
    long long col0 = (long long)blockIdx.x * 32 + threadIdx.x * 2;
    bool r0_ok = row0 < M;
    bool r1_ok = (row0 + 1) < M;
    bool c0_ok = col0 < N;
    bool c1_ok = (col0 + 1) < N;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    if (r0_ok && r1_ok && c0_ok && c1_ok) {
        const float* a_r0 = A + row0 * K;
        const float* a_r1 = A + (row0 + 1) * K;
        for (long long k = 0; k < K; ++k) {
            float a0 = a_r0[k];
            float a1 = a_r1[k];
            float b0 = B[k * N + col0];
            float b1 = B[k * N + col0 + 1];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        C[row0 * N + col0] = c00;
        C[row0 * N + col0 + 1] = c01;
        C[(row0 + 1) * N + col0] = c10;
        C[(row0 + 1) * N + col0 + 1] = c11;
    } else {
        for (long long k = 0; k < K; ++k) {
            float a0 = r0_ok ? A[row0 * K + k] : 0.0f;
            float a1 = r1_ok ? A[(row0 + 1) * K + k] : 0.0f;
            float b0 = c0_ok ? B[k * N + col0] : 0.0f;
            float b1 = c1_ok ? B[k * N + col0 + 1] : 0.0f;
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        if (r0_ok && c0_ok) C[row0 * N + col0] = c00;
        if (r0_ok && c1_ok) C[row0 * N + col0 + 1] = c01;
        if (r1_ok && c0_ok) C[(row0 + 1) * N + col0] = c10;
        if (r1_ok && c1_ok) C[(row0 + 1) * N + col0 + 1] = c11;
    }
}
