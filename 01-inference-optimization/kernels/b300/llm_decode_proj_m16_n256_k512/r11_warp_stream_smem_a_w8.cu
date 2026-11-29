
extern "C" __global__ void __launch_bounds__(256) proj_gemm_nt(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    unsigned long long M,
    unsigned long long N,
    unsigned long long K)
{
    __shared__ float2 As[16][32];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    unsigned long long col = (unsigned long long)blockIdx.x * 8 + wid;
    float acc[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

    for (unsigned long long k0 = 0; k0 < K; k0 += 64) {
        // 256 threads cooperatively load 16*32 = 512 float2 elements (2 loads/thread)
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = tid + pass * 256;
            int r = idx >> 5;
            int c2 = idx & 31;
            float2 v = make_float2(0.0f, 0.0f);
            if ((unsigned long long)r < M && k0 + (unsigned long long)c2 * 2 < K) {
                v = reinterpret_cast<const float2*>(A + (unsigned long long)r * K + k0)[c2];
            }
            As[r][c2] = v;
        }
        __syncthreads();
        if (col < N) {
            float2 bv = reinterpret_cast<const float2*>(B + col * K + k0)[lane];
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                float2 av = As[r][lane];
                acc[r] = fmaf(av.x, bv.x, acc[r]);
                acc[r] = fmaf(av.y, bv.y, acc[r]);
            }
        }
        __syncthreads();
    }
    if (col < N) {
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
}
