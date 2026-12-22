// ============================================================================
// Prefill path: the same stages for many tokens at once, built on 8x8
// matrix tiles. Token counts are padded to 32 by the caller.
// ============================================================================

// Dequantises 16 consecutive values.
template <int BITS> inline void deq16(device const uchar* w, uint sb, thread float4* o) {
    const float s = sb_s(sb), b = sb_b(sb);
    if (BITS == 8) {
        uint4 q = *(device const uint4*)w;
        UNROLL for (int i = 0; i < 4; ++i) o[i] = float4(as_type<uchar4>(q[i])) * s + b;
    } else {
        uint2 q = *(device const uint2*)w;
        UNROLL for (int i = 0; i < 2; ++i) {
            float4 lo = float4(as_type<uchar4>(q[i] & 0x0f0f0f0fu)), hi = float4(as_type<uchar4>((q[i] >> 4) & 0x0f0f0f0fu));
            o[i * 2] = float4(lo.x, hi.x, lo.y, hi.y) * s + b;
            o[i * 2 + 1] = float4(lo.z, hi.z, lo.w, hi.w) * s + b;
        }
    }
}

// Token embeddings, each written `rep` times in a row. grid = (512, T)
kernel void pf_embed(device const uchar4* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                     device const int* Ids [[buffer(2)]], device float4* X [[buffer(3)]],
                     constant int& rep [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const size_t id = Ids[gid.y];
    const uint sb = SB[id * 32 + gid.x / 16];
    const float4 v = float4(W[id * 512 + gid.x]) * sb_s(sb) + sb_b(sb);
    for (int r = 0; r < rep; ++r) X[((size_t)gid.y * rep + r) * 512 + gid.x] = v;
}

// The embeddings of a picture, over those of its placeholders. grid = (2048, tokens)
kernel void pf_image(device const half* E [[buffer(0)]], device float* X [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    const float v = E[(size_t)gid.y * H + gid.x];
    for (int r = 0; r < 4; ++r) X[((size_t)gid.y * 4 + r) * H + gid.x] = v;
}

// Y[t][row] = X[t] . W[row]; one threadgroup = 32 rows x NS*32 tokens, each
// simdgroup computing 32x32 outputs from shared dequantised weights. K may span
// several segments of SK columns, with RS values from one row to the next.
// BITS 16 = plain bf16 weights.
template <int BITS, int G, int K, int NS, int SK = (K < 2048 ? K : 2048), int RS = SK>
kernel void qmm(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                constant int& M [[buffer(4)]], constant int& xStride [[buffer(5)]], constant int& yStride [[buffer(6)]],
                uint2 tg [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    constexpr int SEG = K / SK, RB = RS * BITS / 8, NG = BITS == 16 ? 0 : SK / G;
    constexpr int PER = 16 / NS;   // float4 items to dequantise per thread and 64 columns
    threadgroup float Wt[64 * 32];   // [column][row]
    simdgroup_float8x8 a[4][4];
    UNROLL for (int i = 0; i < 4; ++i) UNROLL for (int j = 0; j < 4; ++j) a[i][j] = simdgroup_float8x8(0);
    const int tid = sgid * 32 + lane, row0 = tg.x * 32;
    const size_t t0 = (tg.y * NS + sgid) * 32;
    device const float* x = X + t0 * xStride;
    for (int seg = 0; seg < SEG; ++seg) {
        for (int c = 0; c < SK; c += 64) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (int p = 0; p < PER; ++p) {
                const int it = tid * PER + p, r = it / 16, cc = (it % 16) * 4;
                const size_t row = (size_t)seg * M + row0 + r;
                float4 v;
                if (BITS == 16) v = float4(*(device const bfloat4*)(W + row * RB + (c + cc) * 2));
                else {
                    const uint sb = SB[row * NG + c / G];
                    v = float4(*(device const uchar4*)(W + row * RB + c + cc)) * sb_s(sb) + sb_b(sb);
                }
                UNROLL for (int i = 0; i < 4; ++i) Wt[(cc + i) * 32 + r] = v[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int k = 0; k < 64; k += 8) {
                simdgroup_float8x8 w[4], xx;
                UNROLL for (int j = 0; j < 4; ++j) simdgroup_load(w[j], Wt + k * 32 + j * 8, 32);
                UNROLL for (int i = 0; i < 4; ++i) {
                    simdgroup_load(xx, x + i * 8 * xStride + seg * SK + c + k, xStride);
                    UNROLL for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(a[i][j], xx, w[j], a[i][j]);
                }
            }
        }
    }
    device float* y = Y + t0 * yStride + row0;
    UNROLL for (int i = 0; i < 4; ++i)
        UNROLL for (int j = 0; j < 4; ++j) simdgroup_store(a[i][j], y + i * 8 * yStride + j * 8, yStride);
}

// The same for few tokens, TB * 8 per threadgroup. The kernel above gives each
// threadgroup 32 rows, so with few tokens a small matrix keeps only some of the cores
// busy. Here SP simdgroups share the K columns of each of the SEG segments, for RB * 8
// rows. With many tokens it loses, because each block of them reads the weights again.
template <int BITS, int G, int K, int SEG, int RB, int SP, int TB, int POST = kRaw>
kernel void qmm_few(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                    device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                    constant int& M [[buffer(4)]], constant int& xStride [[buffer(5)]], constant int& yStride [[buffer(6)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                    uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int R = RB * 8, N = SEG * SP, KS = K / SP, TT = TB * 8;
    threadgroup float part[N][R][TT];
    const int seg = sgid / SP, row0 = tg.x * R;
    const size_t first = (size_t)seg * M + row0, t0 = (size_t)tg.y * TT;
    simdgroup_float8x8 a[RB * TB];
    UNROLL for (int j = 0; j < RB * TB; ++j) a[j] = simdgroup_float8x8(0);
    tiles<BITS, G, K, KS, RB, TB>(W + first * (K * BITS / 8), SB + (BITS == 16 ? 0 : first * (K / G)), (sgid % SP) * KS,
                                  X + t0 * xStride + seg * K, xStride, lane, a);
    UNROLL for (int j = 0; j < RB; ++j)
        UNROLL for (int b = 0; b < TB; ++b) simdgroup_store(a[j * TB + b], &part[sgid][j * 8][b * 8], TT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = sgid * 32 + lane; i < R * TT; i += nsg * 32) {
        const int r = i / TT, t = i % TT;
        float v = 0;
        UNROLL for (int n = 0; n < N; ++n) v += part[n][r][t];
        if (POST == kHcDown) v = row0 + r < 256 ? silu(v * 0.25f) : 2.0f * sig(v * 0.25f);
        Y[(t0 + t) * yStride + row0 + r] = v;
    }
}

// By rows and tokens per threadgroup, as in Qwen4::loadPipelines().
INST("qmm_wide_16x16", qmm_few<8, 64, 2048, 4, 2, 4, 2>)
INST("qmm_wide_16x32", qmm_few<8, 64, 2048, 4, 2, 4, 4>)
INST("qmm_hcdown_16x16", qmm_few<8, 64, 2048, 4, 2, 4, 2, kHcDown>)
INST("qmm_hcdown_16x8", qmm_few<8, 64, 2048, 4, 2, 4, 1, kHcDown>)
INST("qmm_oproj_16x16", qmm_few<8, 64, 2048, 2, 2, 4, 2>)
INST("qmm_oproj_16x8", qmm_few<8, 64, 2048, 2, 2, 4, 1>)
INST("qmm_proj_32x8", qmm_few<8, 64, 2048, 1, 4, 4, 1>)
INST("qmm_wide_16x8", qmm_few<8, 64, 2048, 4, 2, 4, 1>)
INST("qmm_up_16x8", qmm_few<8, 64, 256, 1, 2, 1, 1>)
INST("qmm_head_32x8", qmm_few<6, 64, 2048, 1, 4, 4, 1>)
INST("qmm_proj_32x16", qmm_few<8, 64, 2048, 1, 4, 4, 2>)
INST("qmm_sglu_16x16", qmm_few<8, 128, 2048, 1, 2, 8, 2>)
INST("qmm_router_8x16", qmm_few<16, 64, 2048, 1, 1, 8, 2>)
INST("qmm_sdown_16x16", qmm_few<8, 128, 512, 1, 2, 4, 2>)
INST("qmm_up_16x16", qmm_few<8, 64, 256, 1, 2, 1, 2>)
INST("qmm_head_32x16", qmm_few<6, 64, 2048, 1, 4, 4, 2>)

INST("qmm_wide", qmm<8, 64, 8192, 4>)
INST("qmm_wide_rest", qmm<8, 64, 8192, 1>)
INST("qmm_oproj", qmm<8, 64, 4096, 4>)
INST("qmm_oproj_rest", qmm<8, 64, 4096, 1>)
INST("qmm_proj", qmm<8, 64, 2048, 4>)
INST("qmm_proj_rest", qmm<8, 64, 2048, 1>)
INST("qmm_sglu", qmm<8, 128, 2048, 4>)
INST("qmm_sglu_rest", qmm<8, 128, 2048, 1>)
INST("qmm_sdown", qmm<8, 128, 512, 4>)
INST("qmm_sdown_rest", qmm<8, 128, 512, 1>)
INST("qmm_up", qmm<8, 64, 256, 4>)
INST("qmm_up_rest", qmm<8, 64, 256, 1>)
INST("qmm_router", qmm<16, 64, 2048, 4>)
INST("qmm_router_rest", qmm<16, 64, 2048, 1>)
// The vision tower. Its second MLP matrix has 4304 columns, which is no multiple
// of 64: the inputs are padded with zeros, so what it reads past a row is void.
INST("qmm_vis", qmm<16, 64, 1152, 4>)
INST("qmm_vis_rest", qmm<16, 64, 1152, 1>)
INST("qmm_1536", qmm<16, 64, 1536, 4>)
INST("qmm_1536_rest", qmm<16, 64, 1536, 1>)
INST("qmm_vis_down", qmm<16, 64, 4352, 4, 4352, 4304>)
INST("qmm_vis_down_rest", qmm<16, 64, 4352, 1, 4352, 4304>)
INST("qmm_vis_merge", qmm<16, 64, 4608, 4, 4608>)
INST("qmm_vis_merge_rest", qmm<16, 64, 4608, 1, 4608>)
