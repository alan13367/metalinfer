// ---------------------------------------------------------------------------
// Plain quantised matvec, K <= 2048: Y[t][row], T tokens per dispatch.
// ---------------------------------------------------------------------------
template <int BITS, int G, int K, int T, int R>
kernel void qmv(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                constant int& xStride [[buffer(4)]], constant int& yStride [[buffer(5)]], TG_ARGS) {
    typedef Row<BITS, G, K> Q;
    Q q[T];
    UNROLL for (int t = 0; t < T; ++t) q[t].load(X + t * xStride, lane);
    const uint row0 = (tgid * nsg + sgid) * R, g = Q::group(lane);
    device const uchar* w = W + (size_t)row0 * Q::RB;
    device const uint* sb = SB + row0 * Q::NG + g;
    for (int r = 0; r < R; ++r) {
        uint s = sb[r * Q::NG];
        UNROLL for (int t = 0; t < T; ++t) {
            float v = simd_sum(q[t].eval(w + r * Q::RB, s, lane));
            if (lane == 0) Y[t * yStride + row0 + r] = v;
        }
    }
}

// Wide matvec: K = NSEG*2048, 8-bit, group 64. One simdgroup per segment.
// M rows per segment. POST 0: raw; 1: hyper-connection down (silu(v/4) for the
// 256 mix rows, 2*sigmoid(v/4) for the 4 inject rows).
template <int NSEG, int T, int R, int POST>
kernel void qmvw(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                 device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                 constant int& M [[buffer(4)]], constant int& yStride [[buffer(5)]], TG_ARGS) {
    typedef Row<8, 64, 2048> Q;
    threadgroup float part[NSEG][T][R];
    Q q[T];
    UNROLL for (int t = 0; t < T; ++t) q[t].load(X + t * NSEG * 2048 + sgid * 2048, lane);
    const uint row0 = tgid * R;
    device const uchar* w = W + (size_t)(sgid * M + row0) * 2048;
    device const uint* sb = SB + (sgid * M + row0) * 32 + lane;
    for (int r = 0; r < R; ++r) {
        uint s = sb[r * 32];
        UNROLL for (int t = 0; t < T; ++t) {
            float v = simd_sum(q[t].eval(w + r * 2048, s, lane));
            if (lane == 0) part[sgid][t][r] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0 && lane < uint(R)) {
        UNROLL for (int t = 0; t < T; ++t) {
            float v = 0;
            UNROLL for (int i = 0; i < NSEG; ++i) v += part[i][t][lane];
            if (POST == 1) v = (row0 + lane < 256) ? silu(v * 0.25f) : 2.0f * sig(v * 0.25f);
            Y[t * yStride + row0 + lane] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Several tokens per pass, T <= 8, on the 8x8 matrix units. A pass always
// computes 8 tokens: reading the weights takes just as long for one, so the
// rest is free. Outputs past T are dropped.
// ---------------------------------------------------------------------------

// Values k and k+1 (k even) of a packed row.
template <int BITS> inline float2 weights2(device const uchar* w, int k) {
    if (BITS == 16) return float2(*(device const bfloat2*)(w + k * 2));
    if (BITS == 8) return float2(*(device const uchar2*)(w + k));
    if (BITS == 4) { const uint q = w[k / 2]; return float2(q & 15, q >> 4); }
    const uint3 b = uint3(uchar3(*(device const packed_uchar3*)(w + k / 4 * 3)));
    const uint q = (b.x | b.y << 8 | b.z << 16) >> ((k & 2) * 6);
    return float2(q & 63, (q >> 6) & 63);
}

// a[j * TB + b] += W * X^T over KS columns from `col`, for the RB blocks j of 8 rows
// that start at w/sb and the TB blocks b of 8 tokens. Rows of X are tokens; each a[]
// is [row][token].
template <int BITS, int G, int K, int KS, int RB, int TB = 1>
inline void tiles(device const uchar* w, device const uint* sb, int col, device const float* x, ulong xStride,
                  uint lane, thread simdgroup_float8x8* a) {
    constexpr int BYTES = K * BITS / 8, NG = K / G;
    const int2 f = frag(lane);   // this lane holds columns f.y, f.y+1 of row f.x
    w += f.x * BYTES;
    sb += f.x * NG;
    for (int g = col; g < col + KS; g += 64) {
        float2 c[RB];   // scale, bias
        UNROLL for (int j = 0; j < RB; ++j) {
            const uint v = BITS == 16 ? 0 : sb[j * 8 * NG + g / G];
            c[j] = float2(sb_s(v), sb_b(v));
        }
        UNROLL for (int k = 0; k < 64; k += 8) {
            simdgroup_float8x8 xt[TB], wt;
            UNROLL for (int b = 0; b < TB; ++b) simdgroup_load(xt[b], x + b * 8 * xStride + g + k, xStride, ulong2(0, 0), true);
            UNROLL for (int j = 0; j < RB; ++j) {
                float2 v = weights2<BITS>(w + (size_t)j * 8 * BYTES, g + k + f.y);
                if (BITS != 16) v = v * c[j].x + c[j].y;
                reinterpret_cast<thread float2&>(wt) = v;
                UNROLL for (int b = 0; b < TB; ++b) simdgroup_multiply_accumulate(a[j * TB + b], wt, xt[b], a[j * TB + b]);
            }
        }
    }
}

enum Post { kRaw = 0, kHcDown = 1, kGdn = 2 };

// Y[t][row] = X[t] . W[row] for matrices of SEG segments of 2048 columns. One
// threadgroup = RB*8 rows, with SP simdgroups sharing the columns of a segment.
template <int BITS, int G, int SEG, int RB, int SP, int POST>
kernel void mqmv(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                 device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                 device float* Ring [[buffer(4)]], device const float4* Cw [[buffer(5)]],
                 constant int& M [[buffer(6)]], constant int& yStride [[buffer(7)]],
                 constant int& T [[buffer(8)]], constant int& pos [[buffer(9)]], TG_ARGS) {
    constexpr int R = RB * 8, KS = 2048 / SP, N = SEG * SP;
    threadgroup float part[N][R][8];
    const int seg = sgid / SP, row0 = tgid * R;
    const size_t first = (size_t)seg * M + row0;
    simdgroup_float8x8 a[RB];
    UNROLL for (int j = 0; j < RB; ++j) a[j] = simdgroup_float8x8(0);
    tiles<BITS, G, 2048, KS, RB>(W + first * (2048 * BITS / 8), SB + first * (2048 / G), (sgid % SP) * KS, X + seg * 2048,
                                 SEG * 2048, lane, a);
    UNROLL for (int j = 0; j < RB; ++j) simdgroup_store(a[j], &part[sgid][j * 8][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid != 0 || lane >= uint(R)) return;
    const int row = row0 + lane;
    float v[3 + 8];
    UNROLL for (int t = 0; t < 8; ++t) {
        float z = 0;
        UNROLL for (int i = 0; i < N; ++i) z += part[i][lane][t];
        v[3 + t] = z;
    }
    if (POST == kGdn && row < HC) {
        UNROLL for (int i = 0; i < 3; ++i) v[i] = Ring[((pos - 3 + i) & (RING - 1)) * HC + row];
        const float4 c = Cw[row];
        for (int t = 0; t < T; ++t) {
            Ring[((pos + t) & (RING - 1)) * HC + row] = v[t + 3];
            Y[t * yStride + row] = silu(c.x * v[t] + c.y * v[t + 1] + c.z * v[t + 2] + c.w * v[t + 3]);
        }
        return;
    }
    for (int t = 0; t < T; ++t) {
        float z = v[3 + t];
        if (POST == kHcDown) z = row < 256 ? silu(z * 0.25f) : 2.0f * sig(z * 0.25f);
        Y[t * yStride + row] = z;
    }
}

INST("proj_one", qmv<8, 64, 2048, 1, 8>)
INST("head_one", qmv<6, 64, 2048, 1, 8>)
INST("hc_down_one", qmvw<4, 1, 2, 1>)
INST("oproj_one", qmvw<2, 1, 8, 0>)
INST("proj_multi", mqmv<8, 64, 1, 2, 8, kRaw>)
INST("head_multi", mqmv<6, 64, 1, 4, 4, kRaw>)
INST("hc_down_multi", mqmv<8, 64, 4, 2, 8, kHcDown>)
INST("oproj_multi", mqmv<8, 64, 2, 2, 4, kRaw>)
INST("gdn_proj_multi", mqmv<8, 64, 1, 2, 8, kGdn>)
INST("router_multi", mqmv<16, 64, 1, 1, 8, kRaw>)
