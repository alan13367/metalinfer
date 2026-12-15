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
// Multi-token (T >= 2) versions of the 2048-column kernels. Holding 64 inputs
// per lane for several tokens would overflow the register file, so each row is
// split over SP simdgroups; one threadgroup = SEG*SP simdgroups and R rows.
// ---------------------------------------------------------------------------
enum Post { kRaw = 0, kHcDown = 1, kGdn = 2 };

template <int BITS, int G, int SEG, int T, int R, int SP, int POST>
kernel void mqmv(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                 device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                 device float* Ring [[buffer(4)]], device const float4* Cw [[buffer(5)]],
                 constant int& M [[buffer(6)]], constant int& yStride [[buffer(7)]],
                 constant int& pos [[buffer(8)]], TG_ARGS) {
    typedef Row<BITS, G, 2048 / SP> Q;
    constexpr int RB = 2048 * BITS / 8, NG = 2048 / G;
    threadgroup float part[SEG * SP][T][R];
    const uint seg = sgid / SP, col = (sgid % SP) * (2048 / SP), row0 = tgid * R;
    Q q[T];
    UNROLL for (int t = 0; t < T; ++t) q[t].load(X + t * SEG * 2048 + seg * 2048 + col, lane);
    device const uchar* w = W + (size_t)(seg * M + row0) * RB + col * BITS / 8;
    device const uint* sb = SB + (seg * M + row0) * NG + (col + lane * Q::E) / G;
    for (int r = 0; r < R; ++r) {
        uint s = sb[r * NG];
        UNROLL for (int t = 0; t < T; ++t) {
            float v = simd_sum(q[t].eval(w + r * RB, s, lane));
            if (lane == 0) part[sgid][t][r] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid != 0 || lane >= uint(R)) return;
    const uint row = row0 + lane;
    float v[T + 3];
    UNROLL for (int t = 0; t < T; ++t) {
        float a = 0;
        UNROLL for (int i = 0; i < SEG * SP; ++i) a += part[i][t][lane];
        v[t + 3] = a;
    }
    if (POST == kHcDown) {
        UNROLL for (int t = 0; t < T; ++t)
            v[t + 3] = row < 256 ? silu(v[t + 3] * 0.25f) : 2.0f * sig(v[t + 3] * 0.25f);
    } else if (POST == kGdn && row < uint(HC)) {
        UNROLL for (int i = 0; i < 3; ++i) v[i] = Ring[((pos - 3 + i) & (RING - 1)) * HC + row];
        float4 c = Cw[row];
        UNROLL for (int t = 0; t < T; ++t) {
            Ring[((pos + t) & (RING - 1)) * HC + row] = v[t + 3];
            Y[t * yStride + row] = silu(c.x * v[t] + c.y * v[t + 1] + c.z * v[t + 2] + c.w * v[t + 3]);
        }
        return;
    }
    UNROLL for (int t = 0; t < T; ++t) Y[t * yStride + row] = v[t + 3];
}

INST("proj_t1", qmv<8, 64, 2048, 1, 8>)
INST("head_t1", qmv<6, 64, 2048, 1, 8>)
INST("hc_down_t1", qmvw<4, 1, 2, 1>)
INST("oproj_t1", qmvw<2, 1, 8, 0>)

#define INST_STEP(T) \
    INST("one_t" #T, qmv<8, 64, 2048, T, 1>)
INST_STEP(1)
INST_STEP(2)
INST_STEP(3)
INST_STEP(4)
#undef INST_STEP

#define INST_MULTI(T, SP) \
    INST("proj_t" #T, mqmv<8, 64, 1, T, 8, SP, kRaw>) \
    INST("head_t" #T, mqmv<6, 64, 1, T, 16, SP, kRaw>) \
    INST("hc_down_t" #T, mqmv<8, 64, 4, T, 4, SP, kHcDown>) \
    INST("oproj_t" #T, mqmv<8, 64, 2, T, 8, SP, kRaw>) \
    INST("gdn_proj_t" #T, mqmv<8, 64, 1, T, 8, SP, kGdn>)
INST_MULTI(2, 2)
INST_MULTI(3, 4)
INST_MULTI(4, 4)
#undef INST_MULTI
