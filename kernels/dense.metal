// ============================================================================
// Quantised matrices of 4, 5 or 6 bits in groups of 64, for the dense models.
//
// A block is 8 rows by 64 columns, and every lane of a simdgroup owns 16 of its
// values: two columns of one row in each of the 8 steps of 8 columns. They are
// stored together, so a lane reads its share of a block with one load:
//   W   per lane 8 bytes, byte k = the two values of step k. A value is stored
//       with its sign bit flipped, so as a signed byte it is centred. W has its
//       upper 4 bits,
//   E   the bits below those: 2 bytes per lane for 5 bits, 4 for 6 bits,
//   SB  per row and block scale | bias << 16, both bf16.
// Blocks of the same 8 rows follow each other.
//
// Inputs are fp16 and divided by 16: a block's sum of products has to stay below
// 65504. XS holds the sum of the inputs over each group of 64 columns, which is
// all the bias needs.
// ============================================================================
constant float kIn = 1.0f / 16;

template <int BITS> inline void unpack(uint q, uint e, int p, thread half4& lo, thread half4& hi) {
    uint l = (q << 4) & 0xf0f0f0f0u, u = q & 0xf0f0f0f0u;
    if (BITS == 5) {
        uint v = e >> (p * 2);
        v = (v | v << 8) & 0x00330033u;
        v |= v << 4;
        l |= (v & 0x01010101u) << 3;
        u |= (v & 0x02020202u) << 2;
    }
    if (BITS == 6) {
        const uint v = e >> (p * 4);
        l |= (v & 0x03030303u) << 2;
        u |= v & 0x0c0c0c0cu;
    }
    lo = half4(as_type<char4>(l));
    hi = half4(as_type<char4>(u));
}

template <int BITS> inline uint extra(device const ushort* e, size_t lanes) {
    return BITS == 5 ? e[lanes] : BITS == 6 ? *(device const uint*)(e + lanes * 2) : 0;
}

#define DENSE_ARGS device const uint2* W [[buffer(0)]], device const ushort* E [[buffer(1)]], device const uint* SB [[buffer(2)]], \
                   device const half* X [[buffer(3)]], device const float* XS [[buffer(4)]], device float* Y [[buffer(5)]], \
                   constant int& K [[buffer(6)]], constant int& yStride [[buffer(7)]], \
                   uint2 tgp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                   uint sgid [[simdgroup_index_in_threadgroup]]

// Y[t][row] = X[t] . W[row]. A threadgroup computes RB*8 rows for TB*8 tokens;
// its SP simdgroups share the columns. grid = (tiles of rows, tiles of tokens)
template <int BITS, int RB, int TB, int SP>
kernel void dense(DENSE_ARGS) {
    const int NG = K / 64, KG = NG / SP, t0 = tgp.y * TB * 8, rb0 = tgp.x * RB, g0 = sgid * KG;
    const int2 f = frag(lane);
    const float S = 1.0f / ((1 << (8 - BITS)) * kIn), C = 1 << (BITS - 1);
    const size_t first = (size_t)rb0 * NG + g0;
    device const uint2* w = W + first * 32 + lane;
    device const ushort* e = E + (first * 32 + lane) * (BITS == 6 ? 2 : 1);
    device const uint* sb = SB + first * 8 + f.x;
    device const half* x = X + (size_t)t0 * K + g0 * 64;
    device const float* xs = XS + (size_t)(t0 + f.y) * NG + g0;
    simdgroup_float8x8 a[RB][TB];
    UNROLL for (int j = 0; j < RB; ++j) UNROLL for (int t = 0; t < TB; ++t) a[j][t] = simdgroup_float8x8(0);
    for (int g = 0; g < KG; ++g) {
        simdgroup_half8x8 h[RB][TB];
        uint2 q[RB];
        uint low[RB];
        UNROLL for (int j = 0; j < RB; ++j) {
            UNROLL for (int t = 0; t < TB; ++t) h[j][t] = simdgroup_half8x8(0);
            q[j] = w[j * NG * 32];
            low[j] = extra<BITS>(e, (size_t)j * NG * 32);
        }
        UNROLL for (int p = 0; p < 2; ++p) {
            half4 lo[RB], hi[RB];
            UNROLL for (int j = 0; j < RB; ++j) unpack<BITS>(q[j][p], low[j], p, lo[j], hi[j]);
            UNROLL for (int i = 0; i < 4; ++i) {
                simdgroup_half8x8 xt[TB], wt;
                UNROLL for (int t = 0; t < TB; ++t) simdgroup_load(xt[t], x + p * 32 + i * 8 + (size_t)t * 8 * K, K, ulong2(0, 0), true);
                UNROLL for (int j = 0; j < RB; ++j) {
                    reinterpret_cast<thread half2&>(wt) = half2(lo[j][i], hi[j][i]);
                    UNROLL for (int t = 0; t < TB; ++t) simdgroup_multiply_accumulate(h[j][t], wt, xt[t], h[j][t]);
                }
            }
        }
        float2 sum[TB];
        UNROLL for (int t = 0; t < TB; ++t) sum[t] = float2(xs[(size_t)t * 8 * NG], xs[(size_t)(t * 8 + 1) * NG]);
        UNROLL for (int j = 0; j < RB; ++j) {
            const uint v = sb[j * NG * 8];
            const float s = sb_s(v), b = (sb_b(v) + s * C) / kIn;
            UNROLL for (int t = 0; t < TB; ++t)
                reinterpret_cast<thread float2&>(a[j][t]) += float2(reinterpret_cast<thread half2&>(h[j][t])) * (s * S) + sum[t] * b;
        }
        x += 64;
        xs++;
        w += 32;
        e += BITS == 6 ? 64 : 32;
        sb += 8;
    }
    if (SP > 1) {
        threadgroup float2 part[SP][RB * TB][32];
        UNROLL for (int i = 0; i < RB * TB; ++i) part[sgid][i][lane] = reinterpret_cast<thread float2&>(a[i / TB][i % TB]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (int i = 0; i < RB * TB; ++i) {
            if (i % SP != int(sgid)) continue;
            float2 z = 0;
            UNROLL for (int s = 0; s < SP; ++s) z += part[s][i][lane];
            simdgroup_float8x8 m;
            reinterpret_cast<thread float2&>(m) = z;
            simdgroup_store(m, Y + (size_t)(t0 + i % TB * 8) * yStride + (rb0 + i / TB) * 8, yStride, ulong2(0, 0), true);
        }
        return;
    }
    UNROLL for (int j = 0; j < RB; ++j) UNROLL for (int t = 0; t < TB; ++t)
        simdgroup_store(a[j][t], Y + (size_t)(t0 + t * 8) * yStride + (rb0 + j) * 8, yStride, ulong2(0, 0), true);
}

// The same for one token, without the matrix units: every row needs 4 lanes.
template <int BITS, int RB, int SP>
kernel void dense_one(DENSE_ARGS) {
    const int NG = K / 64, KG = NG / SP, rb0 = tgp.x * RB, g0 = sgid * KG;
    const int2 f = frag(lane);
    const float S = 1.0f / ((1 << (8 - BITS)) * kIn), C = 1 << (BITS - 1);
    const size_t first = (size_t)rb0 * NG + g0;
    device const uint2* w = W + first * 32 + lane;
    device const ushort* e = E + (first * 32 + lane) * (BITS == 6 ? 2 : 1);
    device const uint* sb = SB + first * 8 + f.x;
    float a[RB];
    UNROLL for (int j = 0; j < RB; ++j) a[j] = 0;
    for (int g = 0; g < KG; ++g) {
        device const half* x = X + (g0 + g) * 64 + f.y;
        float4 xl[2], xh[2];
        UNROLL for (int k = 0; k < 8; ++k) { xl[k / 4][k % 4] = x[k * 8]; xh[k / 4][k % 4] = x[k * 8 + 1]; }
        const float sum = XS[g0 + g] * 0.25f;   // 4 lanes add it
        UNROLL for (int j = 0; j < RB; ++j) {
            const uint2 q = w[((size_t)j * NG + g) * 32];
            const uint low = extra<BITS>(e, ((size_t)j * NG + g) * 32), v = sb[(j * NG + g) * 8];
            float d = 0;
            UNROLL for (int p = 0; p < 2; ++p) {
                half4 lo, hi;
                unpack<BITS>(q[p], low, p, lo, hi);
                d += dot(float4(lo), xl[p]) + dot(float4(hi), xh[p]);
            }
            const float s = sb_s(v);
            a[j] += d * (s * S) + sum * ((sb_b(v) + s * C) / kIn);
        }
    }
    // Lanes 0,1,8,9 + 2r hold row r, and 16 more row r+4.
    threadgroup float part[SP][RB][8];
    UNROLL for (int j = 0; j < RB; ++j) {
        float z = a[j];
        z += simd_shuffle_xor(z, 1);
        z += simd_shuffle_xor(z, 8);
        if ((lane & 9) == 0) part[sgid][j][f.x] = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid != 0) return;
    for (int i = lane; i < RB * 8; i += 32) {
        float z = 0;
        UNROLL for (int s = 0; s < SP; ++s) z += part[s][i / 8][i % 8];
        Y[rb0 * 8 + i] = z;
    }
}

#define DENSE(B) \
    INST("dense" #B "_step", dense<B, 8, 1, 4>) \
    INST("dense" #B "_step_o", dense<B, 4, 1, 4>) \
    INST("dense" #B "_step_wide", dense<B, 4, 1, 8>) \
    INST("dense" #B "_many", dense<B, 8, 4, 1>) \
    INST("dense" #B "_one", dense_one<B, 8, 4>) \
    INST("dense" #B "_one_wide", dense_one<B, 4, 8>)
DENSE(4)
DENSE(5)
DENSE(6)

constant float kAct = 1.0f / 8;   // further scale of the MLP activations, which have outliers

inline float tg_sum(float v, threadgroup float* part, uint sgid, uint nsg, uint lane) {
    const float mine = simd_sum(v);
    if (lane == 0) part[sgid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z = 0;
    for (uint i = 0; i < nsg; ++i) z += part[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return z;
}

// Writes 4 inputs of a matrix per lane, 128 in a row from `at`, and their two sums.
inline void put_input(device half* out, device float* sums, int at, float4 v, uint lane) {
    const half4 h = half4(v * kIn);
    ((device half4*)(out + at))[lane] = h;
    const float s = dot(float4(h), float4(1));
    const float a = simd_sum(lane < 16 ? s : 0.0f), b = simd_sum(lane < 16 ? 0.0f : s);
    if (lane == 0) { sums[at / 64] = a; sums[at / 64 + 1] = b; }
}

// Ends one block and begins the next: X += norm(Y) * N1, Out = norm(X) * N2.
// One threadgroup of 4 simdgroups per token. mode 0: nothing to add;
// 1: as above; 2: Y comes from an MLP, whose inputs were scaled.
template <int HS>
kernel void norm_in(device float4* X [[buffer(0)]], device const float4* Y [[buffer(1)]], device const float4* N1 [[buffer(2)]],
                    device const float4* N2 [[buffer(3)]], device half* Out [[buffer(4)]], device float* Sums [[buffer(5)]],
                    constant int& mode [[buffer(6)]], TG_ARGS) {
    constexpr int R = HS / 512;
    const float eps = HS == 2048 ? 1e-6f : 1e-5f;
    X += (size_t)tgid * (HS / 4);
    Y += (size_t)tgid * (HS / 4);
    threadgroup float part[8];
    float4 x[R];
    const int at = sgid * 32 + lane;
    if (mode) {
        const float k = mode == 2 ? 1.0f / kAct : 1.0f;
        float4 y[R];
        float ss = 0;
        for (int r = 0; r < R; ++r) { y[r] = Y[r * 128 + at] * k; ss += dot(y[r], y[r]); }
        const float inv = rsqrt(tg_sum(ss, part, sgid, nsg, lane) / HS + 1e-8f);
        for (int r = 0; r < R; ++r) {
            x[r] = X[r * 128 + at] + y[r] * inv * N1[r * 128 + at];
            X[r * 128 + at] = x[r];
        }
    } else for (int r = 0; r < R; ++r) x[r] = X[r * 128 + at];
    float ss = 0;
    for (int r = 0; r < R; ++r) ss += dot(x[r], x[r]);
    const float inv = rsqrt(tg_sum(ss, part, sgid, nsg, lane) / HS + eps);
    for (int r = 0; r < R; ++r)
        put_input(Out + (size_t)tgid * HS, Sums + (size_t)tgid * (HS / 64), (r * 4 + sgid) * 128, x[r] * inv * N2[r * 128 + at], lane);
}

// silu(gate) * up. IS / 512 threadgroups of 4 simdgroups per token.
template <int IS>
kernel void act_in(device const float* P [[buffer(0)]], device half* Out [[buffer(1)]], device float* Sums [[buffer(2)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / (IS / 128);
    const int at = idx % (IS / 128) * 128;
    device const float4* p = (device const float4*)(P + (size_t)t * 2 * IS + at);
    const float4 g = p[lane], u = p[IS / 4 + lane];
    put_input(Out + (size_t)t * IS, Sums + (size_t)t * (IS / 64), at, g * sig(g) * u * kAct, lane);
}

#define SIZES(HIDDEN, INTER) INST("norm_" #HIDDEN, norm_in<HIDDEN>) INST("act_" #INTER, act_in<INTER>)
SIZES(6656, 19968)
SIZES(2048, 6144)

// Rotary positions: dims i and i + 64 of a head, v and w, turn by pos times Freq[i].
inline float4 rotate_in(float4 v, float4 w, uint lane, float pos, device const float4* Freq) {
    float4 c;
    const float4 s = precise::sincos(pos * Freq[lane & 15], c);
    return lane < 16 ? v * c - w * s : v * c + w * s;
}

inline simdgroup_float8x8 widen(simdgroup_half8x8 h) {
    simdgroup_float8x8 a;
    reinterpret_cast<thread float2&>(a) = float2(reinterpret_cast<thread half2&>(h));
    return a;
}

