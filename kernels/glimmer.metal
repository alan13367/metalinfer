// ============================================================================
// Muse Glimmer 30B, and its DFlash-2 draft model, apart from their matrices.
// 32 query heads of 128 share 2 key/value heads (8 in the draft model).
// ============================================================================
constant int GH = 6656;       // hidden size
constant int GI = 19968;      // intermediate size
constant int GP = 8704;       // projection rows: q 4096 | gate 4096 | k 256 | v 256
constant int DB = 8;          // tokens of a drafted block
constant int GD = 6144;       // of the draft model: q 4096 | k 1024 | v 1024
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

// Token embeddings, BITS packed as in the checkpoint. One threadgroup of 4
// simdgroups per token. norm: scale to a mean square of 1.
kernel void gl_embed(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]], device const int* Ids [[buffer(2)]],
                     device float4* X [[buffer(3)]], constant int& bits [[buffer(4)]], constant int& norm [[buffer(5)]], TG_ARGS) {
    const size_t id = Ids[tgid];
    device const uchar* w = W + id * (GH / 8 * bits);
    float4 x[13];
    float ss = 0;
    for (int r = 0; r < 13; ++r) {
        const int i = (r * 128 + sgid * 32 + lane) * 4;
        const uint sb = SB[id * 104 + i / 64];
        UNROLL for (int k = 0; k < 4; ++k) {
            const uint at = uint(i + k) * bits, v = w[at / 8] | uint(w[at / 8 + 1]) << 8;
            x[r][k] = float((v >> (at & 7)) & ((1u << bits) - 1)) * sb_s(sb) + sb_b(sb);
        }
        ss += dot(x[r], x[r]);
    }
    threadgroup float part[8];
    const float inv = norm ? rsqrt(tg_sum(ss, part, sgid, nsg, lane) / GH + 1e-5f) : 1.0f;
    for (int r = 0; r < 13; ++r) X[(size_t)tgid * (GH / 4) + r * 128 + sgid * 32 + lane] = x[r] * inv;
}

// Ends one block and begins the next: X += norm(Y) * N1, Out = norm(X) * N2.
// One threadgroup of 4 simdgroups per token. mode 0: nothing to add;
// 1: as above; 2: Y comes from an MLP, whose inputs were scaled.
kernel void gl_norm(device float4* X [[buffer(0)]], device const float4* Y [[buffer(1)]], device const float4* N1 [[buffer(2)]],
                    device const float4* N2 [[buffer(3)]], device half* Out [[buffer(4)]], device float* Sums [[buffer(5)]],
                    constant int& mode [[buffer(6)]], TG_ARGS) {
    X += (size_t)tgid * (GH / 4);
    Y += (size_t)tgid * (GH / 4);
    threadgroup float part[8];
    float4 x[13];
    const int at = sgid * 32 + lane;
    if (mode) {
        const float k = mode == 2 ? 1.0f / kAct : 1.0f;
        float4 y[13];
        float ss = 0;
        for (int r = 0; r < 13; ++r) { y[r] = Y[r * 128 + at] * k; ss += dot(y[r], y[r]); }
        const float inv = rsqrt(tg_sum(ss, part, sgid, nsg, lane) / GH + 1e-8f);
        for (int r = 0; r < 13; ++r) {
            x[r] = X[r * 128 + at] + y[r] * inv * N1[r * 128 + at];
            X[r * 128 + at] = x[r];
        }
    } else for (int r = 0; r < 13; ++r) x[r] = X[r * 128 + at];
    float ss = 0;
    for (int r = 0; r < 13; ++r) ss += dot(x[r], x[r]);
    const float inv = rsqrt(tg_sum(ss, part, sgid, nsg, lane) / GH + 1e-5f);
    for (int r = 0; r < 13; ++r)
        put_input(Out + (size_t)tgid * GH, Sums + (size_t)tgid * (GH / 64), (r * 4 + sgid) * 128, x[r] * inv * N2[r * 128 + at], lane);
}

// silu(gate) * up. 39 threadgroups of 4 simdgroups per token.
kernel void gl_act(device const float* P [[buffer(0)]], device half* Out [[buffer(1)]], device float* Sums [[buffer(2)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / 156;
    const int at = idx % 156 * 128;
    device const float4* p = (device const float4*)(P + (size_t)t * 2 * GI + at);
    const float4 g = p[lane], u = p[GI / 4 + lane];
    put_input(Out + (size_t)t * GI, Sums + (size_t)t * (GI / 64), at, g * sig(g) * u * kAct, lane);
}

// Queries, keys and values. One simdgroup per token and unit: 32 query heads,
// then the key/value heads. Keys and values go to [position & mask][head][128].
// Queries and keys are normalised and, with rope, rotated: dims i and i + 64 by
// the position times Freq[i]. Depth: how far each token is from the first one. In
// a pass that checks a tree of drafts, that is not its place in the pass.
inline float4 gl_rotate(float4 v, float4 w, uint lane, float pos, device const float4* Freq) {
    float4 c;
    const float4 s = precise::sincos(pos * Freq[lane & 15], c);
    return lane < 16 ? v * c - w * s : v * c + w * s;
}

kernel void gl_prep(device const float* P [[buffer(0)]], device const float4* Freq [[buffer(1)]], device half4* Q [[buffer(2)]],
                    device half4* Kc [[buffer(3)]], device half4* Vc [[buffer(4)]], constant int& pos [[buffer(5)]],
                    constant int& rope [[buffer(6)]], constant int& mask [[buffer(7)]], device const int* Depth [[buffer(8)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / 34, u = idx % 34;
    device const float4* p = (device const float4*)(P + (size_t)t * GP);
    device const float4* src = p + (u < 32 ? u * 32 : 2048 + (u - 32) * 32);
    float4 v = src[lane], w = src[lane ^ 16];
    const float inv = rsqrt(simd_sum(dot(v, v)) / 128 + 1e-5f) * (u < 32 ? 3.87f : 1.0f);
    v *= inv;
    if (rope) v = gl_rotate(v, w * inv, lane, pos + Depth[t], Freq);
    if (u < 32) { Q[((size_t)t * 32 + u) * 32 + lane] = half4(v); return; }
    const size_t d = ((size_t)((pos + int(t)) & mask) * 2 + (u - 32)) * 32 + lane;
    Kc[d] = half4(v);
    Vc[d] = half4(p[2048 + 64 + (u - 32) * 32 + lane]);
}

// The draft model's context keys and values, for all 5 layers at once. P rows:
// [5 layers][k 1024 | v 1024]; caches [layer][position & mask][8 heads][128].
kernel void df_context(device const float4* P [[buffer(0)]], device const float4* Freq [[buffer(1)]], device const float4* Kn [[buffer(2)]],
                       device half4* Kc [[buffer(3)]], device half4* Vc [[buffer(4)]], constant int& pos [[buffer(5)]],
                       constant int& mask [[buffer(6)]], device const int* Depth [[buffer(7)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / 40, l = idx % 40 / 8, h = idx % 8;
    device const float4* p = P + (size_t)t * 2560 + l * 512 + h * 32;
    device const float4* n = Kn + l * 32;
    const float inv = rsqrt(simd_sum(dot(p[lane], p[lane])) / 128 + 1e-5f);
    const size_t d = (((size_t)l * (mask + 1) + ((pos + int(t)) & mask)) * 8 + h) * 32 + lane;
    Kc[d] = half4(gl_rotate(p[lane] * inv * n[lane], p[lane ^ 16] * inv * n[lane ^ 16], lane, pos + Depth[t], Freq));
    Vc[d] = half4(p[256 + lane]);
}

// The same for a block of drafted tokens. Queries go to [kv head][token][4 heads][128].
kernel void df_prep(device const float4* P [[buffer(0)]], device const float4* Freq [[buffer(1)]], device const float4* Qn [[buffer(2)]],
                    device const float4* Kn [[buffer(3)]], device half4* Q [[buffer(4)]], device half4* Kc [[buffer(5)]],
                    device half4* Vc [[buffer(6)]], constant int& pos [[buffer(7)]], constant int& mask [[buffer(8)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / 40, u = idx % 40;
    device const float4* p = P + (size_t)t * (GD / 4);
    device const float4* src = p + u * 32;
    device const float4* n = u < 32 ? Qn : Kn;
    const float inv = rsqrt(simd_sum(dot(src[lane], src[lane])) / 128 + 1e-5f);
    const half4 v = half4(gl_rotate(src[lane] * inv * n[lane], src[lane ^ 16] * inv * n[lane ^ 16], lane, pos + int(t), Freq));
    if (u < 32) { Q[((u / 4) * DB * 4 + t * 4 + u % 4) * 32 + lane] = v; return; }
    const size_t d = ((size_t)((pos + int(t)) & mask) * 8 + (u - 32)) * 32 + lane;
    Kc[d] = v;
    Vc[d] = half4(src[256 + lane]);
}

inline simdgroup_float8x8 widen(simdgroup_half8x8 h) {
    simdgroup_float8x8 a;
    reinterpret_cast<thread float2&>(a) = float2(reinterpret_cast<thread half2&>(h));
    return a;
}

// Attention in tiles of 8 queries by 8 keys. Queries and keys have a fixed
// length, so a score is at most 44 and exp() needs no running maximum. A
// threadgroup computes RQ tiles of queries that see the same keys; its NS
// simdgroups take turns at the key blocks. KH: key/value heads.
//   KH 2: the queries of a tile are 8 heads of one token, which sees the keys up
//         to its own, at most `window` of them (0: all). The output is gated.
//         With TREE, the tokens of the pass are a tree: bit j of Sees[t] says
//         whether token t sees token j, and Depth is as in gl_prep.
//   KH 8: the queries are 4 heads of 2 tokens of a drafted block. All tokens see
//         the window before the block, and the whole block.
template <int KH, int RQ, int NS, bool TREE>
kernel void gl_attn(device const half* Q [[buffer(0)]], device const half* Kc [[buffer(1)]], device const half* Vc [[buffer(2)]],
                    device const float* P [[buffer(3)]], device half* Out [[buffer(4)]], device float* Sums [[buffer(5)]],
                    constant int& pos [[buffer(6)]], constant int& window [[buffer(7)]], constant int& mask [[buffer(8)]],
                    device const int* Depth [[buffer(9)]], device const uint* Sees [[buffer(10)]], TG_ARGS) {
    constexpr int R = RQ * 8;
    const int row0 = int(tgid) * R, kvh = KH == 2 ? row0 % 32 / 16 : row0 / (DB * 4), t = KH == 2 ? row0 / 32 : 0;
    const int n = KH == 2 ? pos + t + 1 : pos + DB, end = TREE ? pos + Depth[t] + 1 : n;
    const int lo = window ? max(0, KH == 2 ? end - window : pos - window) : 0;
    const uint sees = TREE ? Sees[t] : 0;
    const int2 f = frag(lane);
    device const half* q = Q + (size_t)row0 * 128;
    simdgroup_float8x8 o[RQ][16];
    float l[RQ];
    UNROLL for (int i = 0; i < RQ; ++i) { l[i] = 0; UNROLL for (int d = 0; d < 16; ++d) o[i][d] = simdgroup_float8x8(0); }
    for (int b = lo / 8 + int(sgid); b * 8 < n; b += NS) {
        const size_t at = ((size_t)((b * 8) & mask) * KH + kvh) * 128;
        simdgroup_float8x8 s[RQ];
        UNROLL for (int i = 0; i < RQ; ++i) s[i] = simdgroup_float8x8(0);
        UNROLL for (int d = 0; d < 16; ++d) {
            simdgroup_half8x8 kt, qt;
            simdgroup_load(kt, Kc + at + d * 8, KH * 128, ulong2(0, 0), true);
            const simdgroup_float8x8 k = widen(kt);
            UNROLL for (int i = 0; i < RQ; ++i) {
                simdgroup_load(qt, q + i * 1024 + d * 8, 128);
                simdgroup_multiply_accumulate(s[i], widen(qt), k, s[i]);
            }
        }
        const int2 key = b * 8 + f.y + int2(0, 1);
        bool2 seen = key >= lo && key < n;
        if (TREE) seen = seen && (key < pos || ((uint2(sees) >> uint2(max(key - pos, 0))) & 1u) != 0u);
        UNROLL for (int i = 0; i < RQ; ++i) {
            thread float2& z = reinterpret_cast<thread float2&>(s[i]);
            z = select(float2(0), exp(z * 0.08838834764831845f), seen);   // 1/sqrt(128)
            l[i] += z.x + z.y;
        }
        UNROLL for (int d = 0; d < 16; ++d) {
            simdgroup_half8x8 vt;
            simdgroup_load(vt, Vc + at + d * 8, KH * 128);
            const simdgroup_float8x8 v = widen(vt);
            UNROLL for (int i = 0; i < RQ; ++i) simdgroup_multiply_accumulate(o[i][d], s[i], v, o[i][d]);
        }
    }
    threadgroup float part[NS][R][128];
    threadgroup float len[NS][R];
    UNROLL for (int i = 0; i < RQ; ++i) {
        UNROLL for (int d = 0; d < 16; ++d) simdgroup_store(o[i][d], &part[sgid][i * 8][d * 8], 128);
        float z = l[i];
        z += simd_shuffle_xor(z, 1);
        z += simd_shuffle_xor(z, 8);
        if ((lane & 9) == 0) len[sgid][i * 8 + f.x] = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = sgid; r < R; r += NS) {
        float4 v = 0;
        float z = 0;
        UNROLL for (int s = 0; s < NS; ++s) { v += ((threadgroup const float4*)part[s][r])[lane]; z += len[s][r]; }
        v /= z;
        const int row = row0 + r, token = KH == 2 ? t : row % (DB * 4) / 4, head = KH == 2 ? row % 32 : kvh * 4 + row % 4;
        if (KH == 2) v *= sig(((device const float4*)(P + (size_t)token * GP + 4096 + head * 128))[lane]);
        put_input(Out + (size_t)token * 4096, Sums + (size_t)token * 64, head * 128, v, lane);
    }
}
INST("gl_attn_step", gl_attn<2, 1, 4, true>)
INST("df_attn", gl_attn<8, 1, 4, false>)

// The same as gl_attn_step for a chunk of a prompt. With a long context, reading the
// keys and values takes longer than the arithmetic. So a threadgroup computes MT tokens
// for one key/value head, one per simdgroup, and copies KB blocks of 8 keys at a time
// to threadgroup memory, where all of them read. grid = (tokens / MT, rounded up) * 2
constant int MT = 8, KB = 4;
kernel void gl_attn_many(device const half* Q [[buffer(0)]], device const half4* Kc [[buffer(1)]], device const half4* Vc [[buffer(2)]],
                         device const float* P [[buffer(3)]], device half* Out [[buffer(4)]], device float* Sums [[buffer(5)]],
                         constant int& pos [[buffer(6)]], constant int& window [[buffer(7)]], constant int& mask [[buffer(8)]], TG_ARGS) {
    const int kvh = tgid % 2, t0 = tgid / 2 * MT, t = t0 + sgid;
    const int n = pos + t + 1, lo = window ? max(0, n - window) : 0;   // what this token sees
    const int last = pos + t0 + MT, first = window ? max(0, pos + t0 + 1 - window) : 0;   // and what any of them does
    const int2 f = frag(lane);
    device const half* q = Q + ((size_t)t * 32 + kvh * 16) * 128;
    threadgroup half4 kv[2][KB * 8][32];
    simdgroup_float8x8 o[2][16];
    float l[2] = {0, 0};
    UNROLL for (int i = 0; i < 2; ++i) UNROLL for (int d = 0; d < 16; ++d) o[i][d] = simdgroup_float8x8(0);
    for (int b0 = first / 8; b0 * 8 < last; b0 += KB) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = sgid; r < KB * 8 && b0 * 8 + r / 8 * 8 < last; r += nsg) {
            const size_t at = ((size_t)((b0 * 8 + r) & mask) * 2 + kvh) * 32 + lane;
            kv[0][r][lane] = Kc[at];
            kv[1][r][lane] = Vc[at];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = 0; c < KB; ++c) {
            const int2 key = (b0 + c) * 8 + f.y + int2(0, 1);
            if ((b0 + c) * 8 >= n) break;   // later keys may not even be written yet
            simdgroup_float8x8 s[2] = {simdgroup_float8x8(0), simdgroup_float8x8(0)};
            UNROLL for (int d = 0; d < 16; ++d) {
                simdgroup_half8x8 kt, qt;
                simdgroup_load(kt, (threadgroup const half*)kv[0][c * 8] + d * 8, 128, ulong2(0, 0), true);
                const simdgroup_float8x8 k = widen(kt);
                UNROLL for (int i = 0; i < 2; ++i) {
                    simdgroup_load(qt, q + i * 1024 + d * 8, 128);
                    simdgroup_multiply_accumulate(s[i], widen(qt), k, s[i]);
                }
            }
            const bool2 seen = key >= lo && key < n;
            UNROLL for (int i = 0; i < 2; ++i) {
                thread float2& z = reinterpret_cast<thread float2&>(s[i]);
                z = select(float2(0), exp(z * 0.08838834764831845f), seen);
                l[i] += z.x + z.y;
            }
            UNROLL for (int d = 0; d < 16; ++d) {
                simdgroup_half8x8 vt;
                simdgroup_load(vt, (threadgroup const half*)kv[1][c * 8] + d * 8, 128);
                const simdgroup_float8x8 v = widen(vt);
                UNROLL for (int i = 0; i < 2; ++i) simdgroup_multiply_accumulate(o[i][d], s[i], v, o[i][d]);
            }
        }
    }
    // The memory of the keys and values has room for 8 rows of 4 simdgroups at a time.
    threadgroup float4* row = (threadgroup float4*)kv + sgid % 4 * 256;
    for (uint turn = 0; turn < nsg; turn += 4) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid / 4 * 4 != turn) continue;
        UNROLL for (int i = 0; i < 2; ++i) {   // else o would leave the registers
            float z = l[i];
            z += simd_shuffle_xor(z, 1);
            z += simd_shuffle_xor(z, 8);
            UNROLL for (int d = 0; d < 16; ++d) simdgroup_store(o[i][d], (threadgroup float*)row + d * 8, 128);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int r = 0; r < 8; ++r) {
                const int head = kvh * 16 + i * 8 + r;
                float4 v = row[r * 32 + lane] / simd_max(f.x == r ? z : 0.0f);
                v *= sig(((device const float4*)(P + (size_t)t * GP + 4096 + head * 128))[lane]);
                put_input(Out + (size_t)t * 4096, Sums + (size_t)t * 64, head * 128, v, lane);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Keeps the stream after one of the 5 layers the draft model looks at. 13
// threadgroups of 4 simdgroups per token.
kernel void df_tap(device const float4* X [[buffer(0)]], device half* Out [[buffer(1)]], device float* Sums [[buffer(2)]],
                   constant int& slot [[buffer(3)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / 52;
    const int at = idx % 52 * 128;
    put_input(Out + (size_t)t * 5 * GH, Sums + (size_t)t * 520, slot * GH + at, X[(size_t)t * (GH / 4) + at / 4 + lane], lane);
}

// One of the draft model's convolutions over a block: each value and the one
// of the token before it, weighted by Base[2][GH] + Dyn[t][2][416], where 16
// neighbours share a Dyn. The first token has none before it.
inline float4 df_conv(float4 now, float4 before, device const float* Base, device const float* dyn, int at) {
    return (((device const float4*)(Base + at))[0] + dyn[at / 16]) * now + (((device const float4*)(Base + GH + at))[0] + dyn[416 + at / 16]) * before;
}

// On the normalised inputs of a block.
kernel void df_before(device const half* In [[buffer(0)]], device const float* Dyn [[buffer(1)]], device const float* Base [[buffer(2)]],
                      device half* Out [[buffer(3)]], device float* Sums [[buffer(4)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / 52;
    const int at = idx % 52 * 128, i = at + lane * 4;
    device const half* x = In + (size_t)t * GH + i;
    const float4 now = float4(*(device const half4*)x), before = t ? float4(*(device const half4*)(x - GH)) : float4(0);
    put_input(Out + (size_t)t * GH, Sums + (size_t)t * 104, at, df_conv(now, before, Base, Dyn + (size_t)t * 1664, i) / kIn, lane);
}

// On its output Y, which joins the stream; then the norm of the next block.
kernel void df_after(device float4* X [[buffer(0)]], device const float* Y [[buffer(1)]], device const float* Dyn [[buffer(2)]],
                     device const float* Base [[buffer(3)]], device const float4* N2 [[buffer(4)]], device half* Out [[buffer(5)]],
                     device float* Sums [[buffer(6)]], constant int& mlp [[buffer(7)]], TG_ARGS) {
    X += (size_t)tgid * (GH / 4);
    Y += (size_t)tgid * GH;
    const float k = mlp ? 1.0f / kAct : 1.0f;
    threadgroup float part[8];
    float4 x[13];
    float ss = 0;
    for (int r = 0; r < 13; ++r) {
        const int i = (r * 128 + sgid * 32 + lane) * 4;
        const float4 now = *(device const float4*)(Y + i), before = tgid ? *(device const float4*)(Y + i - GH) : float4(0);
        x[r] = X[i / 4] + df_conv(now, before, Base + 2 * GH, Dyn + (size_t)tgid * 1664 + 832, i) * k;
        X[i / 4] = x[r];
        ss += dot(x[r], x[r]);
    }
    const float inv = rsqrt(tg_sum(ss, part, sgid, nsg, lane) / GH + 1e-5f);
    for (int r = 0; r < 13; ++r)
        put_input(Out + (size_t)tgid * GH, Sums + (size_t)tgid * 104, (r * 4 + sgid) * 128, x[r] * inv * N2[r * 128 + sgid * 32 + lane], lane);
}

// Y[t][256] = X[t] . W, W plain bf16. One simdgroup per value.
kernel void df_rank(device const bfloat4* W [[buffer(0)]], device const half4* X [[buffer(1)]], device float* Y [[buffer(2)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / 256, r = idx % 256;
    W += (size_t)r * (GH / 4);
    X += (size_t)t * (GH / 4);
    float z = 0;
    for (int i = lane; i < GH / 4; i += 32) z += dot(float4(W[i]), float4(X[i]));
    z = simd_sum(z) / kIn;
    if (lane == 0) Y[idx] = z;
}

// The model's final scale and soft limit. grid = (vocabulary / 4, tokens)
kernel void gl_limit(device float4* L [[buffer(0)]], constant int& width [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    device float4& v = L[(size_t)gid.y * width + gid.x];
    v = tanh(v * (0.19611613513818404f / 20)) * 20;
}
