// ============================================================================
// Muse Glimmer 30B, apart from its matrices. 32 query heads of 128 share 2
// key/value heads.
// ============================================================================
constant int GH = 6656;       // hidden size
constant int GI = 19968;      // intermediate size
constant int GP = 8704;       // projection rows: q 4096 | gate 4096 | k 256 | v 256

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

// Queries, keys and values. One simdgroup per token and unit: 32 query heads,
// then the key/value heads. Keys and values go to [position & mask][head][128].
// Queries and keys are normalised and, with rope, rotated: dims i and i + 64 by
// the position times Freq[i]. Depth: how far each token is from the first one. In
// a pass that checks a tree of drafts, that is not its place in the pass.
kernel void gl_prep(device const float* P [[buffer(0)]], device const float4* Freq [[buffer(1)]], device half4* Q [[buffer(2)]],
                    device half4* Kc [[buffer(3)]], device half4* Vc [[buffer(4)]], constant int& pos [[buffer(5)]],
                    constant int& rope [[buffer(6)]], constant int& mask [[buffer(7)]], device const int* Depth [[buffer(8)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / 34, u = idx % 34;
    device const float4* p = (device const float4*)(P + (size_t)t * GP);
    device const float4* src = p + (u < 32 ? u * 32 : 2048 + (u - 32) * 32);
    float4 v = src[lane], w = src[lane ^ 16];
    const float inv = rsqrt(simd_sum(dot(v, v)) / 128 + 1e-5f) * (u < 32 ? 3.87f : 1.0f);
    v *= inv;
    if (rope) v = rotate_in(v, w * inv, lane, pos + Depth[t], Freq);
    if (u < 32) { Q[((size_t)t * 32 + u) * 32 + lane] = half4(v); return; }
    const size_t d = ((size_t)((pos + int(t)) & mask) * 2 + (u - 32)) * 32 + lane;
    Kc[d] = half4(v);
    Vc[d] = half4(p[2048 + 64 + (u - 32) * 32 + lane]);
}

// Attention in tiles of 8 queries by 8 keys, for a pass that checks a tree of drafts.
// Queries and keys have a fixed length, so a score is at most 44 and exp() needs no
// running maximum. A threadgroup computes RQ tiles of queries that see the same keys;
// its NS simdgroups take turns at the key blocks. The queries of a tile are 8 heads of
// one token, which sees the keys up to its own, at most `window` of them (0: all). Bit
// j of Sees[t] says whether token t sees token j of the pass, and Depth is as in
// gl_prep. The output is gated.
template <int RQ, int NS>
kernel void gl_attn(device const half* Q [[buffer(0)]], device const half* Kc [[buffer(1)]], device const half* Vc [[buffer(2)]],
                    device const float* P [[buffer(3)]], device half* Out [[buffer(4)]], device float* Sums [[buffer(5)]],
                    constant int& pos [[buffer(6)]], constant int& window [[buffer(7)]], constant int& mask [[buffer(8)]],
                    device const int* Depth [[buffer(9)]], device const uint* Sees [[buffer(10)]], TG_ARGS) {
    constexpr int R = RQ * 8;
    const int row0 = int(tgid) * R, kvh = row0 % 32 / 16, t = row0 / 32;
    const int n = pos + t + 1, lo = window ? max(0, pos + Depth[t] + 1 - window) : 0;
    const uint sees = Sees[t];
    const int2 f = frag(lane);
    device const half* q = Q + (size_t)row0 * 128;
    simdgroup_float8x8 o[RQ][16];
    float l[RQ];
    UNROLL for (int i = 0; i < RQ; ++i) { l[i] = 0; UNROLL for (int d = 0; d < 16; ++d) o[i][d] = simdgroup_float8x8(0); }
    for (int b = lo / 8 + int(sgid); b * 8 < n; b += NS) {
        const size_t at = ((size_t)((b * 8) & mask) * 2 + kvh) * 128;
        simdgroup_float8x8 s[RQ];
        UNROLL for (int i = 0; i < RQ; ++i) s[i] = simdgroup_float8x8(0);
        UNROLL for (int d = 0; d < 16; ++d) {
            simdgroup_half8x8 kt, qt;
            simdgroup_load(kt, Kc + at + d * 8, 2 * 128, ulong2(0, 0), true);
            const simdgroup_float8x8 k = widen(kt);
            UNROLL for (int i = 0; i < RQ; ++i) {
                simdgroup_load(qt, q + i * 1024 + d * 8, 128);
                simdgroup_multiply_accumulate(s[i], widen(qt), k, s[i]);
            }
        }
        const int2 key = b * 8 + f.y + int2(0, 1);
        const bool2 seen = key >= lo && key < n && (key < pos || ((uint2(sees) >> uint2(max(key - pos, 0))) & 1u) != 0u);
        UNROLL for (int i = 0; i < RQ; ++i) {
            thread float2& z = reinterpret_cast<thread float2&>(s[i]);
            z = select(float2(0), exp(z * 0.08838834764831845f), seen);   // 1/sqrt(128)
            l[i] += z.x + z.y;
        }
        UNROLL for (int d = 0; d < 16; ++d) {
            simdgroup_half8x8 vt;
            simdgroup_load(vt, Vc + at + d * 8, 2 * 128);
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
        const int head = (row0 + r) % 32;
        v *= sig(((device const float4*)(P + (size_t)t * GP + 4096 + head * 128))[lane]);
        put_input(Out + (size_t)t * 4096, Sums + (size_t)t * 64, head * 128, v, lane);
    }
}
INST("gl_attn_step", gl_attn<1, 4>)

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

// The model's final scale and soft limit. grid = (vocabulary / 4, tokens)
kernel void gl_limit(device float4* L [[buffer(0)]], constant int& width [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    device float4& v = L[(size_t)gid.y * width + gid.x];
    v = tanh(v * (0.19611613513818404f / 20)) * 20;
}
