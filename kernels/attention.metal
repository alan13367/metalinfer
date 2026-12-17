// ---------------------------------------------------------------------------
// Full attention. P rows: [16 heads][q 256 | gate 256] | k 2x256 | v 2x256 |
// index q 4x128 | index k 128
// KV cache: [position][kv head][QV bytes], K and V in separate buffers. Every
// vector is 256 int8 values in 8 groups of 32, then one half scale per group.
// Position comes first so that the cache can grow by copying a prefix.
// ---------------------------------------------------------------------------
constant int QV = 272;

// Stores the 8 values of this lane (dims lane*8 ..).
inline void q8_store(device char* d, thread const float* v, uint lane) {
    float m = 0;
    UNROLL for (int i = 0; i < 8; ++i) m = max(m, fabs(v[i]));
    m = max(m, simd_shuffle_xor(m, 1));
    m = max(m, simd_shuffle_xor(m, 2));
    const half s = half(m / 127.0f);
    const float inv = s > 0.0h ? 1.0f / float(s) : 0.0f;
    device char4* o = (device char4*)d + lane * 2;
    o[0] = char4(clamp(rint(float4(v[0], v[1], v[2], v[3]) * inv), -127.0f, 127.0f));
    o[1] = char4(clamp(rint(float4(v[4], v[5], v[6], v[7]) * inv), -127.0f, 127.0f));
    if ((lane & 3) == 0) ((device half*)(d + 256))[lane / 4] = s;
}

// cos/sin of a rotary angle. Positions reach the hundreds of thousands, which
// the fast-math versions do not cover.
inline float2 cis(float pos, float freq) {
    float c;
    const float s = precise::sincos(pos * freq, c);
    return float2(c, s);
}

// The angle of frequency i for a token with these 3 rotary positions: the
// frequencies take turns at following its time, its row and its column in a
// picture. For text all three are the same (Sequence::place).
inline float2 turn(device const int* rot, device const float* Freq, int i) { return cis(float(rot[i % 3]), Freq[i]); }

// One simdgroup per (token, unit): units 0-15 = query heads, 16-17 = kv heads.
kernel void attn_prep(device const float* P [[buffer(0)]], device const float* Qn [[buffer(1)]],
                      device const float* Kn [[buffer(2)]], device const float* Freq [[buffer(3)]],
                      device float* Qo [[buffer(4)]], device char* Kc [[buffer(5)]],
                      device char* Vc [[buffer(6)]], device const int* Rot [[buffer(7)]], constant int& pos [[buffer(8)]], TG_ARGS) {
    const int idx = int(tgid * nsg + sgid);
    const int t = idx / 18, u = idx % 18;
    device const float* p = P + (size_t)t * PA;
    device const float* src = u < 16 ? p + u * 512 : p + 8192 + (u - 16) * 256;
    device const float* nw = u < 16 ? Qn : Kn;
    float v[8];
    float ss = 0;
    UNROLL for (int i = 0; i < 8; ++i) { v[i] = src[lane * 8 + i]; ss += v[i] * v[i]; }
    float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);
    UNROLL for (int i = 0; i < 8; ++i) {
        const int e = int(lane) * 8 + i;
        v[i] *= inv * nw[e];
        if (e < 64) {   // half-split rotary on the first 64 dims
            const float2 r = turn(Rot + (size_t)(pos + t) * 3, Freq, e & 31);
            const float w = src[e ^ 32] * inv * nw[e ^ 32];
            v[i] = e < 32 ? v[i] * r.x - w * r.y : v[i] * r.x + w * r.y;
        }
    }
    if (u < 16) {
        UNROLL for (int i = 0; i < 8; ++i) Qo[((size_t)t * 16 + u) * 256 + lane * 8 + i] = v[i];
        return;
    }
    const size_t d = ((size_t)(pos + t) * 2 + (u - 16)) * QV;
    q8_store(Kc + d, v, lane);
    UNROLL for (int i = 0; i < 8; ++i) v[i] = p[8704 + (u - 16) * 256 + lane * 8 + i];
    q8_store(Vc + d, v, lane);
}

// Sparse attention index. Once more than kBlockTop blocks of 4 keys are complete,
// a query attends only to the kBlockTop blocks its 4 index heads score highest,
// plus the incomplete tail. A block's key is the mean of its 4 raw index keys,
// normalised and rotated to the position of the block's first token.
constant int kBlockTop = 512;
constant int RAW = 64;   // ring of raw index keys

inline float4 rotate_half(float4 v, float4 w, uint lane, device const int* rot, device const float* Freq) {
    if (lane >= 16) return v;   // rotary covers the first 64 dims; w = dims ^ 32
    float4 c, s;
    UNROLL for (int i = 0; i < 4; ++i) {
        const float2 r = turn(rot, Freq, (lane & 7) * 4 + i);
        c[i] = r.x;
        s[i] = r.y;
    }
    return lane < 8 ? v * c - w * s : v * c + w * s;
}

// Stores the newest raw index keys, min(T, 16) simdgroups.
kernel void idx_raw(device const float* P [[buffer(0)]], device float4* Raw [[buffer(1)]], constant int& pos [[buffer(2)]],
                    constant int& T [[buffer(3)]], TG_ARGS) {
    const int t = T - 1 - int(tgid * nsg + sgid);
    Raw[((pos + t) & (RAW - 1)) * 32 + lane] = ((device const float4*)(P + (size_t)t * PA + 9728))[lane];
}

// Pools the blocks that this pass completes. Its own keys are read from P, the
// up to 3 before them from Raw, so idx_raw has to wait unless T is at most 8.
kernel void idx_keys(device const float* P [[buffer(0)]], device const float4* Kn [[buffer(1)]],
                     device const float* Freq [[buffer(2)]], device const float4* Raw [[buffer(3)]],
                     device half4* Pooled [[buffer(4)]], device const int* Rot [[buffer(5)]], constant int& pos [[buffer(6)]],
                     constant int& T [[buffer(7)]], TG_ARGS) {
    const int b = (pos >> 2) + int(tgid * nsg + sgid);
    if (b * 4 + 4 > pos + T) return;
    float4 v = 0, w = 0;
    for (int i = b * 4; i < b * 4 + 4; ++i) {
        device const float4* k = i < pos ? Raw + (i & (RAW - 1)) * 32 : (device const float4*)(P + (size_t)(i - pos) * PA + 9728);
        v += k[lane] * 0.25f;
        w += k[lane ^ 8] * 0.25f;
    }
    const float inv = rsqrt(simd_sum(dot(v, v)) / 128.0f + 1e-6f);
    Pooled[(size_t)b * 32 + lane] = half4(rotate_half(v * inv * Kn[lane], w * inv * Kn[lane ^ 8], lane, Rot + (size_t)b * 12, Freq));
}

// Index queries [t][4 heads][128], one simdgroup per head.
kernel void idx_query(device const float* P [[buffer(0)]], device const float4* Qn [[buffer(1)]],
                      device const float* Freq [[buffer(2)]], device float4* Out [[buffer(3)]],
                      device const int* Rot [[buffer(4)]], constant int& pos [[buffer(5)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / 4, h = idx % 4;
    device const float4* x = (device const float4*)(P + (size_t)t * PA + 9216 + h * 128);
    const float inv = rsqrt(simd_sum(dot(x[lane], x[lane])) / 128.0f + 1e-6f);
    Out[(size_t)idx * 32 + lane] = rotate_half(x[lane] * inv * Qn[lane], x[lane ^ 8] * inv * Qn[lane ^ 8], lane, Rot + (size_t)(pos + t) * 3, Freq);
}

// S[t][block] = sum over the 4 index heads of max(0, q . k). Threadgroup (x, y):
// BR blocks from x*BR, 4 tokens per simdgroup from y*nsg*4.
kernel void idx_score(device const float4* Q [[buffer(0)]], device const half4* Pooled [[buffer(1)]],
                      device float* S [[buffer(2)]], constant int& t0 [[buffer(3)]], constant int& T [[buffer(4)]],
                      constant int& nb [[buffer(5)]], constant int& BR [[buffer(6)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const int t = int(tg.y * nsg + sgid) * 4;
    if (t >= T) return;
    float4 q[4][4];
    UNROLL for (int i = 0; i < 4; ++i)
        UNROLL for (int h = 0; h < 4; ++h) q[i][h] = t + i < T ? Q[((size_t)(t0 + t + i) * 4 + h) * 32 + lane] : float4(0);
    const bool mine = int(lane) < min(4, T - t);
    device float* out = S + (size_t)(t + int(lane & 3)) * nb;
    const int b0 = int(tg.x) * BR, b1 = min(nb, b0 + BR);
    for (int b = b0; b < b1; ++b) {
        const float4 k = float4(Pooled[(size_t)b * 32 + lane]);
        float4 r;
        UNROLL for (int i = 0; i < 4; ++i) {
            if (t + i >= T) break;
            float4 d;
            UNROLL for (int h = 0; h < 4; ++h) d[h] = dot(q[i][h], k);
            r[i] = dot(max(simd_sum(d), 0.0f), float4(1));
        }
        if (mine) out[b] = r[lane & 3];
    }
}

// Order-preserving 20-bit code of a score >= 0: 2^-14 .. 2^18 at 15 mantissa
// bits, anything smaller coarsely below that.
inline uint score_code(float f) {
    const uint v = as_type<uint>(f) & 0x7fffffffu, c = v >> 8;
    return c >= (0xE20u << 10) ? min(c - (0xE1Fu << 10), 0xfffffu) : v >> 20;
}

// One threadgroup per token. Sel[t] = count, then the blocks to attend to. The
// cut is found with two 1024-bin histograms over the score codes; blocks equal
// to the cut are taken lowest first.
kernel void idx_select(device const float* S [[buffer(0)]], device int* Sel [[buffer(1)]],
                       constant int& pos [[buffer(2)]], constant int& t0 [[buffer(3)]],
                       constant int& nbMax [[buffer(4)]], constant int& selStride [[buffer(5)]], TG_ARGS) {
    const int t = t0 + int(tgid), nb = (pos + t + 1) >> 2;
    const int tid = int(sgid * 32 + lane), nt = int(nsg) * 32;
    S += (size_t)tgid * nbMax;
    Sel += (size_t)t * selStride;
    if (nb <= kBlockTop) {
        for (int b = tid; b < nb; b += nt) Sel[1 + b] = b;
        if (tid == 0) Sel[0] = nb;
        return;
    }
    threadgroup atomic_uint hist[1024];
    threadgroup uint cut[2];      // code of the cut, blocks above it
    threadgroup uint2 cnt[33];
    if (tid == 0) cut[1] = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = tid; i < 1024; i += nt) atomic_store_explicit(&hist[i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi = pass ? cut[0] : 0;
        for (int b = tid; b < nb; b += nt) {
            const uint c = score_code(S[b]);
            if (pass == 0) atomic_fetch_add_explicit(&hist[c >> 10], 1, memory_order_relaxed);
            else if ((c >> 10) == hi) atomic_fetch_add_explicit(&hist[c & 1023], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0) {
            uint above = cut[1];
            for (int r = 31; r >= 0; --r) {   // from the top, 32 bins at a time
                const uint v = atomic_load_explicit(&hist[r * 32 + 31 - lane], memory_order_relaxed);
                const uint before = above + simd_prefix_exclusive_sum(v), total = above + simd_sum(v);
                if (total >= uint(kBlockTop)) {
                    if (before < uint(kBlockTop) && before + v >= uint(kBlockTop)) {
                        const uint bin = r * 32 + 31 - lane;
                        cut[0] = pass ? (hi << 10 | bin) : bin;
                        cut[1] = before;
                    }
                    break;
                }
                above = total;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint c0 = cut[0];
    const int above = int(cut[1]), rows = (nb + 31) / 32, per = (rows + int(nsg) - 1) / int(nsg);
    const int r0 = min(rows, int(sgid) * per), r1 = min(rows, r0 + per);
    uint2 n = 0;
    for (int r = r0; r < r1; ++r) {
        const int b = r * 32 + int(lane);
        const uint c = b < nb ? score_code(S[b]) : 0;
        n += uint2(b < nb && c > c0, b < nb && c == c0);
    }
    n = simd_sum(n);
    if (lane == 0) cnt[sgid] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    n = 0;
    for (uint i = 0; i < sgid; ++i) n += cnt[i];
    for (int r = r0; r < r1; ++r) {
        const int b = r * 32 + int(lane);
        const uint c = b < nb ? score_code(S[b]) : 0;
        const uint2 f(b < nb && c > c0, b < nb && c == c0);
        const uint2 at = n + simd_prefix_exclusive_sum(f);
        if (f.x) Sel[1 + at.x] = b;
        if (f.y && int(at.y) < kBlockTop - above) Sel[1 + above + int(at.y)] = b;
        n += simd_sum(f);
    }
    if (tid == 0) Sel[0] = kBlockTop;
}

// One threadgroup per (token, NH query heads of one kv head); NS simdgroups
// share the key blocks and merge their running softmax at the end. Output is
// gated. selStride != 0: the blocks are listed in Sel, otherwise all are used.
template <int NH, int NS>
kernel void attn(device const float4* Q [[buffer(0)]], device const char* Kc [[buffer(1)]],
                 device const char* Vc [[buffer(2)]], device const float* P [[buffer(3)]],
                 device float* O [[buffer(4)]], device const int* Sel [[buffer(5)]],
                 constant int& pos [[buffer(6)]], constant int& selStride [[buffer(7)]], TG_ARGS) {
    const uint t = tgid / (16 / NH), h0 = tgid % (16 / NH) * NH, kvh = h0 / 8;
    const int n = pos + int(t) + 1, nb = n >> 2;
    device const int* sel = Sel + (size_t)t * selStride;
    const int cnt = selStride ? sel[0] : nb;
    float4 q[NH][2], a[NH][2];
    float m[NH], l[NH];
    UNROLL for (int h = 0; h < NH; ++h) {
        device const float4* qp = Q + ((size_t)t * 16 + h0 + h) * 64 + lane * 2;
        q[h][0] = qp[0] * 0.0625f;   // 1/sqrt(256)
        q[h][1] = qp[1] * 0.0625f;
        a[h][0] = a[h][1] = 0;
        m[h] = -1e30f;
        l[h] = 0;
    }
    for (int i = int(sgid); i <= cnt; i += NS) {   // i == cnt: the incomplete block
        const int b = i < cnt ? (selStride ? sel[1 + i] : i) : nb, keys = i < cnt ? 4 : n & 3;
        const size_t d = ((size_t)b * 8 + kvh) * QV;
        float s[4][NH];
        UNROLL for (int j = 0; j < 4; ++j) {
            if (j >= keys) {
                UNROLL for (int h = 0; h < NH; ++h) s[j][h] = -1e30f;
                continue;
            }
            device const char* e = Kc + d + j * 2 * QV;
            const float4 k0 = float4(((device const char4*)e)[lane * 2]), k1 = float4(((device const char4*)e)[lane * 2 + 1]);
            const float sc = ((device const half*)(e + 256))[lane / 4];
            UNROLL for (int h = 0; h < NH; ++h) s[j][h] = simd_sum((dot(q[h][0], k0) + dot(q[h][1], k1)) * sc);
        }
        UNROLL for (int h = 0; h < NH; ++h) {
            const float mn = max(m[h], max(max(s[0][h], s[1][h]), max(s[2][h], s[3][h])));
            const float c = exp(m[h] - mn);
            l[h] *= c;
            UNROLL for (int j = 0; j < 4; ++j) { s[j][h] = exp(s[j][h] - mn); l[h] += s[j][h]; }
            a[h][0] *= c;
            a[h][1] *= c;
            m[h] = mn;
        }
        UNROLL for (int j = 0; j < 4; ++j) {
            if (j >= keys) continue;
            device const char* e = Vc + d + j * 2 * QV;
            const float sc = ((device const half*)(e + 256))[lane / 4];
            const float4 v0 = float4(((device const char4*)e)[lane * 2]) * sc, v1 = float4(((device const char4*)e)[lane * 2 + 1]) * sc;
            UNROLL for (int h = 0; h < NH; ++h) { a[h][0] += s[j][h] * v0; a[h][1] += s[j][h] * v1; }
        }
    }
    if (NS > 1) {
        threadgroup float tm[NS][NH], tl[NS][NH];
        threadgroup float4 ta[NS][NH][64];
        UNROLL for (int h = 0; h < NH; ++h) {
            if (lane == 0) { tm[sgid][h] = m[h]; tl[sgid][h] = l[h]; }
            ta[sgid][h][lane * 2] = a[h][0];
            ta[sgid][h][lane * 2 + 1] = a[h][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid) return;
        UNROLL for (int h = 0; h < NH; ++h) {
            float mm = tm[0][h];
            for (int i = 1; i < NS; ++i) mm = max(mm, tm[i][h]);
            a[h][0] = a[h][1] = 0;
            l[h] = 0;
            for (int i = 0; i < NS; ++i) {
                const float w = exp(tm[i][h] - mm);
                l[h] += w * tl[i][h];
                a[h][0] += w * ta[i][h][lane * 2];
                a[h][1] += w * ta[i][h][lane * 2 + 1];
            }
        }
    }
    UNROLL for (int h = 0; h < NH; ++h) {
        device const float4* g = (device const float4*)(P + (size_t)t * PA + (h0 + h) * 512 + 256) + lane * 2;
        device float4* o = (device float4*)(O + ((size_t)t * 16 + h0 + h) * 256) + lane * 2;
        const float inv = 1.0f / l[h];
        o[0] = a[h][0] * inv * sig(g[0]);
        o[1] = a[h][1] * inv * sig(g[1]);
    }
}

// ---------------------------------------------------------------------------
// Prefill
// ---------------------------------------------------------------------------

// idx_score for many tokens: each simdgroup scores 8 tokens (32 index queries)
// against 32 blocks at a time. Threadgroup (x, y): BR blocks from x*BR, nsg*8
// tokens from y*nsg*8.
kernel void pf_score(device const float* Q [[buffer(0)]], device const half* Pooled [[buffer(1)]],
                     device float* S [[buffer(2)]], constant int& t0 [[buffer(3)]], constant int& T [[buffer(4)]],
                     constant int& nb [[buffer(5)]], constant int& BR [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const int t = int(tg.y * nsg + sgid) * 8;
    if (t >= T) return;
    const int2 f = frag(lane);
    device const float* q = Q + (size_t)(t0 + t) * 512;
    const int b0 = int(tg.x) * BR, b1 = min(nb, b0 + BR);
    for (int b = b0; b < b1; b += 32) {
        simdgroup_float8x8 a[4][4];
        UNROLL for (int i = 0; i < 4; ++i) UNROLL for (int j = 0; j < 4; ++j) a[i][j] = simdgroup_float8x8(0);
        device const half* p = Pooled + (size_t)(b + f.y) * 128 + f.x;
        for (int k = 0; k < 128; k += 8) {
            simdgroup_float8x8 w[4], x;
            UNROLL for (int j = 0; j < 4; ++j) {
                float2 v(p[j * 1024 + k], p[j * 1024 + 128 + k]);
                w[j] = reinterpret_cast<thread simdgroup_float8x8&>(v);
            }
            UNROLL for (int i = 0; i < 4; ++i) {
                simdgroup_load(x, q + i * 1024 + k, 128);
                UNROLL for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(a[i][j], x, w[j], a[i][j]);
            }
        }
        // Rows 0-3 and 4-7 of every matrix are the 4 heads of one token.
        UNROLL for (int i = 0; i < 4; ++i) {
            const int tt = t + i * 2 + f.x / 4;
            UNROLL for (int j = 0; j < 4; ++j) {
                float2 v = max(reinterpret_cast<thread float2&>(a[i][j]), 0.0f);
                v += simd_shuffle_xor(v, 2);
                v += simd_shuffle_xor(v, 4);
                if ((f.x & 3) == 0 && tt < T) *(device float2*)(S + (size_t)tt * nb + b + j * 8 + f.y) = v;
            }
        }
    }
}

// attn() on the matrix units: one threadgroup per (token, kv head) with its 8
// query heads. Keys go 32 at a time; 4 simdgroups share the 256 dimensions.
kernel void attn_batch(device const float* Q [[buffer(0)]], device const char* Kc [[buffer(1)]],
                       device const char* Vc [[buffer(2)]], device const float* P [[buffer(3)]],
                       device float* O [[buffer(4)]], device const int* Sel [[buffer(5)]],
                       constant int& pos [[buffer(6)]], constant int& selStride [[buffer(7)]],
                       uint tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4][32][8];   // [simdgroup][key][head] scores over its dimensions
    threadgroup float weight[32][8], keep[8];
    const size_t t = tgid / 2, kvh = tgid % 2;
    const int n = pos + int(t) + 1, nb = n >> 2, tail = n & 3;
    device const int* sel = Sel + t * selStride;
    const int cnt = selStride ? sel[0] : nb;
    const int2 f = frag(lane);
    const int dim0 = sgid * 64;
    device const float* q = Q + (t * 16 + kvh * 8) * 256 + dim0;
    simdgroup_float8x8 a[8];   // [head][dimension]
    UNROLL for (int d = 0; d < 8; ++d) a[d] = simdgroup_float8x8(0);
    float2 m = -1e30f, l = 0;  // running softmax of heads 2*sgid, 2*sgid + 1
    for (int i = 0; i <= cnt; i += 8) {
        // This lane's rows: keys f.x, f.x + 8, f.x + 16, f.x + 24.
        size_t at[4];
        float2 ks[4], vs[4];
        UNROLL for (int j = 0; j < 4; ++j) {
            const int b = i + j * 2 + f.x / 4, block = b < cnt ? (selStride ? sel[1 + b] : b) : b == cnt ? nb : 0;
            at[j] = (((size_t)block * 4 + (f.x & 3)) * 2 + kvh) * QV;
            ks[j] = float2(*(device const half2*)(Kc + at[j] + 256 + sgid * 4));
            vs[j] = float2(*(device const half2*)(Vc + at[j] + 256 + sgid * 4));
        }
        simdgroup_float8x8 s[4];
        UNROLL for (int j = 0; j < 4; ++j) s[j] = simdgroup_float8x8(0);
        UNROLL for (int d = 0; d < 8; ++d) {
            simdgroup_float8x8 qt, k;
            simdgroup_load(qt, q + d * 8, 256, ulong2(0, 0), true);
            UNROLL for (int j = 0; j < 4; ++j) {
                reinterpret_cast<thread float2&>(k) = float2(*(device const char2*)(Kc + at[j] + dim0 + d * 8 + f.y)) * ks[j][d / 4];
                simdgroup_multiply_accumulate(s[j], k, qt, s[j]);
            }
        }
        UNROLL for (int j = 0; j < 4; ++j) simdgroup_store(s[j], &part[sgid][j * 8][0], 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int b = i + int(lane) / 4;
        const bool valid = b < cnt || (b == cnt && int(lane & 3) < tail);
        UNROLL for (int e = 0; e < 2; ++e) {
            const int h = sgid * 2 + e;
            const float v = valid ? (part[0][lane][h] + part[1][lane][h] + part[2][lane][h] + part[3][lane][h]) * 0.0625f : -1e30f;
            const float mx = max(m[e], simd_max(v)), c = exp(m[e] - mx), w = exp(v - mx);
            l[e] = l[e] * c + simd_sum(w);
            m[e] = mx;
            weight[lane][h] = w;
            if (lane == 0) keep[h] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 w[4];
        UNROLL for (int j = 0; j < 4; ++j) simdgroup_load(w[j], &weight[j * 8][0], 8, ulong2(0, 0), true);
        const float c = keep[f.x];
        UNROLL for (int d = 0; d < 8; ++d) {
            reinterpret_cast<thread float2&>(a[d]) *= c;
            UNROLL for (int j = 0; j < 4; ++j) {
                simdgroup_float8x8 v;
                reinterpret_cast<thread float2&>(v) = float2(*(device const char2*)(Vc + at[j] + dim0 + d * 8 + f.y)) * vs[j][d / 4];
                simdgroup_multiply_accumulate(a[d], w[j], v, a[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < 2) keep[sgid * 2 + lane] = 1.0f / l[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t head = kvh * 8 + f.x;
    device const float* g = P + t * PA + head * 512 + 256 + dim0 + f.y;
    device float* o = O + (t * 16 + head) * 256 + dim0 + f.y;
    UNROLL for (int d = 0; d < 8; ++d) {
        const float2 v = reinterpret_cast<thread float2&>(a[d]) * keep[f.x], z(g[d * 8], g[d * 8 + 1]);
        *(device packed_float2*)(o + d * 8) = v / (1.0f + exp(-z));
    }
}

INST("attn_step", attn<1, 16>)
INST("attn_short", attn<1, 4>)
