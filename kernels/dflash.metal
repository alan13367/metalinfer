// ============================================================================
// DFlash-2, the draft model, for the sizes of both families: HS hidden, NH query
// heads of 128, which share KH key/value heads. Its matrices, norms and
// activations are in dense.metal. Rows of projections: q | k | v.
// ============================================================================
constant int DB = 8;    // places of a pass of the draft model
constant int DL = 5;    // layers, and streams of the large model it looks at

// Keeps the stream after one of the layers of the large model. HS / 512
// threadgroups of 4 simdgroups per token.
template <int HS>
kernel void df_tap(device const float4* X [[buffer(0)]], device half* Out [[buffer(1)]], device float* Sums [[buffer(2)]],
                   constant int& slot [[buffer(3)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / (HS / 128);
    const int at = idx % (HS / 128) * 128;
    put_input(Out + (size_t)t * DL * HS, Sums + (size_t)t * (DL * HS / 64), slot * HS + at, X[(size_t)t * (HS / 4) + at / 4 + lane], lane);
}

template <int HS> inline float df_eps() { return HS == 2048 ? 1e-6f : 1e-5f; }

// The keys and values of the context, for all layers at once. One simdgroup per
// token, layer and key/value head. P rows: [5 layers][k | v]; caches
// [layer][position & mask][KH heads][128].
template <int HS, int KH>
kernel void df_context(device const float4* P [[buffer(0)]], device const float4* Freq [[buffer(1)]], device const float4* Kn [[buffer(2)]],
                       device half4* Kc [[buffer(3)]], device half4* Vc [[buffer(4)]], constant int& pos [[buffer(5)]],
                       constant int& mask [[buffer(6)]], device const int* Depth [[buffer(7)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / (DL * KH), l = idx % (DL * KH) / KH, h = idx % KH;
    device const float4* p = P + (size_t)t * (DL * KH * 64) + l * (KH * 64) + h * 32;
    device const float4* n = Kn + l * 32;
    const float inv = rsqrt(simd_sum(dot(p[lane], p[lane])) / 128 + df_eps<HS>());
    const size_t d = (((size_t)l * (mask + 1) + ((pos + int(t)) & mask)) * KH + h) * 32 + lane;
    Kc[d] = half4(rotate_in(p[lane] * inv * n[lane], p[lane ^ 16] * inv * n[lane ^ 16], lane, pos + Depth[t], Freq));
    Vc[d] = half4(p[KH * 32 + lane]);
}

// A pass of the draft model holds one block of DB tokens, or shorter ones of several
// sequences, which do not see each other. Each has a dispatch of df_prep and df_attn with
// its caches: its tokens are `count` from `first` on, and the first one goes to `pos`.
// `starts` has a bit for every place where a block begins.

// df_context for the tokens of a block. Queries go to [key/value head][token][its heads][128].
template <int HS, int NH, int KH>
kernel void df_prep(device const float4* P [[buffer(0)]], device const float4* Freq [[buffer(1)]], device const float4* Qn [[buffer(2)]],
                    device const float4* Kn [[buffer(3)]], device half4* Q [[buffer(4)]], device half4* Kc [[buffer(5)]],
                    device half4* Vc [[buffer(6)]], constant int& pos [[buffer(7)]], constant int& mask [[buffer(8)]],
                    constant int& first [[buffer(9)]], constant int& count [[buffer(10)]], TG_ARGS) {
    constexpr uint PH = NH / KH;
    const uint idx = tgid * nsg + sgid, t = idx / (NH + KH), u = idx % (NH + KH);
    const int at = int(t) - first;
    if (at < 0 || at >= count) return;
    device const float4* src = P + (size_t)t * ((NH + 2 * KH) * 32) + u * 32;
    device const float4* n = u < NH ? Qn : Kn;
    const float inv = rsqrt(simd_sum(dot(src[lane], src[lane])) / 128 + df_eps<HS>());
    const half4 v = half4(rotate_in(src[lane] * inv * n[lane], src[lane ^ 16] * inv * n[lane ^ 16], lane, pos + at, Freq));
    if (u < NH) { Q[((u / PH) * DB * PH + t * PH + u % PH) * 32 + lane] = v; return; }
    const size_t d = ((size_t)((pos + at) & mask) * KH + (u - NH)) * 32 + lane;
    Kc[d] = v;
    Vc[d] = half4(src[KH * 32 + lane]);
}

// Attention in tiles of 8 queries by 8 keys: the heads of 1 or 2 tokens that share a
// key/value head. All tokens see `window` tokens before the block, and the whole block;
// with CAUSAL, each sees `window` before itself and nothing after it. The trained norms
// keep a score below 56, so exp() needs no running maximum. 4 simdgroups take turns at
// the key blocks.
template <int NH, int KH, bool CAUSAL>
kernel void df_attn(device const half* Q [[buffer(0)]], device const half* Kc [[buffer(1)]], device const half* Vc [[buffer(2)]],
                    device const float* P [[buffer(3)]], device half* Out [[buffer(4)]], device float* Sums [[buffer(5)]],
                    constant int& pos [[buffer(6)]], constant int& window [[buffer(7)]], constant int& mask [[buffer(8)]],
                    constant int& first [[buffer(9)]], constant int& count [[buffer(10)]], TG_ARGS) {
    constexpr int NS = 4, PH = NH / KH;
    static_assert(!CAUSAL || PH == 8, "the queries of a tile have to see the same keys");
    const int row0 = int(tgid) * 8, kvh = row0 / (DB * PH), at0 = row0 % (DB * PH) / PH - first, t = CAUSAL ? at0 : 0;
    if (at0 < 0 || at0 >= count) return;
    const int n = pos + (CAUSAL ? t + 1 : count), lo = max(0, pos + t - window);
    const int2 f = frag(lane);
    device const half* q = Q + (size_t)row0 * 128;
    simdgroup_float8x8 o[16];
    float l = 0;
    UNROLL for (int d = 0; d < 16; ++d) o[d] = simdgroup_float8x8(0);
    for (int b = lo / 8 + int(sgid); b * 8 < n; b += NS) {
        const size_t at = ((size_t)((b * 8) & mask) * KH + kvh) * 128;
        simdgroup_float8x8 s = simdgroup_float8x8(0);
        UNROLL for (int d = 0; d < 16; ++d) {
            simdgroup_half8x8 kt, qt;
            simdgroup_load(kt, Kc + at + d * 8, KH * 128, ulong2(0, 0), true);
            simdgroup_load(qt, q + d * 8, 128);
            simdgroup_multiply_accumulate(s, widen(qt), widen(kt), s);
        }
        const int2 key = b * 8 + f.y + int2(0, 1);
        thread float2& z = reinterpret_cast<thread float2&>(s);
        z = select(float2(0), exp(z * 0.08838834764831845f), key >= lo && key < n);   // 1/sqrt(128)
        l += z.x + z.y;
        UNROLL for (int d = 0; d < 16; ++d) {
            simdgroup_half8x8 vt;
            simdgroup_load(vt, Vc + at + d * 8, KH * 128);
            simdgroup_multiply_accumulate(o[d], s, widen(vt), o[d]);
        }
    }
    threadgroup float part[NS][8][128];
    threadgroup float len[NS][8];
    UNROLL for (int d = 0; d < 16; ++d) simdgroup_store(o[d], &part[sgid][0][d * 8], 128);
    float z = l;
    z += simd_shuffle_xor(z, 1);
    z += simd_shuffle_xor(z, 8);
    if ((lane & 9) == 0) len[sgid][f.x] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = sgid; r < 8; r += NS) {
        float4 v = 0;
        float sum = 0;
        UNROLL for (int s = 0; s < NS; ++s) { v += ((threadgroup const float4*)part[s][r])[lane]; sum += len[s][r]; }
        const int row = row0 + r, token = row % (DB * PH) / PH, head = kvh * PH + row % PH;
        put_input(Out + (size_t)token * (NH * 128), Sums + (size_t)token * (NH * 2), head * 128, v / sum, lane);
    }
}

// One of the convolutions over a block: each value and the one of the token
// before it, weighted by Base[2][HS] + Dyn[t][2][HS / 16], where 16 neighbours
// share a Dyn. The first token has none before it.
template <int HS> inline float4 df_conv(float4 now, float4 before, device const float* Base, device const float* dyn, int at) {
    return (((device const float4*)(Base + at))[0] + dyn[at / 16]) * now +
           (((device const float4*)(Base + HS + at))[0] + dyn[HS / 16 + at / 16]) * before;
}

// On the normalised inputs of a block.
template <int HS>
kernel void df_before(device const half* In [[buffer(0)]], device const float* Dyn [[buffer(1)]], device const float* Base [[buffer(2)]],
                      device half* Out [[buffer(3)]], device float* Sums [[buffer(4)]], constant int& starts [[buffer(5)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / (HS / 128);
    const int at = idx % (HS / 128) * 128, i = at + lane * 4;
    device const half* x = In + (size_t)t * HS + i;
    const float4 now = float4(*(device const half4*)x), before = starts >> t & 1 ? float4(0) : float4(*(device const half4*)(x - HS));
    put_input(Out + (size_t)t * HS, Sums + (size_t)t * (HS / 64), at, df_conv<HS>(now, before, Base, Dyn + (size_t)t * (HS / 4), i) / kIn, lane);
}

// On its output Y, which joins the stream; then the norm of the next block.
template <int HS>
kernel void df_after(device float4* X [[buffer(0)]], device const float* Y [[buffer(1)]], device const float* Dyn [[buffer(2)]],
                     device const float* Base [[buffer(3)]], device const float4* N2 [[buffer(4)]], device half* Out [[buffer(5)]],
                     device float* Sums [[buffer(6)]], constant int& mlp [[buffer(7)]], constant int& starts [[buffer(8)]], TG_ARGS) {
    constexpr int R = HS / 512;
    X += (size_t)tgid * (HS / 4);
    Y += (size_t)tgid * HS;
    const float k = mlp ? 1.0f / kAct : 1.0f;
    threadgroup float part[8];
    float4 x[R];
    float ss = 0;
    for (int r = 0; r < R; ++r) {
        const int i = (r * 128 + sgid * 32 + lane) * 4;
        const float4 now = *(device const float4*)(Y + i), before = starts >> tgid & 1 ? float4(0) : *(device const float4*)(Y + i - HS);
        x[r] = X[i / 4] + df_conv<HS>(now, before, Base + 2 * HS, Dyn + (size_t)tgid * (HS / 4) + HS / 8, i) * k;
        X[i / 4] = x[r];
        ss += dot(x[r], x[r]);
    }
    const float inv = rsqrt(tg_sum(ss, part, sgid, nsg, lane) / HS + df_eps<HS>());
    for (int r = 0; r < R; ++r)
        put_input(Out + (size_t)tgid * HS, Sums + (size_t)tgid * (HS / 64), (r * 4 + sgid) * 128, x[r] * inv * N2[r * 128 + sgid * 32 + lane], lane);
}

// Y[t][256] = X[t] . W, W plain bf16. One simdgroup per value.
template <int HS>
kernel void df_rank(device const bfloat4* W [[buffer(0)]], device const half4* X [[buffer(1)]], device float* Y [[buffer(2)]], TG_ARGS) {
    const uint idx = tgid * nsg + sgid, t = idx / 256, r = idx % 256;
    W += (size_t)r * (HS / 4);
    X += (size_t)t * (HS / 4);
    float z = 0;
    for (int i = lane; i < HS / 4; i += 32) z += dot(float4(W[i]), float4(X[i]));
    z = simd_sum(z) / kIn;
    if (lane == 0) Y[idx] = z;
}

// The inputs of a matrix as plain floats, for the kernels in matvec.metal.
kernel void df_plain(device const half4* X [[buffer(0)]], device float4* Y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    Y[i] = float4(X[i]) / kIn;
}

#define DFLASH(HS, NH, KH, CAUSAL) \
    INST("df_tap_" #HS, df_tap<HS>) \
    INST("df_context_" #HS, df_context<HS, KH>) \
    INST("df_prep_" #HS, df_prep<HS, NH, KH>) \
    INST("df_attn_" #HS, df_attn<NH, KH, CAUSAL>) \
    INST("df_before_" #HS, df_before<HS>) \
    INST("df_after_" #HS, df_after<HS>) \
    INST("df_rank_" #HS, df_rank<HS>)
DFLASH(6656, 32, 8, false)
DFLASH(2048, 16, 2, true)
