// ============================================================================
// The vision tower of Muse Glimmer: a transformer of 50 blocks over patches of
// 14x14 pixels, most of which only look within windows of 32x32 patches. An
// adapter then makes one embedding for the text model of every 2x2 patches.
//
// Patches are ordered by window, and within one by token, so four rows in a row
// make up a token and a window is one range of rows. At has the row and column of
// every patch. All ranges but the last are multiples of 64 long.
//
// The matrices run on qmm() in matmul.metal, without their biases, which the
// kernel after each of them adds.
// ============================================================================

constant int GVW = 1536;      // width
constant int GVD = 96;        // values per head
constant int GVGRID = 32;     // the learned positions are a grid of 32x32
constant int GVIN = 1176;     // values of a patch: 2 frames x rgb x 14 x 14
constant int GVPAD = 1216;    // the same, padded to a multiple of 64

// Pixels of every patch, -1 to 1, the way the first matrix wants them: twice,
// because it takes two frames of a video. Zeros the padding, because the matrix
// kernel reads the next row of weights there. grid = (1216, patches)
kernel void gv_pixels(device const uchar* Rgb [[buffer(0)]], device const int2* At [[buffer(1)]], device float* X [[buffer(2)]],
                      constant int& cols [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const int i = gid.x, colour = i % 588 / 196;
    const int2 at = At[gid.y] * 14 + int2(i % 196 / 14, i % 14);
    X[(size_t)gid.y * GVPAD + i] = i < GVIN ? float(Rgb[((size_t)at.x * cols * 14 + at.y) * 3 + colour]) / 127.5f - 1.0f : 0.0f;
}

// X = embedded patches + learned positions, stretched to the picture and fading
// to zero beyond the centres of the outermost ones. The model was trained with
// rows and columns swapped here: patches are counted row by row, but their
// positions column by column. grid = (1536, patches)
kernel void gv_start(device const float* Y [[buffer(0)]], device const bfloat* Pos [[buffer(1)]], device const int2* At [[buffer(2)]],
                     device float* X [[buffer(3)]], constant int& rows [[buffer(4)]], constant int& cols [[buffer(5)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const int p = At[gid.y].x * cols + At[gid.y].y;
    const float2 at = (float2(p / rows, p % rows) + 0.5f) * float(GVGRID) / float2(cols, rows) - 0.5f;
    const int2 a = int2(floor(at));
    const float2 f = at - float2(a);
    auto pos = [&](int r, int c) {
        return r < 0 || c < 0 || r >= GVGRID || c >= GVGRID ? 0.0f : float(Pos[(r * GVGRID + c) * GVW + gid.x]);
    };
    const size_t i = (size_t)gid.y * GVW + gid.x;
    X[i] = Y[i] + mix(mix(pos(a.x, a.y), pos(a.x, a.y + 1), f.y), mix(pos(a.x + 1, a.y), pos(a.x + 1, a.y + 1), f.y), f.x);
}

// Queries, keys and values with their bias, by head: [head][patch][96]. Queries
// and keys are rotated by the column of the patch in one half of the pairs and by
// its row in the other; Turn has cos and sin per row or column and frequency.
// The values that fill up the last 16 patches are zeros: the attention gives them
// a weight of 0, which would not make up for a NaN.
// grid = (1536, patches rounded up to 16)
kernel void gv_heads(device const float* Y [[buffer(0)]], device const bfloat* Bq [[buffer(1)]], device const bfloat* Bk [[buffer(2)]],
                     device const bfloat* Bv [[buffer(3)]], device const float2* Turn [[buffer(4)]], device const int2* At [[buffer(5)]],
                     device half* Q [[buffer(6)]], device half* K [[buffer(7)]], device half* V [[buffer(8)]],
                     constant int& stride [[buffer(9)]], constant int& P [[buffer(10)]], uint2 gid [[thread_position_in_grid]]) {
    const int head = gid.x / GVD, d = gid.x % GVD, other = d < GVD / 2 ? d + GVD / 2 : d - GVD / 2, i = d % (GVD / 2);
    const bool real = int(gid.y) < P;
    const int2 at = real ? At[gid.y] : int2(0);
    const float2 r = Turn[(i < GVD / 4 ? at.y : at.x) * (GVD / 4) + i % (GVD / 4)];
    const float s = d < GVD / 2 ? -r.y : r.y;
    device const float* y = Y + (size_t)gid.y * GVW * 3;
    const int a = head * GVD + d, b = head * GVD + other;
    const size_t to = ((size_t)head * stride + gid.y) * GVD + d;
    Q[to] = half(((y[a] + float(Bq[a])) * r.x + (y[b] + float(Bq[b])) * s) * 0.10206207f);   // 1/sqrt(96)
    K[to] = half((y[GVW + a] + float(Bk[a])) * r.x + (y[GVW + b] + float(Bk[b])) * s);
    V[to] = real ? half(y[2 * GVW + a] + float(Bv[a])) : 0.0h;
}

// Every patch attends to those in its range, which Range has for every 16
// patches. One threadgroup per (TQ*8*nsg patches, head); each simdgroup goes
// through the keys 16 at a time, with a running softmax, like vis_attn().
template <int TQ>
kernel void gv_attn(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
                    device float* O [[buffer(3)]], device const int2* Range [[buffer(4)]], constant int& P [[buffer(5)]],
                    constant int& stride [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint sgid [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr int N = GVD / 8;
    const int first = int(tg.x * nsg + sgid) * TQ * 8;
    if (first >= P) return;
    const int lo = Range[first / 16].x, hi = Range[first / 16].y;
    const int2 f = frag(lane);
    const size_t head = (size_t)tg.y * stride * GVD;
    simdgroup_float8x8 q[TQ][N], a[TQ][N];
    float m[TQ], l[TQ];   // of this lane's row; l only over its own columns
    UNROLL for (int i = 0; i < TQ; ++i) {
        m[i] = -1e30f;
        l[i] = 0;
        UNROLL for (int d = 0; d < N; ++d) {
            reinterpret_cast<thread float2&>(q[i][d]) = float2(*(device const half2*)(Q + head + (first + i * 8 + f.x) * GVD + d * 8 + f.y));
            a[i][d] = simdgroup_float8x8(0);
        }
    }
    auto acrossRow = [&](float v) { v = max(v, simd_shuffle_xor(v, 1)); return max(v, simd_shuffle_xor(v, 8)); };
    for (int k0 = lo; k0 < hi; k0 += 16) {
        simdgroup_float8x8 s[TQ][2];
        UNROLL for (int i = 0; i < TQ; ++i) UNROLL for (int j = 0; j < 2; ++j) s[i][j] = simdgroup_float8x8(0);
        UNROLL for (int d = 0; d < N; ++d) UNROLL for (int j = 0; j < 2; ++j) {
            device const half* k = K + head + (k0 + j * 8 + f.y) * GVD + d * 8 + f.x;
            float2 v(k[0], k[GVD]);
            const simdgroup_float8x8 kt = reinterpret_cast<thread simdgroup_float8x8&>(v);
            UNROLL for (int i = 0; i < TQ; ++i) simdgroup_multiply_accumulate(s[i][j], q[i][d], kt, s[i][j]);
        }
        const bool tail = k0 + 16 > hi;
        UNROLL for (int i = 0; i < TQ; ++i) {
            thread float2 &x = reinterpret_cast<thread float2&>(s[i][0]), &y = reinterpret_cast<thread float2&>(s[i][1]);
            if (tail) {   // a range has a multiple of 4 patches
                x = select(x, float2(-1e30f), k0 + f.y >= hi);
                y = select(y, float2(-1e30f), k0 + 8 + f.y >= hi);
            }
            const float most = max(m[i], acrossRow(max(max(x.x, x.y), max(y.x, y.y)))), c = exp(m[i] - most);
            m[i] = most;
            x = exp(x - most);
            y = exp(y - most);
            l[i] = l[i] * c + x.x + x.y + y.x + y.y;
            UNROLL for (int d = 0; d < N; ++d) reinterpret_cast<thread float2&>(a[i][d]) *= c;
        }
        UNROLL for (int d = 0; d < N; ++d) UNROLL for (int j = 0; j < 2; ++j) {
            float2 v = float2(*(device const half2*)(V + head + (k0 + j * 8 + f.x) * GVD + d * 8 + f.y));
            const simdgroup_float8x8 vs = reinterpret_cast<thread simdgroup_float8x8&>(v);
            UNROLL for (int i = 0; i < TQ; ++i) simdgroup_multiply_accumulate(a[i][d], s[i][j], vs, a[i][d]);
        }
    }
    UNROLL for (int i = 0; i < TQ; ++i) {
        float sum = l[i] + simd_shuffle_xor(l[i], 1);
        sum += simd_shuffle_xor(sum, 8);
        device float* o = O + (size_t)(first + i * 8 + f.x) * GVW + tg.y * GVD + f.y;
        UNROLL for (int d = 0; d < N; ++d) *(device packed_float2*)(o + d * 8) = reinterpret_cast<thread float2&>(a[i][d]) / sum;
    }
}
INST("gv_attn", gv_attn<2>)

// X += Y + bias. grid = (1536, patches)
kernel void gv_add(device float* X [[buffer(0)]], device const float* Y [[buffer(1)]], device const bfloat* Bias [[buffer(2)]],
                   uint2 gid [[thread_position_in_grid]]) {
    const size_t i = (size_t)gid.y * GVW + gid.x;
    X[i] += Y[i] + float(Bias[gid.x]);
}

// The exact GELU, of the MLP and of the adapter, which has no bias.
// grid = (width, rows)
kernel void gv_gelu(device float* Y [[buffer(0)]], device const bfloat* Bias [[buffer(1)]], constant int& width [[buffer(2)]],
                    constant int& biased [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    device float& y = Y[(size_t)gid.y * width + gid.x];
    y = gelu_exact(biased ? y + float(Bias[gid.x]) : y);
}

// Joins the 4 patches of a token: value i of all four, then value i + 1.
// grid = (6144, tokens)
kernel void gv_join(device const float* Y [[buffer(0)]], device float* Z [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    Z[(size_t)gid.y * GVW * 4 + gid.x] = Y[((size_t)gid.y * 4 + gid.x % 4) * GVW + gid.x / 4];
}

// The embeddings, scaled to a mean square of 1 like those of text, and in the
// order of the text: row by row. One threadgroup of 4 simdgroups per token.
kernel void gv_out(device const float4* Y [[buffer(0)]], device const int2* At [[buffer(1)]], device half4* E [[buffer(2)]],
                   constant int& cols [[buffer(3)]], TG_ARGS) {
    device const float4* y = Y + (size_t)tgid * (GH / 4);
    const int2 at = At[tgid * 4] / 2;
    float4 x[13];
    float ss = 0;
    for (int r = 0; r < 13; ++r) { x[r] = y[r * 128 + sgid * 32 + lane]; ss += dot(x[r], x[r]); }
    threadgroup float part[8];
    const float inv = rsqrt(tg_sum(ss, part, sgid, nsg, lane) / GH + 1e-5f);
    for (int r = 0; r < 13; ++r) E[((size_t)at.x * cols + at.y) * (GH / 4) + r * 128 + sgid * 32 + lane] = half4(x[r] * inv);
}

// The embeddings of a picture, over those of its placeholders. grid = (1664, tokens)
kernel void gl_image(device const half4* E [[buffer(0)]], device float4* X [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    const size_t i = (size_t)gid.y * (GH / 4) + gid.x;
    X[i] = float4(E[i]);
}

INST("qmm_gv_patch", qmm<16, 64, 1216, 4, 1216, 1176>)
INST("qmm_gv_patch_rest", qmm<16, 64, 1216, 1, 1216, 1176>)
INST("qmm_gv_down", qmm<16, 64, 8960, 4, 8960>)
INST("qmm_gv_down_rest", qmm<16, 64, 8960, 1, 8960>)
INST("qmm_gv_merge", qmm<16, 64, 6144, 4, 6144>)
INST("qmm_gv_merge_rest", qmm<16, 64, 6144, 1, 6144>)
INST("qmm_gv_adapt", qmm<16, 64, 4096, 4, 4096>)
INST("qmm_gv_adapt_rest", qmm<16, 64, 4096, 1, 4096>)
