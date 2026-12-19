// ============================================================================
// The vision tower: a transformer of 27 blocks over patches of 16x16 pixels,
// and a merger that makes one embedding for the text model of every 2x2 patches.
//
// Patches are in the order of those 2x2 blocks, so that four rows in a row make
// up a token. The matrices run on qmm() in matmul.metal, without their biases,
// which the kernel after each of them adds.
// ============================================================================

constant int VW = 1152;     // width
constant int VD = 72;       // values per head
constant int VM = 4352;     // MLP width: 4304, padded to a multiple of 64
constant int VMLP = 4304;
constant int VGRID = 48;    // the learned positions are a grid of 48x48

// Row and column of a patch in a picture that is `cols` tokens wide.
inline int2 patchAt(int p, int cols) {
    const int token = p / 4;
    return int2(token / cols, token % cols) * 2 + int2(p % 4 / 2, p % 2);
}

// Pixels of every patch, -1 to 1, the way the first matrix wants them: twice,
// because it takes two frames of a video. grid = (768, patches)
kernel void vis_pixels(device const uchar* Rgb [[buffer(0)]], device float* X [[buffer(1)]],
                       constant int& cols [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const int i = gid.x;
    const int2 at = patchAt(gid.y, cols) * 16 + int2(i / 48, i % 48 / 3);
    const float v = float(Rgb[((size_t)at.x * cols * 32 + at.y) * 3 + i % 3]) / 127.5f - 1.0f;
    X[(size_t)gid.y * 1536 + i] = v;
    X[(size_t)gid.y * 1536 + 768 + i] = v;
}

// X = embedded patches + bias + learned positions, stretched to the picture.
// grid = (1152, patches)
kernel void vis_start(device const float* Y [[buffer(0)]], device const bfloat* Bias [[buffer(1)]],
                      device const bfloat* Pos [[buffer(2)]], device float* X [[buffer(3)]],
                      constant int& rows [[buffer(4)]], constant int& cols [[buffer(5)]], uint2 gid [[thread_position_in_grid]]) {
    const float2 at = float2(patchAt(gid.y, cols)) * float(VGRID - 1) / float2(rows * 2 - 1, cols * 2 - 1);
    const int2 a = int2(at), b = min(a + 1, VGRID - 1);
    const float2 f = at - float2(a);
    auto pos = [&](int r, int c) { return float(Pos[(r * VGRID + c) * VW + gid.x]); };
    const float p = mix(mix(pos(a.x, a.y), pos(a.x, b.y), f.y), mix(pos(b.x, a.y), pos(b.x, b.y), f.y), f.x);
    const size_t i = (size_t)gid.y * VW + gid.x;
    X[i] = Y[i] + float(Bias[gid.x]) + p;
}

// Layer normalisation of rows of `WIDTH` values, one simdgroup per patch. EPS is in
// millionths.
template <int WIDTH, int EPS>
kernel void layer_norm(device const packed_float4* X [[buffer(0)]], device const packed_bfloat4* W [[buffer(1)]],
                       device const packed_bfloat4* Bias [[buffer(2)]], device packed_float4* Y [[buffer(3)]], TG_ARGS) {
    const size_t p = tgid * nsg + sgid;
    const int n = WIDTH / 4 / 32;
    float4 v[WIDTH / 4 / 32], sum = 0, square = 0;
    UNROLL for (int i = 0; i < n; ++i) { v[i] = float4(X[p * (WIDTH / 4) + lane * n + i]); sum += v[i]; }
    const float mean = simd_sum(dot(sum, 1.0f)) / WIDTH;
    UNROLL for (int i = 0; i < n; ++i) { v[i] -= mean; square += v[i] * v[i]; }
    const float inv = rsqrt(simd_sum(dot(square, 1.0f)) / WIDTH + EPS * 1e-6f);
    UNROLL for (int i = 0; i < n; ++i)
        Y[p * (WIDTH / 4) + lane * n + i] = v[i] * inv * float4(bfloat4(W[lane * n + i])) + float4(bfloat4(Bias[lane * n + i]));
}
INST("vis_norm", layer_norm<1152, 1>)
INST("gv_norm", layer_norm<1536, 10>)

// Queries, keys and values with their bias, by head: [head][patch][72]. Queries
// and keys are rotated by the row of the patch in one half of the pairs and by
// its column in the other; Turn has cos and sin per row or column and frequency.
// The values that fill up the last 16 patches are zeros: the attention gives them
// a weight of 0, which would not make up for a NaN left there by an earlier pass.
// grid = (1152, patches rounded up to 16)
kernel void vis_qkv(device const float* Y [[buffer(0)]], device const bfloat* Bias [[buffer(1)]],
                    device const float2* Turn [[buffer(2)]], device half* Q [[buffer(3)]], device half* K [[buffer(4)]],
                    device half* V [[buffer(5)]], constant int& cols [[buffer(6)]], constant int& stride [[buffer(7)]],
                    constant int& P [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    const int head = gid.x / VD, d = gid.x % VD, other = d < VD / 2 ? d + VD / 2 : d - VD / 2, i = d % (VD / 2);
    const int2 at = patchAt(gid.y, cols);
    const float2 r = Turn[(i < VD / 4 ? at.x : at.y) * (VD / 4) + i % (VD / 4)];
    const float s = d < VD / 2 ? -r.y : r.y;
    device const float* y = Y + (size_t)gid.y * VW * 3;
    auto turned = [&](int part) {
        const int a = part * VW + head * VD;
        return (y[a + d] + float(Bias[a + d])) * r.x + (y[a + other] + float(Bias[a + other])) * s;
    };
    const size_t to = ((size_t)head * stride + gid.y) * VD + d;
    Q[to] = half(turned(0) * 0.11785113f);   // 1/sqrt(72)
    K[to] = half(turned(1));
    V[to] = int(gid.y) < P ? half(y[2 * VW + gid.x] + float(Bias[2 * VW + gid.x])) : 0.0h;
}

// Every patch attends to every other. One threadgroup per (16*nsg patches, head);
// each simdgroup takes 16 patches and goes through all keys, 16 at a time, with
// a running softmax. Nothing is shared, so there are no barriers.
kernel void vis_attn(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
                     device float* O [[buffer(3)]], constant int& P [[buffer(4)]], constant int& stride [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int N = VD / 8;
    const int first = int(tg.x * nsg + sgid) * 16;
    if (first >= P) return;
    const int2 f = frag(lane);
    const size_t head = (size_t)tg.y * stride * VD;
    simdgroup_float8x8 q[2][N], a[2][N];
    UNROLL for (int i = 0; i < 2; ++i) UNROLL for (int d = 0; d < N; ++d) {
        reinterpret_cast<thread float2&>(q[i][d]) = float2(*(device const half2*)(Q + head + (first + i * 8 + f.x) * VD + d * 8 + f.y));
        a[i][d] = simdgroup_float8x8(0);
    }
    float m[2] = {-1e30f, -1e30f}, l[2] = {0, 0};   // of this lane's row; l only over its own columns
    auto acrossRow = [&](float v) { v = max(v, simd_shuffle_xor(v, 1)); return max(v, simd_shuffle_xor(v, 8)); };
    for (int k0 = 0; k0 < P; k0 += 16) {
        simdgroup_float8x8 s[2][2];
        UNROLL for (int i = 0; i < 2; ++i) UNROLL for (int j = 0; j < 2; ++j) s[i][j] = simdgroup_float8x8(0);
        UNROLL for (int d = 0; d < N; ++d) UNROLL for (int j = 0; j < 2; ++j) {
            device const half* k = K + head + (k0 + j * 8 + f.y) * VD + d * 8 + f.x;
            float2 v(k[0], k[VD]);
            const simdgroup_float8x8 kt = reinterpret_cast<thread simdgroup_float8x8&>(v);
            UNROLL for (int i = 0; i < 2; ++i) simdgroup_multiply_accumulate(s[i][j], q[i][d], kt, s[i][j]);
        }
        const bool tail = k0 + 16 > P;
        UNROLL for (int i = 0; i < 2; ++i) {
            thread float2 &x = reinterpret_cast<thread float2&>(s[i][0]), &y = reinterpret_cast<thread float2&>(s[i][1]);
            if (tail) {   // P is a multiple of 4
                x = select(x, float2(-1e30f), k0 + f.y >= P);
                y = select(y, float2(-1e30f), k0 + 8 + f.y >= P);
            }
            const float most = max(m[i], acrossRow(max(max(x.x, x.y), max(y.x, y.y)))), c = exp(m[i] - most);
            m[i] = most;
            x = exp(x - most);
            y = exp(y - most);
            l[i] = l[i] * c + x.x + x.y + y.x + y.y;
            UNROLL for (int d = 0; d < N; ++d) reinterpret_cast<thread float2&>(a[i][d]) *= c;
        }
        UNROLL for (int d = 0; d < N; ++d) UNROLL for (int j = 0; j < 2; ++j) {
            float2 v = float2(*(device const half2*)(V + head + (k0 + j * 8 + f.x) * VD + d * 8 + f.y));
            const simdgroup_float8x8 vs = reinterpret_cast<thread simdgroup_float8x8&>(v);
            UNROLL for (int i = 0; i < 2; ++i) simdgroup_multiply_accumulate(a[i][d], s[i][j], vs, a[i][d]);
        }
    }
    UNROLL for (int i = 0; i < 2; ++i) {
        float sum = l[i] + simd_shuffle_xor(l[i], 1);
        sum += simd_shuffle_xor(sum, 8);
        device float* o = O + (size_t)(first + i * 8 + f.x) * VW + tg.y * VD + f.y;
        UNROLL for (int d = 0; d < N; ++d) *(device packed_float2*)(o + d * 8) = reinterpret_cast<thread float2&>(a[i][d]) / sum;
    }
}

// X += Y + bias. grid = (1152, patches)
kernel void vis_add(device float* X [[buffer(0)]], device const float* Y [[buffer(1)]], device const bfloat* Bias [[buffer(2)]],
                    uint2 gid [[thread_position_in_grid]]) {
    const size_t i = (size_t)gid.y * VW + gid.x;
    X[i] += Y[i] + float(Bias[gid.x]);
}

// The MLP's activation, a GELU with tanh. Zeros the padding. grid = (4352, patches)
kernel void vis_gelu(device float* Y [[buffer(0)]], device const bfloat* Bias [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    device float& y = Y[(size_t)gid.y * VM + gid.x];
    if (int(gid.x) >= VMLP) { y = 0; return; }
    const float x = y + float(Bias[gid.x]), u = 0.7978845608f * (x + 0.044715f * x * x * x);
    y = 0.5f * x * (1.0f + tanh(clamp(u, -20.0f, 20.0f)));
}

// The GELU without an approximation in its formula.
inline float gelu_exact(float x) {
    const float z = min(abs(x) * 0.7071067812f, 9.0f), t = 1.0f / (1.0f + 0.3275911f * z);
    // Abramowitz and Stegun 7.1.26, good to 1.5e-7. `upper` is half of erfc.
    const float upper = 0.5f * exp(-z * z) * t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return x * (x < 0 ? upper : 1.0f - upper);
}

// The merger's activation. grid = (4608, tokens)
kernel void vis_gelu_exact(device float* Y [[buffer(0)]], device const bfloat* Bias [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    device float& y = Y[(size_t)gid.y * VW * 4 + gid.x];
    y = gelu_exact(y + float(Bias[gid.x]));
}

// The embeddings. grid = (2048, tokens)
kernel void vis_out(device const float* Y [[buffer(0)]], device const bfloat* Bias [[buffer(1)]], device half* E [[buffer(2)]],
                    uint2 gid [[thread_position_in_grid]]) {
    const size_t i = (size_t)gid.y * H + gid.x;
    E[i] = half(Y[i] + float(Bias[gid.x]));
}
