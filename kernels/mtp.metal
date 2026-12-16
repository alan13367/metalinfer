// ---------------------------------------------------------------------------
// MTP draft head input: rms-normalised hidden streams and token embedding go
// through one projection each and are summed per stream.
// ---------------------------------------------------------------------------
// RMS norm over a whole row of D values, one threadgroup (8 simdgroups) per row.
kernel void rms_row(device const float* X [[buffer(0)]], device const float* Sc [[buffer(1)]],
                    device float* Y [[buffer(2)]], constant int& D [[buffer(3)]], TG_ARGS) {
    const int n = D / 1024, o = int(sgid * 32 + lane) * n;
    device const float4* x = (device const float4*)(X + (size_t)tgid * D) + o;
    float ss = 0;
    for (int i = 0; i < n; ++i) ss += dot(x[i], x[i]);
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (lane == 0) red[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0;
    UNROLL for (int i = 0; i < 8; ++i) ss += red[i];
    const float inv = rsqrt(ss / float(D) + 1e-6f);
    device float4* y = (device float4*)(Y + (size_t)tgid * D) + o;
    device const float4* sc = (device const float4*)Sc + o;
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * sc[i];
}

// Files the final residual streams of T tokens under their position, for the
// draft head. grid = (2048, T)
kernel void hidden_push(device const float4* X [[buffer(0)]], device float4* Ring [[buffer(1)]],
                        constant int& pos [[buffer(2)]], constant int& ring [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    Ring[(size_t)((pos + int(gid.y)) & (ring - 1)) * H + gid.x] = X[(size_t)gid.y * H + gid.x];
}

// The most likely token of N*4096 logits: N threadgroups find their own best
// (8 simdgroups each), then one simdgroup picks among up to 32 of them.
kernel void argmax_part(device const float4* L [[buffer(0)]], device packed_float2* Best [[buffer(1)]], TG_ARGS) {
    threadgroup float2 red[8];
    const int o = int(tgid * 1024 + sgid * 128 + lane * 4);
    float m = -INFINITY;
    int at = 0;
    UNROLL for (int i = 0; i < 4; ++i) UNROLL for (int j = 0; j < 4; ++j) {
        const float v = L[o + i][j];
        if (v > m) { m = v; at = (o + i) * 4 + j; }
    }
    const float mx = simd_max(m);
    at = simd_min(m == mx ? at : INT_MAX);
    if (lane == 0) red[sgid] = float2(mx, as_type<float>(at));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid || lane) return;
    float2 b = red[0];
    UNROLL for (int i = 1; i < 8; ++i) if (red[i].x > b.x) b = red[i];
    Best[tgid] = packed_float2(b);
}

kernel void argmax_pick(device const packed_float2* Best [[buffer(0)]], device int* Id [[buffer(1)]],
                        constant int& n [[buffer(2)]], uint lane [[thread_index_in_simdgroup]]) {
    const float2 b = int(lane) < n ? float2(Best[lane]) : float2(-INFINITY, 0);
    const float mx = simd_max(b.x);
    const int id = simd_min(b.x == mx ? as_type<int>(b.y) : INT_MAX);
    if (lane == 0) *Id = id;
}

// X[t][s][j] = Hp[t][s][j] + Ep[t][j]; grid = (8192, T)
kernel void mtp_sum(device const float* Hp [[buffer(0)]], device const float* Ep [[buffer(1)]],
                    device float* X [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const size_t o = (size_t)gid.y * HC + gid.x;
    X[o] = Hp[o] + Ep[(size_t)gid.y * H + gid.x % H];
}
