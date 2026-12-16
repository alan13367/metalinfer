// ============================================================================
// Buffers shared with the Neural Engine: fp16, one row of 256 tokens per channel.
// ============================================================================

constant int ANE_T = 256;

// H[channel][token] = X[token][channel], 4x4 values per thread.
// grid = (channels / 4, tokens / 4)
kernel void ane_put(device const float* X [[buffer(0)]], device half4* H [[buffer(1)]],
                    constant int& stride [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    device const float4* x = (device const float4*)(X + (size_t)g.y * 4 * stride) + g.x;
    float4x4 v;
    UNROLL for (int t = 0; t < 4; ++t) v[t] = x[t * stride / 4];
    v = transpose(v);
    UNROLL for (int c = 0; c < 4; ++c) H[(g.x * 4 + c) * (ANE_T / 4) + g.y] = half4(v[c]);
}

// The way back.
kernel void ane_get(device const half4* H [[buffer(0)]], device float* Y [[buffer(1)]],
                    constant int& stride [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    device float4* y = (device float4*)(Y + (size_t)g.y * 4 * stride) + g.x;
    float4x4 v;
    UNROLL for (int c = 0; c < 4; ++c) v[c] = float4(H[(g.x * 4 + c) * (ANE_T / 4) + g.y]);
    v = transpose(v);
    UNROLL for (int t = 0; t < 4; ++t) y[t * stride / 4] = v[t];
}

// hc_norm that also keeps the factors: R[token][stream] = 1 / RMS.
kernel void ane_norm(device float* X [[buffer(0)]], device const float* Br [[buffer(1)]], device const float* Dn [[buffer(2)]],
                     device const float* Sc [[buffer(3)]], device float* N [[buffer(4)]], device float* R [[buffer(5)]],
                     constant int& write [[buffer(6)]], TG_ARGS) {
    const uint t = tgid / 4, s = tgid % 4, o = (sgid * 32 + lane) * 2;
    device float4* x = (device float4*)(X + (size_t)tgid * H) + o;
    device float4* n = (device float4*)(N + (size_t)tgid * H) + o;
    device const float4* sc = (device const float4*)(Sc + s * H) + o;
    float4 a = x[0], b = x[1];
    if (write) {
        device const float4* br = (device const float4*)(Br + (size_t)t * H) + o;
        const float g = Dn[t * DN + 256 + s];
        a += br[0] * g; b += br[1] * g;
        x[0] = a; x[1] = b;
    }
    threadgroup float red[8];
    float ss = simd_sum(dot(a, a) + dot(b, b));
    if (lane == 0) red[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0;
    UNROLL for (int i = 0; i < 8; ++i) ss += red[i];
    const float inv = rsqrt(ss / float(H) + 1e-6f);
    n[0] = a * inv * sc[0];
    n[1] = b * inv * sc[1];
    if (lane == 0 && sgid == 0) R[tgid] = inv;
}

// ane_put of one residual stream, divided by its RMS.
kernel void ane_put_stream(device const float* X [[buffer(0)]], device const float* R [[buffer(1)]], device half4* Y [[buffer(2)]],
                           uint2 g [[thread_position_in_grid]]) {
    device const float4* x = (device const float4*)(X + (size_t)g.y * 4 * HC) + g.x;
    float4x4 v;
    UNROLL for (int t = 0; t < 4; ++t) v[t] = x[t * HC / 4] * R[(g.y * 4 + t) * 4];
    v = transpose(v);
    UNROLL for (int c = 0; c < 4; ++c) Y[(g.x * 4 + c) * (ANE_T / 4) + g.y] = half4(v[c]);
}

// Gates of a block's output relative to the RMS of the streams. grid = (4, tokens)
kernel void ane_put_gates(device const float* Dn [[buffer(0)]], device const float* R [[buffer(1)]], device half* G [[buffer(2)]],
                          uint2 g [[thread_position_in_grid]]) {
    G[g.x * ANE_T + g.y] = half(Dn[g.y * DN + 256 + g.x] * R[g.y * 4 + g.x]);
}

// Gates from the Neural Engine, which leaves the sigmoid to us. grid = (4, tokens)
kernel void ane_get_gates(device const half* G [[buffer(0)]], device float* Dn [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
    Dn[g.y * DN + 256 + g.x] = 2.0f * sig(float(G[g.x * ANE_T + g.y]));
}

// X += block output times gates. grid = (2048, tokens)
kernel void ane_add(device float4* X [[buffer(0)]], device const float4* Br [[buffer(1)]], device const float* Dn [[buffer(2)]],
                    uint2 g [[thread_position_in_grid]]) {
    X[(size_t)g.y * 2048 + g.x] += Br[(size_t)g.y * 512 + g.x % 512] * Dn[g.y * DN + 256 + g.x / 512];
}
