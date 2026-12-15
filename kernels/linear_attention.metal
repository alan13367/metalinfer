// ---------------------------------------------------------------------------
// GDN
// ---------------------------------------------------------------------------
// Fused qkv|z|a|b projection; the first 8192 rows also run the causal
// depthwise conv + silu against a ring of raw projections keyed by position.
template <int T, int R>
kernel void gdn_proj(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                     device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                     device float* Ring [[buffer(4)]], device const float4* Cw [[buffer(5)]],
                     constant int& pos [[buffer(6)]], TG_ARGS) {
    typedef Row<8, 64, 2048> Q;
    Q q[T];
    UNROLL for (int t = 0; t < T; ++t) q[t].load(X + t * H, lane);
    const uint row0 = (tgid * nsg + sgid) * R;
    device const uchar* w = W + (size_t)row0 * 2048;
    device const uint* sb = SB + row0 * 32 + lane;
    for (int r = 0; r < R; ++r) {
        uint s = sb[r * 32];
        float v[T + 3];
        UNROLL for (int t = 0; t < T; ++t) v[t + 3] = simd_sum(q[t].eval(w + r * 2048, s, lane));
        if (lane == 0) {
            uint row = row0 + r;
            if (row < uint(HC)) {
                UNROLL for (int i = 0; i < 3; ++i) v[i] = Ring[((pos - 3 + i) & (RING - 1)) * HC + row];
                float4 c = Cw[row];
                UNROLL for (int t = 0; t < T; ++t) {
                    Ring[((pos + t) & (RING - 1)) * HC + row] = v[t + 3];
                    Y[t * PG + row] = silu(c.x * v[t] + c.y * v[t + 1] + c.z * v[t + 2] + c.w * v[t + 3]);
                }
            } else {
                UNROLL for (int t = 0; t < T; ++t) Y[t * PG + row] = v[t + 3];
            }
        }
    }
}

// Gates, q/k normalisation, recurrence and gated output norm for one value
// head per threadgroup (512 threads, 8 value rows per simdgroup).
// St holds several state slots of 32*128*128 floats; slot[0] is read, the
// state after token t goes to slot[1+t].
template <int T>
kernel void gdn_step(device const float* P [[buffer(0)]], device float4* St [[buffer(1)]],
                     device const float* Aexp [[buffer(2)]], device const float* Dt [[buffer(3)]],
                     device const float4* Nw [[buffer(4)]], device float* Y [[buffer(5)]],
                     constant int* slot [[buffer(6)]], TG_ARGS) {
    const uint hv = tgid, hk = hv / 2;
    threadgroup float ty[T][128];
    float4 q[T], k[T];
    float gt[T], be[T];
    UNROLL for (int t = 0; t < T; ++t) {
        device const float* p = P + t * PG;
        q[t] = ((device const float4*)(p + hk * 128))[lane];
        k[t] = ((device const float4*)(p + 2048 + hk * 128))[lane];
        float2 n = rsqrt(simd_sum(float2(dot(q[t], q[t]), dot(k[t], k[t]))) + 1e-6f);
        q[t] *= n.x * 0.08838834764831845f;   // 1/sqrt(128)
        k[t] *= n.y;
        float x = p[12288 + hv] + Dt[hv];
        float sp = x > 20.0f ? x : log(1.0f + exp(x));
        gt[t] = exp(-Aexp[hv] * sp);
        be[t] = sig(p[12320 + hv]);
    }
    const size_t SS = 32 * 128 * 32;
    for (int b = 0; b < 2; ++b) {
        const uint dv0 = sgid * 8 + b * 4;
        const uint o = (hv * 128 + dv0) * 32 + lane;
        device const float4* si = St + slot[0] * SS + o;
        float4 s[4];
        UNROLL for (int r = 0; r < 4; ++r) s[r] = si[r * 32];
        UNROLL for (int t = 0; t < T; ++t) {
            float4 kv;
            UNROLL for (int r = 0; r < 4; ++r) { s[r] *= gt[t]; kv[r] = dot(s[r], k[t]); }
            kv = simd_sum(kv);
            float4 d = (*(device const float4*)(P + t * PG + 4096 + hv * 128 + dv0) - kv) * be[t];
            float4 out;
            UNROLL for (int r = 0; r < 4; ++r) { s[r] += k[t] * d[r]; out[r] = dot(s[r], q[t]); }
            out = simd_sum(out);
            if (lane == 0) { UNROLL for (int r = 0; r < 4; ++r) ty[t][dv0 + r] = out[r]; }
            device float4* so = St + slot[1 + t] * SS + o;
            UNROLL for (int r = 0; r < 4; ++r) so[r * 32] = s[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid < uint(T)) {
        const uint t = sgid;
        threadgroup const float* y = ty[t] + lane * 4;
        float4 v(y[0], y[1], y[2], y[3]);
        float inv = rsqrt(simd_sum(dot(v, v)) / 128.0f + 1e-6f);
        float4 z = ((device const float4*)(P + t * PG + 8192 + hv * 128))[lane];
        ((device float4*)(Y + t * 4096 + hv * 128))[lane] = v * inv * Nw[lane] * sig(z);
    }
}

// ---------------------------------------------------------------------------
// Prefill
// ---------------------------------------------------------------------------

kernel void pf_conv(device const float* P [[buffer(0)]], device const float* Ring [[buffer(1)]],
                    device const float4* Cw [[buffer(2)]], device float* Q [[buffer(3)]],
                    constant int& pos [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const int c = gid.x, t = gid.y;
    float4 v;
    UNROLL for (int i = 0; i < 4; ++i) {
        int u = t - 3 + i;
        v[i] = u < 0 ? Ring[((pos + u) & (RING - 1)) * HC + c] : P[(size_t)u * PG + c];
    }
    Q[(size_t)t * HC + c] = silu(dot(v, Cw[c]));
}

// Keeps the last 3 raw projections. grid = (8192, 3)
kernel void pf_ring(device const float* P [[buffer(0)]], device float* Ring [[buffer(1)]],
                    constant int& pos [[buffer(2)]], constant int& T [[buffer(3)]],
                    uint2 gid [[thread_position_in_grid]]) {
    const int t = T - 1 - int(gid.y);
    if (t >= 0) Ring[((pos + t) & (RING - 1)) * HC + gid.x] = P[(size_t)t * PG + gid.x];
}

// GDN recurrence over T tokens; same work split as gdn_step.
kernel void pf_gdn(device const float* Q [[buffer(0)]], device const float* P [[buffer(1)]],
                   device float4* St [[buffer(2)]], device const float* Aexp [[buffer(3)]],
                   device const float* Dt [[buffer(4)]], device float* Y [[buffer(5)]],
                   constant int& T [[buffer(6)]], TG_ARGS) {
    const uint hv = tgid, hk = hv / 2, dv0 = sgid * 8;
    const float ae = Aexp[hv], dt = Dt[hv];
    device float4* sp = St + (hv * 128 + dv0) * 32 + lane;
    float4 s[8];
    UNROLL for (int r = 0; r < 8; ++r) s[r] = sp[r * 32];
    for (int t = 0; t < T; ++t) {
        device const float* qp = Q + (size_t)t * HC;
        device const float* p = P + (size_t)t * PG;
        float4 q = ((device const float4*)(qp + hk * 128))[lane];
        float4 k = ((device const float4*)(qp + 2048 + hk * 128))[lane];
        float2 n = rsqrt(simd_sum(float2(dot(q, q), dot(k, k))) + 1e-6f);
        q *= n.x * 0.08838834764831845f;
        k *= n.y;
        float x = p[12288 + hv] + dt;
        float g = exp(-ae * (x > 20.0f ? x : log(1.0f + exp(x))));
        float b = sig(p[12320 + hv]);
        device const float4* v = (device const float4*)(qp + 4096 + hv * 128 + dv0);
        float4 kv0, kv1;
        UNROLL for (int r = 0; r < 8; ++r) s[r] *= g;
        UNROLL for (int r = 0; r < 4; ++r) { kv0[r] = dot(s[r], k); kv1[r] = dot(s[r + 4], k); }
        float4 d0 = (v[0] - simd_sum(kv0)) * b, d1 = (v[1] - simd_sum(kv1)) * b;
        UNROLL for (int r = 0; r < 4; ++r) {
            s[r] += k * d0[r];
            s[r + 4] += k * d1[r];
            kv0[r] = dot(s[r], q);
            kv1[r] = dot(s[r + 4], q);
        }
        kv0 = simd_sum(kv0);
        kv1 = simd_sum(kv1);
        if (lane == 0) {
            device float4* y = (device float4*)(Y + (size_t)t * 4096 + hv * 128 + dv0);
            y[0] = kv0;
            y[1] = kv1;
        }
    }
    UNROLL for (int r = 0; r < 8; ++r) sp[r * 32] = s[r];
}

// Gated output norm, one simdgroup per (token, value head), in place.
kernel void pf_gnorm(device float* Y [[buffer(0)]], device const float* P [[buffer(1)]],
                     device const float4* Nw [[buffer(2)]], TG_ARGS) {
    const uint i = tgid * nsg + sgid, t = i / 32, hv = i % 32;
    device float4* y = (device float4*)(Y + (size_t)t * 4096 + hv * 128) + lane;
    float4 v = *y;
    float inv = rsqrt(simd_sum(dot(v, v)) / 128.0f + 1e-6f);
    float4 z = ((device const float4*)(P + (size_t)t * PG + 8192 + hv * 128))[lane];
    *y = v * inv * Nw[lane] * sig(z);
}

INST("gdn_proj_t1", gdn_proj<1, 4>)

#define INST_STEP(T) \
    INST("gdn_step_t" #T, gdn_step<T>)
INST_STEP(1)
INST_STEP(2)
INST_STEP(3)
INST_STEP(4)
#undef INST_STEP
