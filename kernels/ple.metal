// ---------------------------------------------------------------------------
// PLE: per stream, gate the value row by key.query, normalise it and log the
// result in a position ring; ple_add then runs the dilated conv and adds.
// PP rows: key 8192 | value 2048.
// ---------------------------------------------------------------------------
kernel void ple_gate(device const float* PP [[buffer(0)]], device const float* X [[buffer(1)]],
                     device const float* Nk [[buffer(2)]], device const float* Nq [[buffer(3)]],
                     device const float* Nc [[buffer(4)]], device float* Gv [[buffer(5)]],
                     device float* Ring [[buffer(6)]], constant int& pos [[buffer(7)]],
                     constant int& ring [[buffer(8)]], TG_ARGS) {
    const uint t = tgid / 4, s = tgid % 4, o = (sgid * 32 + lane) * 2;
    device const float4* kp = (device const float4*)(PP + (size_t)t * 10240 + s * H) + o;
    device const float4* vp = (device const float4*)(PP + (size_t)t * 10240 + HC) + o;
    device const float4* xp = (device const float4*)(X + (size_t)tgid * H) + o;
    device const float4* nk = (device const float4*)(Nk + s * H) + o;
    device const float4* nq = (device const float4*)(Nq + s * H) + o;
    device const float4* nc = (device const float4*)(Nc + s * H) + o;
    threadgroup float4 red[8];
    float4 r = 0;
    UNROLL for (int i = 0; i < 2; ++i) {
        r.x += dot(kp[i], kp[i]);
        r.y += dot(xp[i], xp[i]);
        r.z += dot(kp[i] * nk[i], xp[i] * nq[i]);
        r.w += dot(vp[i], vp[i]);
    }
    r = simd_sum(r);
    if (lane == 0) red[sgid] = r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    r = 0;
    UNROLL for (int i = 0; i < 8; ++i) r += red[i];
    float ik = rsqrt(r.x / float(H) + 1e-6f), iq = rsqrt(r.y / float(H) + 1e-6f);
    float g = r.z * ik * iq * rsqrt(float(H));
    g = sig(sign(g) * sqrt(max(abs(g), 1e-6f)));
    float in = rsqrt(r.w * g * g / float(H) + 1e-6f);
    device float4* gv = (device float4*)(Gv + (size_t)tgid * H) + o;
    device float4* rg = (device float4*)(Ring + (size_t)((pos + int(t)) & (ring - 1)) * HC + s * H) + o;
    UNROLL for (int i = 0; i < 2; ++i) {
        float4 v = vp[i] * g;
        gv[i] = v;
        rg[i] = v * in * nc[i];
    }
}

kernel void ple_add(device float* X [[buffer(0)]], device const float* Gv [[buffer(1)]],
                    device const float* Ring [[buffer(2)]], device const float4* Cw [[buffer(3)]],
                    constant int& pos [[buffer(4)]], constant int& ring [[buffer(5)]],
                    uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const int p = pos + int(gid.y);
    float4 w = Cw[c], v;
    UNROLL for (int i = 0; i < 4; ++i) v[i] = Ring[(size_t)((p - 9 + 3 * i) & (ring - 1)) * HC + c];
    size_t o = (size_t)gid.y * HC + c;
    X[o] += Gv[o] + silu(dot(w, v));
}

// ---------------------------------------------------------------------------
// Prefill
// ---------------------------------------------------------------------------

// Expands raw 4-bit n-gram rows: [row][64 bytes | 4 bf16 scales | 4 bf16 biases]
// to 128 floats each. grid = (32, rows)
kernel void pf_rows(device const uchar* R [[buffer(0)]], device float4* E [[buffer(1)]],
                    uint2 gid [[thread_position_in_grid]]) {
    device const uchar* r = R + (size_t)gid.y * 80;
    const uint g = gid.x / 8;
    const uint2 q = uint2(r[gid.x * 2], r[gid.x * 2 + 1]);
    device const bfloat* sb = (device const bfloat*)(r + 64);
    E[(size_t)gid.y * 32 + gid.x] = float4(q.x & 15, q.x >> 4, q.y & 15, q.y >> 4) * float(sb[g]) + float(sb[4 + g]);
}
