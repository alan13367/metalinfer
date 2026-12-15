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

kernel void copy4(device const float4* A [[buffer(0)]], device float4* B [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) { B[i] = A[i]; }

// X[t][s][j] = Hp[t][s][j] + Ep[t][j]; grid = (8192, T)
kernel void mtp_sum(device const float* Hp [[buffer(0)]], device const float* Ep [[buffer(1)]],
                    device float* X [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const size_t o = (size_t)gid.y * HC + gid.x;
    X[o] = Hp[o] + Ep[(size_t)gid.y * H + gid.x % H];
}
