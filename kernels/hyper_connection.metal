// ---------------------------------------------------------------------------
// Hyper-connection: x += branch*gate (pending write), then grouped RMS norm.
// One threadgroup per (token, stream).
// ---------------------------------------------------------------------------
kernel void hc_norm(device float* X [[buffer(0)]], device const float* Br [[buffer(1)]],
                    device const float* Dn [[buffer(2)]], device const float* Sc [[buffer(3)]],
                    device float* N [[buffer(4)]], constant int& write [[buffer(5)]], TG_ARGS) {
    // 256 threads, 8 values each
    const uint t = tgid / 4, s = tgid % 4;
    const uint o = (sgid * 32 + lane) * 2;
    device float4* x = (device float4*)(X + (size_t)tgid * H) + o;
    device float4* n = (device float4*)(N + (size_t)tgid * H) + o;
    device const float4* sc = (device const float4*)(Sc + s * H) + o;
    float4 a = x[0], b = x[1];
    if (write) {
        device const float4* br = (device const float4*)(Br + (size_t)t * H) + o;
        float g = Dn[t * DN + 256 + s];
        a += br[0] * g; b += br[1] * g;
        x[0] = a; x[1] = b;
    }
    threadgroup float red[8];
    float ss = simd_sum(dot(a, a) + dot(b, b));
    if (lane == 0) red[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0;
    UNROLL for (int i = 0; i < 8; ++i) ss += red[i];
    float inv = rsqrt(ss / float(H) + 1e-6f);
    n[0] = a * inv * sc[0];
    n[1] = b * inv * sc[1];
}

// Hyper-connection up projection, sigmoid, and the mean over streams.
// Rows are stored as (j, stream) so one simdgroup reads RJ*4 consecutive rows.
template <int T, int RJ>
kernel void hc_up(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                  device const float* Dn [[buffer(2)]], device const float* N [[buffer(3)]],
                  device float* Y [[buffer(4)]], TG_ARGS) {
    typedef Row<8, 64, 256> Q;
    Q q[T];
    UNROLL for (int t = 0; t < T; ++t) q[t].load(Dn + t * DN, lane);
    const uint j0 = (tgid * nsg + sgid) * RJ, g = Q::group(lane);
    device const uchar* w = W + (size_t)j0 * 1024;
    device const uint* sb = SB + j0 * 16 + g;
    for (int j = 0; j < RJ; ++j) {
        float4 v[T];
        UNROLL for (int s = 0; s < 4; ++s) {
            uint c = sb[(j * 4 + s) * 4];
            UNROLL for (int t = 0; t < T; ++t) v[t][s] = q[t].eval(w + (j * 4 + s) * 256, c, lane);
        }
        UNROLL for (int t = 0; t < T; ++t) {
            float4 m = sig(simd_sum(v[t]));
            if (lane == 0) {
                device const float* n = N + (size_t)t * HC + j0 + j;
                Y[t * H + j0 + j] = dot(m, float4(n[0], n[H], n[2 * H], n[3 * H])) * 0.25f;
            }
        }
    }
}

// hc_up for up to TB*8 tokens. One simdgroup = RB*2 output columns.
template <int RB, int TB>
kernel void hc_up_multi(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                        device const float* Dn [[buffer(2)]], device const float* N [[buffer(3)]],
                        device float* Y [[buffer(4)]], constant int& T [[buffer(5)]], TG_ARGS) {
    constexpr int J = RB * 2;
    constexpr int TT = TB * 8;
    threadgroup float part[8][RB * 8][TT];
    const int j0 = (tgid * nsg + sgid) * J;
    simdgroup_float8x8 a[RB * TB];
    UNROLL for (int j = 0; j < RB * TB; ++j) a[j] = simdgroup_float8x8(0);
    tiles<8, 64, 256, 256, RB, TB>(W + (size_t)j0 * 1024, SB + j0 * 16, 0, Dn, DN, lane, a);
    UNROLL for (int j = 0; j < RB; ++j)
        UNROLL for (int b = 0; b < TB; ++b) simdgroup_store(a[j * TB + b], &part[sgid][j * 8][b * 8], TT);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = lane; i < T * J; i += 32) {
        const int t = i / J, j = i % J;
        threadgroup const float* u = &part[sgid][j * 4][t];
        device const float* n = N + (size_t)t * HC + j0 + j;
        Y[t * H + j0 + j] = dot(sig(float4(u[0], u[TT], u[2 * TT], u[3 * TT])), float4(n[0], n[H], n[2 * H], n[3 * H])) * 0.25f;
    }
}

// ---------------------------------------------------------------------------
// Prefill
// ---------------------------------------------------------------------------

// Hyper-connection down activation, in place over [T][DN].
kernel void pf_hcact(device float* Dn [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    device float& d = Dn[(size_t)gid.y * DN + gid.x];
    d = gid.x < 256 ? silu(d * 0.25f) : 2.0f * sig(d * 0.25f);
}

kernel void pf_hcmix(device const float4* U [[buffer(0)]], device const float* N [[buffer(1)]],
                     device float* Y [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const size_t t = gid.y, j = gid.x;
    device const float* n = N + t * HC + j;
    Y[t * H + j] = dot(sig(U[t * H + j]), float4(n[0], n[H], n[2 * H], n[3 * H])) * 0.25f;
}

INST("hc_up_one", hc_up<1, 4>)
INST("hc_up_multi", hc_up_multi<2, 1>)
INST("hc_up_shared", hc_up_multi<2, 2>)
