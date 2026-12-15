// ---------------------------------------------------------------------------
// MoE
// ---------------------------------------------------------------------------
template <int T, int R>
kernel void router(device const bfloat* W [[buffer(0)]], device const float* X [[buffer(1)]],
                   device float* Y [[buffer(2)]], TG_ARGS) {
    float4 x[T][16];
    UNROLL for (int t = 0; t < T; ++t)
        UNROLL for (int i = 0; i < 16; ++i) x[t][i] = ((device const float4*)(X + t * H))[lane * 16 + i];
    const uint row0 = (tgid * nsg + sgid) * R;
    device const bfloat4* w = (device const bfloat4*)(W + (size_t)row0 * H) + lane * 16;
    for (int r = 0; r < R; ++r) {
        float a[T];
        UNROLL for (int t = 0; t < T; ++t) a[t] = 0;
        UNROLL for (int i = 0; i < 16; ++i) {
            float4 v = float4(w[r * 512 + i]);
            UNROLL for (int t = 0; t < T; ++t) a[t] += dot(v, x[t][i]);
        }
        UNROLL for (int t = 0; t < T; ++t) {
            float v = simd_sum(a[t]);
            if (lane == 0) Y[t * 256 + row0 + r] = v;
        }
    }
}

// Top-8 of 256 logits and the softmax over them. One simdgroup per token.
kernel void topk(device const float* L [[buffer(0)]], device int* Idx [[buffer(1)]],
                 device float* Sc [[buffer(2)]], TG_ARGS) {
    const uint t = tgid * nsg + sgid;
    float v[8];
    UNROLL for (int i = 0; i < 8; ++i) v[i] = L[t * 256 + lane * 8 + i];
    float best[8];
    int idx[8];
    UNROLL for (int k = 0; k < 8; ++k) {
        float lm = v[0];
        int li = 0;
        UNROLL for (int i = 1; i < 8; ++i) if (v[i] > lm) { lm = v[i]; li = i; }
        float mx = simd_max(lm);
        int win = simd_min(lm == mx ? int(lane) * 8 + li : 4096);
        UNROLL for (int i = 0; i < 8; ++i) if (int(lane) * 8 + i == win) v[i] = -INFINITY;
        best[k] = mx;
        idx[k] = win;
    }
    if (lane == 0) {
        float sum = 0, p[8];
        UNROLL for (int k = 0; k < 8; ++k) { p[k] = exp(best[k] - best[0]); sum += p[k]; }
        UNROLL for (int k = 0; k < 8; ++k) { Idx[t * 8 + k] = idx[k]; Sc[t * 8 + k] = p[k] / sum; }
    }
}

// silu(gate)*up with gate/up rows interleaved: [matrix][row][gate|up].
// NE matrices per token (8 routed experts, or 1 shared one with NE = 1).
template <int BITS, int G, int R, int NE>
kernel void glu(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                device const int* Idx [[buffer(4)]], TG_ARGS) {
    typedef Row<BITS, G, 2048> Q;
    const uint i = tgid * nsg + sgid;
    const uint pair = i / (512 / R), row0 = (i % (512 / R)) * R;
    const uint e = NE == 1 ? 0 : uint(Idx[pair]);
    Q q;
    q.load(X + (pair / NE) * H, lane);
    const size_t first = ((size_t)e * 512 + row0) * 2;
    device const uchar* w = W + first * Q::RB;
    device const uint* sb = SB + first * Q::NG + Q::group(lane);
    for (int r = 0; r < R; ++r) {
        float2 v;
        v.x = q.eval(w + r * 2 * Q::RB, sb[r * 2 * Q::NG], lane);
        v.y = q.eval(w + (r * 2 + 1) * Q::RB, sb[(r * 2 + 1) * Q::NG], lane);
        v = simd_sum(v);
        if (lane == 0) Y[pair * 512 + row0 + r] = silu(v.x) * v.y;
    }
}

// Weighted sum of the 8 routed experts' down projections plus the gated
// shared expert. Writes the MLP branch.
template <int R>
kernel void moe_down(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                     device const uchar* Ws [[buffer(2)]], device const uint* SBs [[buffer(3)]],
                     device const float* Act [[buffer(4)]], device const float* ActS [[buffer(5)]],
                     device const int* Idx [[buffer(6)]], device const float* Sc [[buffer(7)]],
                     device const float* Sg [[buffer(8)]], device float* Y [[buffer(9)]], TG_ARGS) {
    typedef Row<4, 64, 512> Q;
    typedef Row<8, 128, 512> S;
    const uint i = tgid * nsg + sgid;
    const uint t = i / (H / R), row0 = (i % (H / R)) * R;
    float out[R];
    UNROLL for (int r = 0; r < R; ++r) out[r] = 0;
    for (int k = 0; k < 8; ++k) {
        const uint pair = t * 8 + k;
        const size_t first = (size_t)Idx[pair] * H + row0;
        const float sc = Sc[pair];
        Q q;
        q.load(Act + pair * 512, lane);
        device const uchar* w = W + first * Q::RB;
        device const uint* sb = SB + first * Q::NG + Q::group(lane);
        UNROLL for (int r = 0; r < R; ++r) out[r] += sc * q.eval(w + r * Q::RB, sb[r * Q::NG], lane);
    }
    {
        const float sc = sig(Sg[t]);
        S q;
        q.load(ActS + t * 512, lane);
        device const uchar* w = Ws + (size_t)row0 * S::RB;
        device const uint* sb = SBs + row0 * S::NG + S::group(lane);
        UNROLL for (int r = 0; r < R; ++r) out[r] += sc * q.eval(w + r * S::RB, sb[r * S::NG], lane);
    }
    UNROLL for (int r = 0; r < R; ++r) {
        float v = simd_sum(out[r]);
        if (lane == 0) Y[t * H + row0 + r] = v;
    }
}

// ---------------------------------------------------------------------------
// Prefill
// ---------------------------------------------------------------------------

// One 2048-column row per token (shared expert gate).
kernel void pf_dot(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                   device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], TG_ARGS) {
    const uint t = tgid * nsg + sgid;
    Row<8, 64, 2048> q;
    q.load(X + (size_t)t * H, lane);
    float v = simd_sum(q.eval(W, SB[lane], lane));
    if (lane == 0) Y[t] = v;
}

// Shared expert activation: G holds interleaved gate/up pairs.
kernel void pf_glu(device const float2* G [[buffer(0)]], device float* Y [[buffer(1)]],
                   uint gid [[thread_position_in_grid]]) {
    float2 v = G[gid];
    Y[gid] = silu(v.x) * v.y;
}

// Counting sort of the T*8 (token, expert) pairs by expert, cut into tasks of
// at most 64 pairs: Task = (expert, first sorted slot, count).
// Ord: sorted slot -> token. Inv: pair -> sorted slot.
// Args: indirect threadgroup counts for pf_xglu (32 per task) and pf_xdown (64).
kernel void pf_sort(device const int* Idx [[buffer(0)]], device int* Ord [[buffer(1)]],
                    device int* Inv [[buffer(2)]], device packed_int3* Task [[buffer(3)]],
                    device uint* Args [[buffer(4)]], constant int& T [[buffer(5)]],
                    threadgroup atomic_int* at [[threadgroup(0)]],
                    uint tid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    if (tid < 256) atomic_store_explicit(&at[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < T * 8; i += nt) atomic_fetch_add_explicit(&at[Idx[i]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int n = 0, o = 0;
        for (int e = 0; e < 256; ++e) {
            int c = atomic_load_explicit(&at[e], memory_order_relaxed);
            atomic_store_explicit(&at[e], o, memory_order_relaxed);
            for (int k = 0; k < c; k += 64) Task[n++] = packed_int3(e, o + k, min(64, c - k));
            o += c;
        }
        Args[0] = n * 32; Args[1] = 1; Args[2] = 1;
        Args[3] = n * 64; Args[4] = 1; Args[5] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < T * 8; i += nt) {
        int o = atomic_fetch_add_explicit(&at[Idx[i]], 1, memory_order_relaxed);
        Ord[o] = i / 8;
        Inv[i] = o;
    }
}

// Expert matmul for one task: up to 64 tokens x 32 rows per threadgroup, 4
// simdgroups with 16 tokens each. GLU: inputs are gathered from X by token,
// rows are gate/up pairs and the activated product is written. Otherwise inputs
// are the sorted activations and the plain product is written.
template <int K, bool GLU>
kernel void pf_expert(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                      device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                      device const int* Ord [[buffer(4)]], device const packed_int3* Task [[buffer(5)]], TG_ARGS) {
    constexpr int ROWS = GLU ? 1024 : 2048, TILES = ROWS / 32, RB = K / 2, NG = K / 64;
    const int3 task = int3(Task[tgid / TILES]);
    const int row0 = (tgid % TILES) * 32;
    const int tid = sgid * 32 + lane;
    const int first = task.y + sgid * 16, n = task.z - int(sgid) * 16;
    threadgroup float Wt[64 * 32];
    simdgroup_float8x8 a[2][4];
    UNROLL for (int i = 0; i < 2; ++i) UNROLL for (int j = 0; j < 4; ++j) a[i][j] = simdgroup_float8x8(0);
    const int2 f = frag(lane);
    size_t xo[2];   // this lane's input elements; unused rows repeat the first token
    UNROLL for (int i = 0; i < 2; ++i) {
        const int o = i * 8 + f.x < n ? first + i * 8 + f.x : task.y;
        xo[i] = (size_t)(GLU ? Ord[o] : o) * K + f.y;
    }
    for (int c = 0; c < K; c += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (int p = 0; p < 2; ++p) {
            const int it = tid * 2 + p, r = it / 8, cc = (it % 8) * 8;
            const size_t row = (size_t)task.x * ROWS + row0 + r;
            const uint sb = SB[row * NG + c / 64], q = *(device const uint*)(W + row * RB + (c + cc) / 2);
            const float4 lo = float4(as_type<uchar4>(q & 0x0f0f0f0fu)) * sb_s(sb) + sb_b(sb);
            const float4 hi = float4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu)) * sb_s(sb) + sb_b(sb);
            UNROLL for (int i = 0; i < 4; ++i) {
                Wt[(cc + i * 2) * 32 + r] = lo[i];
                Wt[(cc + i * 2 + 1) * 32 + r] = hi[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (n <= 0) continue;
        for (int k = 0; k < 64; k += 8) {
            simdgroup_float8x8 w[4];
            UNROLL for (int j = 0; j < 4; ++j) simdgroup_load(w[j], Wt + k * 32 + j * 8, 32);
            UNROLL for (int i = 0; i < 2; ++i) {
                if (n <= i * 8) break;
                float2 v = *(device const float2*)(X + xo[i] + c + k);
                thread simdgroup_float8x8& x = reinterpret_cast<thread simdgroup_float8x8&>(v);
                UNROLL for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(a[i][j], x, w[j], a[i][j]);
            }
        }
    }
    UNROLL for (int i = 0; i < 2; ++i) {
        if (i * 8 + f.x >= n) break;
        const size_t o = first + i * 8 + f.x;
        UNROLL for (int j = 0; j < 4; ++j) {
            const float2 v = reinterpret_cast<thread float2&>(a[i][j]);
            if (GLU) Y[o * 512 + (row0 + j * 8 + f.y) / 2] = silu(v.x) * v.y;
            else *(device float2*)(Y + o * H + row0 + j * 8 + f.y) = v;
        }
    }
}

// MLP branch: score-weighted expert outputs plus the gated shared expert.
// grid = (512, T)
kernel void pf_moesum(device const float4* D [[buffer(0)]], device const int* Inv [[buffer(1)]],
                      device const float* Sc [[buffer(2)]], device const float4* Sh [[buffer(3)]],
                      device const float* Sg [[buffer(4)]], device float4* Y [[buffer(5)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const size_t t = gid.y, j = gid.x;
    float4 v = Sh[t * 512 + j] * sig(Sg[t]);
    UNROLL for (int k = 0; k < 8; ++k) v += Sc[t * 8 + k] * D[(size_t)Inv[t * 8 + k] * 512 + j];
    Y[t * 512 + j] = v;
}

INST("glu_expert", glu<4, 64, 8, 8>)
INST("glu_shared", glu<8, 128, 2, 1>)
INST("moe_down", moe_down<4>)
INST("pf_xglu", pf_expert<2048, true>)
INST("pf_xdown", pf_expert<512, false>)

#define INST_STEP(T) \
    INST("router_t" #T, router<T, 2>)
INST_STEP(1)
INST_STEP(2)
INST_STEP(3)
INST_STEP(4)
#undef INST_STEP
