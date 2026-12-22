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

// The 8 largest of 256 values, best first. Runs on one simdgroup.
inline void top8(device const float* L, uint lane, thread float* best, thread int* idx) {
    float v[8];
    UNROLL for (int i = 0; i < 8; ++i) v[i] = L[lane * 8 + i];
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
}

inline void softmax8(thread const float* best, thread float* p) {
    float sum = 0;
    UNROLL for (int k = 0; k < 8; ++k) { p[k] = exp(best[k] - best[0]); sum += p[k]; }
    UNROLL for (int k = 0; k < 8; ++k) p[k] /= sum;
}

// Top-8 of 256 logits and the softmax over them. One simdgroup per token.
kernel void topk_one(device const float* L [[buffer(0)]], device int* Idx [[buffer(1)]],
                 device float* Sc [[buffer(2)]], TG_ARGS) {
    const uint t = tgid * nsg + sgid;
    float best[8], p[8];
    int idx[8];
    top8(L + t * 256, lane, best, idx);
    if (lane != 0) return;
    softmax8(best, p);
    UNROLL for (int k = 0; k < 8; ++k) { Idx[t * 8 + k] = idx[k]; Sc[t * 8 + k] = p[k]; }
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
// Several tokens per pass, T <= USERS. Neighbouring tokens share many of their
// experts, so each distinct expert gets a slot and its weights are read once for
// all of its tokens.
// Slot: [0] number of slots, then SLOT ints each: expert, its number of users,
// and the users (tokens). The pair of slot s and its j-th user is number s*USERS + j.
// Inv: the pair of (token, rank).
// ---------------------------------------------------------------------------
constant int USERS = 24, SLOT = USERS + 2;   // Qwen4::kShared

// topk() for T tokens, one simdgroup each in one threadgroup, plus the slots.
kernel void topk_multi(device const float* L [[buffer(0)]], device int* Slot [[buffer(1)]],
                       device int* Inv [[buffer(2)]], device float* Sc [[buffer(3)]], constant int& T [[buffer(4)]],
                       uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int id[USERS * 8], firstOf[USERS * 8], users[USERS * 8], slotOf[USERS * 8];
    float best[8], p[8];
    int idx[8];
    top8(L + sgid * 256, lane, best, idx);
    if (lane == 0) {
        softmax8(best, p);
        UNROLL for (int k = 0; k < 8; ++k) { id[sgid * 8 + k] = idx[k]; Sc[sgid * 8 + k] = p[k]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Lanes k, k+8, k+16, k+24 look for the expert of this token's pair k.
    const int i = sgid * 8 + (lane & 7), e = id[i];
    int first = USERS * 8;
    int2 n = 0;   // pairs with this expert: all, before this one
    for (int j = lane >> 3; j < T * 8; j += 4)
        if (id[j] == e) { first = min(first, j); n += int2(1, j < i); }
    first = min(first, simd_shuffle_xor(first, 8));
    first = min(first, simd_shuffle_xor(first, 16));
    n += simd_shuffle_xor(n, 8);
    n += simd_shuffle_xor(n, 16);
    if (lane < 8) { firstOf[i] = first; users[i] = n.x; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        int slots = 0;
        for (int base = 0; base < T * 8; base += 32) {
            const int j = base + int(lane);
            const bool lead = j < T * 8 && firstOf[j] == j;
            const int s = slots + simd_prefix_exclusive_sum(int(lead));
            slots += simd_sum(int(lead));
            if (!lead) continue;
            slotOf[j] = s;
            Slot[1 + s * SLOT] = id[j];
            Slot[2 + s * SLOT] = users[j];
        }
        if (lane == 0) Slot[0] = slots;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= 8) return;
    const int s = slotOf[first];
    Slot[3 + s * SLOT + n.y] = sgid;
    Inv[i] = s * USERS + n.y;
}

// Matrix of one expert times the inputs of its users, two at a time. A block is
// R rows, whose K columns are shared by SP simdgroups. GLU: inputs are the
// tokens' in X, rows are gate/up pairs, Y[pair][512] gets the activated product.
// Otherwise inputs are X[pair][512] and Y[pair][2048] the plain product.
template <int K, int R, int SP, bool GLU>
kernel void expert_multi(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                         device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                         device const int* Slot [[buffer(4)]], TG_ARGS) {
    typedef Row<4, 64, K / SP> Q;
    constexpr int ROWS = GLU ? 1024 : 2048, RB = K / 2, NG = K / 64;
    threadgroup float2 part[SP > 1 ? SP : 4][R];   // without sharing, one per simdgroup
    const int block = SP > 1 ? tgid : tgid * nsg + sgid, col = SP > 1 ? sgid * (K / SP) : 0;
    const int s = block / (ROWS / R), row0 = (block % (ROWS / R)) * R;
    if (s >= Slot[0]) return;
    device const int* slot = Slot + 1 + s * SLOT;
    const size_t first = (size_t)slot[0] * ROWS + row0;
    device const uchar* w = W + first * RB + col / 2;
    device const uint* sb = SB + first * NG + (col + lane * Q::E) / 64;
    const int n = slot[1];
    for (int u = 0; u < n; u += 2) {
        const bool two = u + 1 < n;
        Q a, b;
        a.load(X + (GLU ? slot[2 + u] * H : (s * USERS + u) * 512) + col, lane);
        if (two) {
            b.load(X + (GLU ? slot[3 + u] * H : (s * USERS + u + 1) * 512) + col, lane);
            for (int r = 0; r < R; ++r) {
                const float2 v = simd_sum(Q::eval2(a, b, w + r * RB, sb[r * NG], lane));
                if (lane == 0) part[sgid][r] = v;
            }
        } else {
            for (int r = 0; r < R; ++r) {
                const float v = simd_sum(a.eval(w + r * RB, sb[r * NG], lane));
                if (lane == 0) part[sgid][r].x = v;
            }
        }
        if (SP > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
        const int outs = GLU ? R / 2 : R;
        if (sgid % SP == 0 && int(lane) < outs) {
            float2 v = 0, g = 0;
            UNROLL for (int i = 0; i < SP; ++i) {
                threadgroup const float2* p = part[SP > 1 ? i : sgid];
                if (GLU) { g += p[lane * 2]; v += p[lane * 2 + 1]; }
                else v += p[lane];
            }
            if (GLU) v *= g / (1.0f + exp(-g));
            device float* y = Y + (size_t)(s * USERS + u) * (GLU ? 512 : H) + (GLU ? row0 / 2 : row0) + lane;
            y[0] = v.x;
            if (two) y[GLU ? 512 : H] = v.y;
        }
        if (SP > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The shared expert's glu() for T tokens: Y[t][512].
template <int RB, int SP>
kernel void glu_shared_multi(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                             device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                             constant int& T [[buffer(4)]], TG_ARGS) {
    constexpr int R = RB * 8, KS = 2048 / SP;
    threadgroup float part[SP][R][8];
    const int row0 = tgid * R;
    simdgroup_float8x8 a[RB];
    UNROLL for (int j = 0; j < RB; ++j) a[j] = simdgroup_float8x8(0);
    tiles<8, 128, 2048, KS, RB>(W + (size_t)row0 * 2048, SB + row0 * 16, sgid * KS, X, H, lane, a);
    UNROLL for (int j = 0; j < RB; ++j) simdgroup_store(a[j], &part[sgid][j * 8][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = sgid * 32 + lane; i < R / 2 * 8; i += nsg * 32) {
        const int t = i % 8, r = i / 8;
        if (t >= T) continue;
        float2 v = 0;
        UNROLL for (int s = 0; s < SP; ++s) v += float2(part[s][r * 2][t], part[s][r * 2 + 1][t]);
        Y[t * 512 + row0 / 2 + r] = silu(v.x) * v.y;
    }
}

// The shared expert's down projection for T tokens, RB*8 rows per simdgroup.
template <int RB>
kernel void shared_down_multi(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                              device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                              constant int& T [[buffer(4)]], TG_ARGS) {
    const int row0 = (tgid * nsg + sgid) * RB * 8;
    simdgroup_float8x8 a[RB];
    UNROLL for (int j = 0; j < RB; ++j) a[j] = simdgroup_float8x8(0);
    tiles<8, 128, 512, 512, RB>(W + (size_t)row0 * 512, SB + row0 * 4, 0, X, 512, lane, a);
    const int2 f = frag(lane);
    UNROLL for (int j = 0; j < RB; ++j) {
        const float2 v = reinterpret_cast<thread float2&>(a[j]);
        UNROLL for (int i = 0; i < 2; ++i)
            if (f.y + i < T) Y[(f.y + i) * H + row0 + j * 8 + f.x] = v[i];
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
            for (int k = 0; k < c; k += 16) Task[n++] = packed_int3(e, o + k, min(16, c - k));
            o += c;
        }
        Args[0] = n * 8; Args[1] = 1; Args[2] = 1;
        Args[3] = n * 16; Args[4] = 1; Args[5] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < T * 8; i += nt) {
        int o = atomic_fetch_add_explicit(&at[Idx[i]], 1, memory_order_relaxed);
        Ord[o] = i / 8;
        Inv[i] = o;
    }
}

// Expert matmul for one task of up to 16 tokens. Every simdgroup works on its
// own 32 rows and unpacks them itself: 8x8 tiles, 2 of tokens by 4 of rows (one
// more of either runs out of registers). GLU: inputs are gathered from X by
// token, rows are gate/up pairs and the activated product is written. Otherwise
// inputs are the sorted activations and the plain product is written.
template <int K, bool GLU>
kernel void pf_expert(device const uchar* W [[buffer(0)]], device const uint* SB [[buffer(1)]],
                      device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                      device const int* Ord [[buffer(4)]], device const packed_int3* Task [[buffer(5)]], TG_ARGS) {
    constexpr int ROWS = GLU ? 1024 : 2048, BLOCKS = ROWS / 32, RB = K / 2, NG = K / 64;
    const int block = tgid * nsg + sgid;
    const int3 task = int3(Task[block / BLOCKS]);
    const int row0 = block % BLOCKS * 32, n = task.z;
    const int2 f = frag(lane);
    const size_t row = (size_t)task.x * ROWS + row0 + f.x;
    device const uchar* w = W + row * RB + f.y / 2;
    device const uint* sb = SB + row * NG;
    device const float* x[2][2];   // [tile][token]; missing tokens repeat the last
    UNROLL for (int t = 0; t < 2; ++t) UNROLL for (int e = 0; e < 2; ++e) {
        const int o = task.y + min(t * 8 + f.y + e, n - 1);
        x[t][e] = X + (size_t)(GLU ? Ord[o] : o) * K + f.x;
    }
    simdgroup_float8x8 a[2][4];    // [row][token]
    UNROLL for (int t = 0; t < 2; ++t) UNROLL for (int j = 0; j < 4; ++j) a[t][j] = simdgroup_float8x8(0);
    for (int g = 0; g < K; g += 64) {
        float2 c[4];
        UNROLL for (int j = 0; j < 4; ++j) { const uint v = sb[j * 8 * NG + g / 64]; c[j] = float2(sb_s(v), sb_b(v)); }
        UNROLL for (int k = g; k < g + 64; k += 8) {
            simdgroup_float8x8 wt[4];
            UNROLL for (int j = 0; j < 4; ++j) {
                const uint q = w[j * 8 * RB + k / 2];
                reinterpret_cast<thread float2&>(wt[j]) = float2(q & 15, q >> 4) * c[j].x + c[j].y;
            }
            UNROLL for (int t = 0; t < 2; ++t) {
                if (t * 8 >= n) break;
                simdgroup_float8x8 xt;
                reinterpret_cast<thread float2&>(xt) = float2(x[t][0][k], x[t][1][k]);
                UNROLL for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(a[t][j], wt[j], xt, a[t][j]);
            }
        }
    }
    UNROLL for (int t = 0; t < 2; ++t) UNROLL for (int j = 0; j < 4; ++j) {
        const float2 v = reinterpret_cast<thread float2&>(a[t][j]), up = simd_shuffle_xor(v, 2);   // up: the next row
        const int r = row0 + j * 8 + f.x;
        UNROLL for (int e = 0; e < 2; ++e) {
            const int o = t * 8 + f.y + e;
            if (o >= n) break;
            if (!GLU) Y[(size_t)(task.y + o) * H + r] = v[e];
            else if (!(r & 1)) Y[(size_t)(task.y + o) * 512 + r / 2] = silu(v[e]) * up[e];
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

INST("router_one", router<1, 2>)
INST("glu_expert_one", glu<4, 64, 8, 8>)
INST("glu_shared_one", glu<8, 128, 2, 1>)
INST("moe_down_one", moe_down<4>)
INST("glu_expert_multi", expert_multi<2048, 16, 4, true>)
INST("glu_shared_multi", glu_shared_multi<1, 4>)
INST("moe_down_multi", expert_multi<512, 16, 1, false>)
INST("shared_down_multi", shared_down_multi<2>)
INST("pf_xglu", pf_expert<2048, true>)
INST("pf_xdown", pf_expert<512, false>)
