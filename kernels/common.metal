#include <metal_stdlib>
using namespace metal;

// ============================================================================
// What the kernels share, and the layout of the matrices of Qwen4-35B-A3B. Those
// of Muse Glimmer are in dense.metal.
//
// Layout rules (the loader re-tiles the checkpoint to match, see src/model/weights.mm):
//  * A simdgroup always walks its weights as one contiguous byte range, row by
//    row. On M4 Max that streams ~385 GB/s; the usual "all rows per column
//    chunk" order tops out near 218 GB/s.
//  * Matrices wider than 2048 columns are cut into 2048-column segments stored
//    one after the other, so a lane never holds more than 64 inputs.
//  * scale and bias of a quantisation group are packed in one uint (bf16 pair).
// ============================================================================

#define UNROLL _Pragma("clang loop unroll(full)")
#define TG_ARGS uint tgid [[threadgroup_position_in_grid]], \
                uint sgid [[simdgroup_index_in_threadgroup]], \
                uint nsg [[simdgroups_per_threadgroup]], \
                uint lane [[thread_index_in_simdgroup]]

constant int H = 2048;      // hidden size
constant int HC = 8192;     // 4 residual streams
constant int DN = 288;      // hyper-connection down rows: 256 mix | 4 inject | padding
constant int PG = 12352;    // GDN projection rows: qkv 8192 | z 4096 | a 32 | b 32
constant int PA = 9856;     // attention projection rows: q+gate 8192 | k 512 | v 512 | indexer 640
constant int RING = 16;     // GDN conv history slots

inline float sig(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float4 sig(float4 x) { return 1.0f / (1.0f + exp(-x)); }
inline float silu(float x) { return x / (1.0f + exp(-x)); }
inline float sb_s(uint v) { return as_type<float>(v << 16); }
inline float sb_b(uint v) { return as_type<float>(v & 0xffff0000u); }

// ---- packed weights --------------------------------------------------------
// NV float4 = 4*NV values per lane and row. prep() orders the inputs the way
// dot() unpacks the weights.
template <int BITS, int NV> struct Pk {};

template <int NV> struct Pk<8, NV> {
    static void prep(device const float* x, thread float4* v) {
        UNROLL for (int i = 0; i < NV; ++i) v[i] = ((device const float4*)x)[i];
    }
    static float dotp(device const uchar* w, thread const float4* v) {
        float a = 0;
        if (NV >= 4) {
            UNROLL for (int i = 0; i < NV / 4; ++i) {
                uint4 q = ((device const uint4*)w)[i];
                a += dot(float4(as_type<uchar4>(q.x)), v[i * 4]);
                a += dot(float4(as_type<uchar4>(q.y)), v[i * 4 + 1]);
                a += dot(float4(as_type<uchar4>(q.z)), v[i * 4 + 2]);
                a += dot(float4(as_type<uchar4>(q.w)), v[i * 4 + 3]);
            }
        } else {
            UNROLL for (int i = 0; i < NV; ++i)
                a += dot(float4(as_type<uchar4>(((device const uint*)w)[i])), v[i]);
        }
        return a;
    }
};

template <int NV> struct Pk<4, NV> {
    static_assert(NV == 2 || NV % 4 == 0, "a lane needs 8 or a multiple of 16 values");
    static void prep(device const float* x, thread float4* v) {
        UNROLL for (int i = 0; i < NV / 2; ++i) {
            float4 a = ((device const float4*)x)[i * 2], b = ((device const float4*)x)[i * 2 + 1];
            v[i * 2] = float4(a.x, a.z, b.x, b.z);
            v[i * 2 + 1] = float4(a.y, a.w, b.y, b.w);
        }
    }
    static float dotp(device const uchar* w, thread const float4* v) {
        float a = 0;
        if (NV == 2) {
            const uint q = *(device const uint*)w;
            return dot(float4(as_type<uchar4>(q & 0x0f0f0f0fu)), v[0]) + dot(float4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu)), v[1]);
        }
        UNROLL for (int i = 0; i < NV / 4; ++i) {
            uint2 q = ((device const uint2*)w)[i];
            a += dot(float4(as_type<uchar4>(q.x & 0x0f0f0f0fu)), v[i * 4]);
            a += dot(float4(as_type<uchar4>((q.x >> 4) & 0x0f0f0f0fu)), v[i * 4 + 1]);
            a += dot(float4(as_type<uchar4>(q.y & 0x0f0f0f0fu)), v[i * 4 + 2]);
            a += dot(float4(as_type<uchar4>((q.y >> 4) & 0x0f0f0f0fu)), v[i * 4 + 3]);
        }
        return a;
    }
};

template <int NV> struct Pk<6, NV> {
    static_assert(NV % 4 == 0, "a lane needs a multiple of 16 values");
    static float4 u(uint t) { return float4((uint4(t) >> uint4(0, 6, 12, 18)) & 63u); }
    static void prep(device const float* x, thread float4* v) {
        UNROLL for (int i = 0; i < NV; ++i) v[i] = ((device const float4*)x)[i];
    }
    static float dotp(device const uchar* w, thread const float4* v) {
        float a = 0;
        UNROLL for (int i = 0; i < NV / 4; ++i) {
            uint3 q = uint3(((device const packed_uint3*)w)[i]);
            a += dot(u(q.x), v[i * 4]);
            a += dot(u((q.x >> 24) | (q.y << 8)), v[i * 4 + 1]);
            a += dot(u((q.y >> 16) | (q.z << 16)), v[i * 4 + 2]);
            a += dot(u(q.z >> 8), v[i * 4 + 3]);
        }
        return a;
    }
};

// One lane's share of a K-column row (K <= 2048): K/32 consecutive values,
// always inside a single quantisation group.
template <int BITS, int G, int K> struct Row {
    static constexpr constant int E = K / 32;
    static constexpr constant int NV = E / 4;
    static constexpr constant int RB = K * BITS / 8;
    static constexpr constant int LB = E * BITS / 8;
    static constexpr constant int NG = K / G;
    float4 v[NV];
    float xs;
    void load(device const float* x, uint lane) {
        device const float* p = x + lane * E;
        Pk<BITS, NV>::prep(p, v);
        float4 s = 0;
        UNROLL for (int i = 0; i < NV; ++i) s += v[i];
        xs = s.x + s.y + s.z + s.w;
    }
    float eval(device const uchar* w, uint sb, uint lane) const thread {
        return sb_s(sb) * Pk<BITS, NV>::dotp(w + lane * LB, v) + sb_b(sb) * xs;
    }
    // eval() of two inputs, unpacking the weights once. 4 bits only.
    static float2 eval2(thread const Row& a, thread const Row& b, device const uchar* w, uint sb, uint lane) {
        float2 d = 0;
        w += lane * LB;
        UNROLL for (int i = 0; i < NV / 2; ++i) {
            const uint q = ((device const uint*)w)[i];
            const float4 lo = float4(as_type<uchar4>(q & 0x0f0f0f0fu)), hi = float4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu));
            d += float2(dot(lo, a.v[i * 2]) + dot(hi, a.v[i * 2 + 1]), dot(lo, b.v[i * 2]) + dot(hi, b.v[i * 2 + 1]));
        }
        return sb_s(sb) * d + sb_b(sb) * float2(a.xs, b.xs);
    }
    static uint group(uint lane) { return lane * E / G; }
};

// Every lane holds two horizontally adjacent elements of a simdgroup_float8x8,
// at this (row, column). Lets matrices be filled from gathered rows and read
// back without a detour through threadgroup memory.
inline int2 frag(uint lane) {
    return int2((lane >> 4) * 4 + ((lane >> 1) & 3), (lane & 1) * 2 + ((lane >> 3) & 1) * 4);
}

/// Instantiates a kernel template under a name the host can look up.
#define INST(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
