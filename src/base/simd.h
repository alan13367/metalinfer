#pragma once
#include <arm_neon.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

/// Converts bf16 values (any alignment) to float.
inline void bf16ToF32(const void* src, float* dst, size_t n) {
    const uint8_t* s = (const uint8_t*)src;
    for (size_t i = 0; i < n; i++) {
        uint16_t h;
        memcpy(&h, s + i * 2, 2);
        const uint32_t bits = (uint32_t)h << 16;
        memcpy(&dst[i], &bits, 4);
    }
}

/// Largest of n floats (n a multiple of 16).
inline float blockMax(const float* v, int n) {
    float32x4_t a = vld1q_f32(v), b = vld1q_f32(v + 4), c = vld1q_f32(v + 8), d = vld1q_f32(v + 12);
    for (int i = 16; i < n; i += 16) {
        a = vmaxq_f32(a, vld1q_f32(v + i));
        b = vmaxq_f32(b, vld1q_f32(v + i + 4));
        c = vmaxq_f32(c, vld1q_f32(v + i + 8));
        d = vmaxq_f32(d, vld1q_f32(v + i + 12));
    }
    return vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
}
/// Index of the first maximum.
inline int argmax(const float* v, int n) {
    const int B = 256;
    float best = -INFINITY;
    int at = 0;
    for (int i = 0; i < n; i += B) {
        const int len = n - i < B ? n - i : B;
        if (len == B && !(blockMax(v + i, B) > best)) continue;
        for (int j = i; j < i + len; j++) if (v[j] > best) { best = v[j]; at = j; }
    }
    return at;
}
