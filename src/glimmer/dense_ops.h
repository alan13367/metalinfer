#pragma once
#include "gpu/metal.h"
#include "model/weights.h"

constexpr size_t F = sizeof(float), kHalf = sizeof(uint16_t);

/// The sizes the kernels in kernels/glimmer.metal are written for.
namespace glimmer {
constexpr int kHidden = 6656, kInter = 19968, kHeads = 32, kKV = 2, kHeadDim = 128;
constexpr int kQ = kHeads * kHeadDim;           // width of all queries, and of an attention's output
constexpr int kProj = 2 * kQ + 2 * kKV * kHeadDim;   // q | gate | k | v
constexpr int kWindow = 2048;                   // tokens a layer with a window sees
constexpr int kRing = 4096;                     // positions its cache holds (power of two): window, chunk, drafts
constexpr size_t kVec = kKV * kHeadDim * kHalf;   // bytes of a token's keys in one layer, or of its values
}  // namespace glimmer

/// Chooses the kernel for a product with a Dense matrix.
struct DenseOps {
    struct Set { Pipe step, stepO, stepWide, many, one, oneWide; } of[3];   // by bits - 4

    void load();
    /// y[T][stride] = x[T] . d. Inputs and their sums are as put_input() writes
    /// them, and the buffers have room for whole tiles of 8 or 32 tokens.
    void run(Cmd& c, const Dense& d, MBuf x, MBuf sums, MBuf y, int stride, int T) const;
};
