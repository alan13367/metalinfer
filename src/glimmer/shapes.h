#pragma once
#include "model/dense_ops.h"

/// The sizes the kernels in kernels/glimmer.metal are written for.
namespace glimmer {
constexpr int kHidden = 6656, kInter = 19968, kHeads = 32, kKV = 2, kHeadDim = 128;
constexpr int kQ = kHeads * kHeadDim;           // width of all queries, and of an attention's output
constexpr int kProj = 2 * kQ + 2 * kKV * kHeadDim;   // q | gate | k | v
constexpr int kWindow = 2048;                   // tokens a layer with a window sees
constexpr int kRing = 4096;                     // positions its cache holds (power of two): window, chunk, drafts
constexpr size_t kVec = kKV * kHeadDim * kHalf;   // bytes of a token's keys in one layer, or of its values
}  // namespace glimmer
