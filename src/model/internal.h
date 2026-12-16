#pragma once
#include <cstddef>

// Shared by the files that implement Model.
constexpr size_t F = sizeof(float);
constexpr size_t kGdnState = (size_t)32 * 128 * 128;   // floats per GDN state
constexpr int kConvRing = 16;                          // GDN conv history, RING in the kernels
