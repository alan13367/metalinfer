#pragma once
#include "gpu/metal.h"
#include "model/weights.h"

constexpr size_t F = sizeof(float), kHalf = sizeof(uint16_t);

/// Chooses the kernel for a product with a Dense matrix.
struct DenseOps {
    struct Set { Pipe step, stepO, stepWide, many, one, oneWide; } of[3];   // by bits - 4

    void load();
    /// y[T][stride] = x[T] . d. Inputs and their sums are as put_input() writes
    /// them, and the buffers have room for whole tiles of 8 or 32 tokens.
    void run(Cmd& c, const Dense& d, MBuf x, MBuf sums, MBuf y, int stride, int T) const;
};
