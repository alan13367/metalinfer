#pragma once
#include "gpu/metal.h"

/// A matrix kernel for many tokens, in tiles of 128 and of 32 tokens.
struct Tiled {
    Pipe big, rest;
    Tiled() = default;
    explicit Tiled(const std::string& name) : big(Metal::get().pipe("qmm_" + name)), rest(Metal::get().pipe("qmm_" + name + "_rest")) {}
};

/// Y[T][rows] = X[T] . W; W has M rows, X and Y are padded to 32 tokens, and Y
/// to 32 rows.
void encodeTiled(Cmd& c, const Tiled& p, MBuf w, MBuf sb, MBuf x, MBuf y, int M, int xStride, int yStride, int T);
