#pragma once
#include "gpu/metal.h"

/// A matrix kernel for many tokens, in tiles of 128 and of 32 tokens, and perhaps others
/// that are faster for few.
struct Tiled {
    struct Few { Pipe pipe; int rows, tokens, simds, most; };
    Pipe big, rest;
    std::vector<Few> few;   // the fastest first
    Few last = {};          // for the 1 to 8 tokens after whole tiles of the first of them
    Tiled() = default;
    /// `many`: whether there are kernels for many tokens. Without them, upTo() has to add
    /// one for every number of tokens that comes up.
    explicit Tiled(const std::string& name, bool many = true) : name(name) {
        if (!many) return;
        big = Metal::get().pipe("qmm_" + name);
        rest = Metal::get().pipe("qmm_" + name + "_rest");
    }
    /// Adds a kernel for up to `most` tokens, more than the ones before it. A threadgroup of
    /// `simds` simdgroups makes `rows` x `tokens` outputs, which is in the name of the kernel.
    Tiled& upTo(int most, int rows, int tokens, int simds) {
        few.push_back({Metal::get().pipe("qmm_" + name + "_" + std::to_string(rows) + "x" + std::to_string(tokens)), rows, tokens, simds, most});
        return *this;
    }
    /// Adds a kernel for tiles of `rows` x 8.
    Tiled& remainder(int rows, int simds) {
        last = {Metal::get().pipe("qmm_" + name + "_" + std::to_string(rows) + "x8"), rows, 8, simds, 8};
        return *this;
    }

private:
    std::string name;
};

/// Y[T][rows] = X[T] . W; W has M rows, X and Y are padded to 32 tokens, and Y
/// to 32 rows.
void encodeTiled(Cmd& c, const Tiled& p, MBuf w, MBuf sb, MBuf x, MBuf y, int M, int xStride, int yStride, int T);
