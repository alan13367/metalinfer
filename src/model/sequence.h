#pragma once
#include "gpu/metal.h"
#include <vector>

/// KV cache of one token sequence. All of it is keyed by absolute position, so
/// rewinding needs no work, and the buffers grow with the context.
struct Sequence {
    int cap = 0;                     // tokens the buffers hold
    std::vector<MBuf> k, v, pool;    // per layer, unset for linear attention layers
    std::vector<int> history;        // tokens fed so far
    static constexpr size_t kVec = 2 * 272, kPool = 64;   // bytes per token and layer (k, v / pool)

    /// Frees everything.
    void release();
    /// Copies the first n positions of another cache; both must hold them.
    void copyPrefix(const Sequence& from, int n);
};
