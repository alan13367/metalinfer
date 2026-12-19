#pragma once
#include "gpu/metal.h"
#include "image/image.h"
#include <vector>

/// KV cache of one token sequence. All of it is keyed by absolute position, so
/// rewinding needs no work, and the buffers grow with the context.
struct Sequence {
    int cap = 0;                     // tokens the buffers hold
    std::vector<MBuf> k, v, pool;    // per layer, unset for linear attention layers
    MBuf rotary;                     // per token the 3 positions its keys and queries are rotated by
    std::vector<int> history;        // tokens fed so far
    struct Picture { int at; ImageId id; int end() const { return at + id.tokens(); } };
    std::vector<Picture> pictures;   // where their placeholders are, in order
    size_t vec = kVec;               // bytes per token and layer of k, and of v
    static constexpr size_t kVec = 2 * 272, kPool = 64, kRotary = 3 * sizeof(int);   // bytes per token (and layer: k, v / pool)

    /// Frees everything.
    void release();
    /// Copies the first n positions of another cache; both must hold them.
    void copyPrefix(const Sequence& from, int n);
    /// Forgets the tokens from n on.
    void cut(int n);
    /// Appends tokens at the end, and the pictures that begin among them.
    void append(const int* ids, int n, const std::vector<ImageSpan>& images = {});
    /// Writes the rotary positions of the tokens from `first` up to `last`, which
    /// may lie beyond the end. Text counts up by one in all three. A picture
    /// counts its rows in the second and its columns in the third, and the text
    /// after it goes on from the larger of the two.
    void place(int first, int last);
};
