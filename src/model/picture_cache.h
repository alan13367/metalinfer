#pragma once
#include "gpu/metal.h"
#include "image/image.h"
#include <functional>
#include <vector>

/// The embeddings of the last pictures. They are kept because a conversation may
/// have to be read again.
class PictureCache {
public:
    bool has(const ImageId& id) const;
    /// One row per token. Throws if the picture is not here.
    MBuf get(const ImageId& id);
    /// Takes over a buffer from Metal::allocNow().
    void put(const ImageId& id, MBuf rows, size_t bytes);
    /// Frees the ones that were not used for longest, if they are too many, but none
    /// that is `needed`.
    void trim(const std::function<bool(const ImageId&)>& needed = {});

private:
    static constexpr size_t kKeep = 128 << 20;   // bytes
    struct Entry { ImageId id; MBuf rows; size_t bytes; uint64_t used; };
    std::vector<Entry> all;
    uint64_t clock = 0;
};
