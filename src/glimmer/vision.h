#pragma once
#include "base/json.h"
#include "gpu/tiled.h"
#include "image/image.h"
#include "model/picture_cache.h"
#include "model/weights.h"
#include <string>
#include <vector>

/// The vision tower of Muse Glimmer: turns pictures into embeddings for the text
/// model. Its weights, 3.8 GB, are only in memory while a prompt brings new
/// pictures, and so are its buffers.
class GlimmerVision {
public:
    static constexpr int kTokens = 4096;   // most tokens of a picture

    /// Takes the shapes from the checkpoint's config.json. Reads no weights yet.
    void open(const std::string& dir, const Json& config);
    bool present() const { return path.size(); }

    bool ready(const ImageId& id) const { return done.has(id); }
    /// Computes the embeddings of a picture, on the GPU alone.
    void look(const Image& image);
    /// One row of 6656 halves per token, of a picture that is ready.
    MBuf embeddings(const ImageId& id) { return done.get(id); }
    /// Frees the weights.
    void rest();
    /// After a prefill: frees embeddings that are too many and not `needed`.
    void trim(const std::function<bool(const ImageId&)>& needed = {}) { done.trim(needed); }

private:
    struct Dense { MBuf w, bias; };   // a matrix or a norm, bf16
    struct Block { Dense norm1, q, k, v, proj, norm2, up, down; };

    std::string path;
    std::vector<bool> full;           // per block: sees all of the picture
    WeightStore ws;
    bool opened = false, loaded = false;
    MBuf patch, grid, merge1, merge2, project;
    Dense before, after;              // norms
    std::vector<Block> blocks;
    Tiled first, wide, narrow, merge, adapt;
    Pipe pixels, start, norm, heads, attention, add, gelu, join, out;
    PictureCache done;

    void load();
};
