#pragma once
#include "image/image.h"
#include "qwen4/tiled.h"
#include "model/weights.h"
#include <string>
#include <vector>

/// The vision tower: turns pictures into embeddings for the text model.
///
/// Its weights, 0.9 GB, are only in memory while a prompt brings new pictures.
/// The embeddings of the last pictures are kept, because a conversation may
/// have to be read again.
class Vision {
public:
    /// Where the checkpoint is. Nothing is read yet.
    void open(const std::string& dir) { path = dir; }
    bool present() const { return path.size(); }

    /// Buffers to borrow, for `kPatches` patches: two of 1152 floats per patch,
    /// and one of kRest.
    struct Scratch { MBuf x, y, rest; };
    static constexpr int kPatches = Image::kHigh / 256;
    static constexpr size_t kRest = 5184;

    bool ready(const ImageId& id) const;
    /// Computes the embeddings of a picture, on the GPU alone.
    void look(const Image& image, const Scratch& scratch);
    /// One row of 2048 halves per token, of a picture that is ready.
    MBuf embeddings(const ImageId& id);
    /// After a prompt: frees the weights, and embeddings that are too many.
    void tidy();

private:
    static constexpr size_t kKeep = 128 << 20;   // bytes of embeddings
    static constexpr int kBlocks = 27;

    struct Dense { MBuf w, bias; };              // a matrix or a norm, bf16
    struct Block { Dense norm1, qkv, proj, norm2, up, down; };
    struct Seen { ImageId id; MBuf rows; uint64_t used; };

    std::string path;
    WeightStore ws;
    bool opened = false, loaded = false;
    MBuf grid;                                   // learned positions
    Dense patch, norm, merge1, merge2;
    std::vector<Block> blocks;
    Tiled wide, first, narrow, merge;
    Pipe pixels, start, layerNorm, heads, attention, add, gelu, geluExact, out;
    std::vector<Seen> seen;
    uint64_t clock = 0;

    void load();
};
