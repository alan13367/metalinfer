#pragma once
#include "base/file.h"
#include "gpu/metal.h"
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

/// Where a tensor lives in the checkpoint.
struct TensorRef {
    int shard = -1;
    std::string dtype;
    std::vector<int> shape;
    size_t start = 0, end = 0;
    int64_t count() const { int64_t c = 1; for (int s : shape) c *= s; return c; }
};

/// Affine-quantised matrix re-tiled for the kernels (see kernels/common.metal).
/// sb packs scale | bias<<16 (both bf16) per quantisation group.
struct QMat {
    MBuf w, sb;
    int M = 0, K = 0, bits = 0, G = 0;
};

/// The same for the kernels in kernels/dense.metal, which describes the layout.
/// Groups of 64 and 4 to 6 bits, whose part above 4 is in e.
struct Dense {
    MBuf w, e, sb;
    int M = 0, K = 0, bits = 0;
};

/// Reads the safetensors shards. Model weights are copied into aligned Metal
/// buffers (checkpoint offsets are odd, which costs the GPU dearly); only the
/// n-gram table keeps being served from the file mapping.
class WeightStore {
public:
    void open(const std::string& dir);

    bool has(const std::string& name) const { return index.count(name) > 0; }
    const TensorRef& ref(const std::string& name) const;
    /// The tensor in the file mapping.
    const uint8_t* ptr(const std::string& name) const;
    const FileMap& file(const TensorRef& r) const { return *shards[r.shard].map; }

    /// Small tensors, read right away.
    std::vector<float> readF32(const std::string& name) const;
    std::vector<int64_t> readI64(const std::string& name) const;
    MBuf upload(const std::vector<float>& v);
    /// RMSNorm scale: the checkpoint stores weight, the model uses 1 + weight.
    MBuf normScale(const std::string& name);

    // Large tensors are queued, and copied by run().
    /// Allocates a matrix of M rows and K columns; fill it with addRows().
    QMat matrix(int M, int K, int bits, int G);
    /// Queues tensor `name` (".weight") into q: source row r goes to row
    /// first + r*step. K > 2048 is split into 2048-column segments. Returns the
    /// row after the last one.
    int addRows(QMat& q, const std::string& name, int first = 0, int step = 1, int srcFirst = 0, int srcRows = -1);
    /// One tensor, same row order.
    QMat load(const std::string& name, int K, int bits, int G);
    /// A matrix for the kernels in dense.metal. Its width tells the bits; one in bf16
    /// is quantised to 6.
    Dense dense(const std::string& name, int K);
    /// A matrix whose rows stay packed as they are, as embeddings do.
    QMat packed(const std::string& name, int K);
    /// Raw copy of a tensor, with `spare` bytes of zeros after it.
    MBuf loadRaw(const std::string& name, size_t spare = 0);
    /// Executes the queued copies from several threads. After this the mapping
    /// only serves single rows of the n-gram table.
    void run(int nThreads = 12);
    /// Frees every buffer handed out so far. The files stay open. `idle`: the GPU
    /// needs nothing else for now either.
    void release(bool idle = true);

private:
    struct Shard {
        std::unique_ptr<FileMap> map;
        int fd = -1;
    };
    // Copies `rows` file rows, each made of `segs` pieces of `piece` bytes:
    // piece s of row r lands at dst + r*rowStride + s*segStride.
    // With off2 set the source is two bf16 arrays (scales, biases) that get
    // interleaved; `piece` is then the size of one source piece.
    struct Job {
        int fd;
        size_t off, off2, rows, segs, piece;
        uint8_t* dst;
        size_t rowStride, segStride;
    };
    std::vector<Shard> shards;
    std::unordered_map<std::string, TensorRef> index;
    std::vector<Job> jobs;
    std::vector<std::function<void()>> tasks;   // other work for run()
    id<MTLBuffer> arena = nil;   // small tensors share buffers
    size_t arenaUsed = 0;
    std::vector<id<MTLBuffer>> buffers;   // all of them, arenas included

    MBuf alloc(size_t bytes);
    Dense quantised(const std::string& name, int K);
};
