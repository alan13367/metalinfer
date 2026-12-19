#pragma once
#include "gpu/ane.h"
#include "qwen4/layers.h"
#include <memory>

/// Most of the dense matrices of every layer on the Neural Engine, as two
/// programs: the projections before attention, and everything from the result of
/// attention to the input of the experts. Prefill uses them once they are ready.
///
/// They have fp16 copies of weights that the GPU keeps in 8 bits, 3.2 GB in all.
class Offload {
public:
    ~Offload() { stop(); }
    /// Starts loading in the background. The layers have to outlive that. If it
    /// fails, ready() stays false.
    void start(const std::vector<LayerW>& layers, int count, int tokens);
    /// Frees everything.
    void stop();
    bool ready() const { return loaded; }
    /// Whether a program has failed since the start: the chunk is garbage then.
    bool failed() const { return queue && queue->failed(); }

    /// Memory for kAneTokens tokens on their way through a layer.
    struct Tile {
        AneBuf input, proj[2];  // of the projections; their result for linear, full attention
        AneBuf streams[4];      // the residual streams, each divided by its RMS
        AneBuf gates;           // gates of the block's output, divided by the same
        AneBuf mixed[2];        // result of attention
        AneBuf out, gates2, hidden, router, shared;   // after o_proj; for the experts: gates before the sigmoid, input, scores; shared expert
    };
    std::vector<Tile> tiles;    // of a whole chunk
    struct Layer { AneProgram proj, after; };
    std::vector<Layer> layers;
    std::unique_ptr<AneQueue> queue;

    /// The order in which the GPU goes through the stages of a chunk that is cut
    /// into parts. A part waits for the Neural Engine before kAttention and
    /// kExperts; the order is such that another part keeps the GPU busy then.
    enum Stage { kFront, kAttention, kExperts, kBack };   // kBack includes the next layer's kFront
    struct Step { Stage stage; int part, layer; };
    const std::vector<Step>& plan(int parts, const std::vector<LayerW>& layers, int count);

private:
    void load(const std::vector<LayerW>& layers, int count, int tokens);
    void clear();
    std::atomic<bool> loaded{false}, cancel{false};
    std::thread loader;
    std::vector<Step> plans[5];   // by number of parts
};
