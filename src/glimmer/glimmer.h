#pragma once
#include "glimmer/drafter.h"
#include "glimmer/vision.h"
#include "model/model.h"
#include "model/weights.h"
#include <vector>

/// Muse Glimmer 30B: 52 dense layers. Three of four only see the last 2,048
/// tokens, the fourth sees everything. The kernels are specialised for its shapes.
class Glimmer final : public Model {
public:
    static constexpr int kChunk = 512;   // tokens per prefill chunk

    void load(const std::string& dir, const ModelOptions& options) override;
    void sleep() override;
    void wake() override;
    bool sees() const override { return vision.present(); }
    void reset() override;
    void attach(Sequence* to) override;
    void ensure(int tokens) override;
    size_t snapBytes() const override;
    void save(MBuf blob) override;
    void restore(MBuf blob, int at) override;
    bool prefill(const int* ids, int n, const PrefillHooks* hooks = nullptr, const std::vector<ImageSpan>& images = {}) override;
    bool branches() const override { return true; }
    void step(const int* ids, int T, const int* after) override;
    void commit(int accepted, const int* path) override;
    int draft(int next, int* out, int k, const Dice& dice, int place, int* after) override;
    float* logits(int t = 0) const override { return (float*)s.logits.host() + (size_t)t * nVocab; }
    /// Two to eight tokens take the same time, in a draft as well.
    DraftCosts costs() const override { return {.pass = 49, .many = 13, .check = 0.1, .draft = 9, .token = 0, .depth = speculate ? 7 : -1}; }
    void profile(int T, int ctx) override;

private:
    static constexpr int kGrow = 32768;   // KV cache growth step, tokens

    struct Layer {
        Dense q, k, v, gate, o, mlpGate, up, down;
        MBuf preAttn, postAttn, preMlp, postMlp;   // scales of the norms
    };
    std::vector<bool> full;                // per layer: sees the whole context
    std::vector<Layer> layers;
    WeightStore ws;
    QMat embed;
    Dense lmHead;
    MBuf finalNorm, ropeFreq;
    double ropeTheta = 0;
    bool speculate = false;
    GlimmerDrafter drafter;
    GlimmerVision vision;
    DenseOps ops;

    struct Scratch {
        MBuf x, in, inSums, p, act, actSums, q, y, ySums, br, logits;
        MBuf ids, stepIds, par;   // par: the position, for passes encoded in advance
        MBuf depth, sees, line;   // the tree of a step: see gl_prep and gl_attn; line: the depths of a chunk
    } s;
    struct Pipes { Pipe embed, norm, act, prep, attnStep, attnMany, tap, limit, image; } ps;

    // --- live state: keys and values of the layers with a window. The other
    // layers have theirs in the attached sequence.
    std::vector<MBuf> ringK, ringV;
    int stepT = 0;                         // tokens of the uncommitted step()

    struct Ahead { Cmd cmd; bool ready = false; } ahead[kStep + 1];
    Cmd lastPass;
    double napSec[kStep + 1] = {};

    void loadWeights();
    void loadPipelines();
    void allocState();
    void dropAhead();
    /// One pass: embeds T tokens from `ids`, and runs all layers. logits: of how
    /// many tokens at the end. `images`: those of the whole sequence, if any are
    /// among the tokens.
    void encodePass(Cmd& c, MBuf ids, int T, Arg at, int logits, const std::vector<ImageSpan>& images = {});
    /// Computes the embeddings of the pictures up to `end` that are not ready.
    /// False if a hook stopped it.
    bool look(const std::vector<ImageSpan>& images, int end, const PrefillHooks* hooks);
    /// cacheOnly: just the keys and values, which is all that a chunk needs of the
    /// last layer unless its logits are wanted.
    void encodeLayer(Cmd& c, int li, int T, Arg at, bool cacheOnly);
    void setPos() { *(int*)s.par.host() = pos; }
    /// Which token each of a step follows, as in step(). Null: the one before.
    void setTree(const int* after);
    /// Moves what the caches hold for one position to another.
    void moveState(int from, int to);
    template <class Fn> void statePieces(int at, Fn f) const;
    void encodeState(Cmd& c, MBuf blob, int at, bool save);
};
