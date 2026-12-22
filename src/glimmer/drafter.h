#pragma once
#include "base/sampling.h"
#include "glimmer/dense_ops.h"
#include <vector>

/// DFlash-2, the draft model of Muse Glimmer. From the streams that the large
/// model leaves after 5 of its layers it guesses a whole block of tokens at once:
/// the last token and 7 masks go in, and come out as 16 candidates for each
/// place. A small table of which token follows which then picks one per place.
class GlimmerDrafter {
public:
    static constexpr int kLayers = 5, kKV = 8;
    static constexpr int kBlock = 8;         // DB in the kernels
    static constexpr int kWindow = 2047;     // tokens of context it sees before the block

    /// Reads the config. Nothing else works, and present() is false, until then.
    void open(const std::string& dir, int vocab);
    bool present() const { return nVocab > 0; }
    /// Buffers for passes of up to `chunk` tokens.
    void allocState(int chunk);
    void loadWeights();
    void release() { drop(); ws.release(); w = {}; }
    void loadPipelines();

    /// Which of its inputs the stream after this layer is, or -1.
    int tapAfter(int layer) const;
    MBuf taps, tapSums;                      // [token][5][hidden]
    /// Some tokens of a pass that belong to one lane. `depth`: their distances
    /// from position `at`.
    struct Span { int lane, first, T; Arg at; MBuf depth; };
    /// Turns the streams of the T tokens of a pass into context.
    void encodeContext(Cmd& c, int T, const std::vector<Span>& spans, MBuf fused, MBuf in, MBuf sums, MBuf p, MBuf ropeFreq);

    /// What a draft shares with the large model.
    struct Shared {
        const QMat& embed;
        const Dense& head;
        MBuf x, in, sums, p, act, actSums, q, y, ySums, br, ropeFreq, par;
    };
    /// Drafts up to 7 tokens to follow `next`, which goes to the position in par. With
    /// `after` they are a tree, as in Model::draft: the k places in it that are
    /// likeliest to be reached.
    int draft(int next, int* out, int* after, int k, const Dice& dice, int place, const Shared& shared);
    /// Forgets the pass encoded in advance.
    void drop() { for (Live& l : live) { l.ready = false; l.ahead = {}; } }
    /// Goes on with another lane.
    void use(int lane);
    MBuf ringK() const { return live[on].ringK; }
    MBuf ringV() const { return live[on].ringV; }
    static constexpr size_t kVec = kKV * glimmer::kHeadDim * kHalf;

private:
    struct Layer {
        Dense q, k, v, o, gate, up, down, attnConv, mlpConv;
        MBuf attnBase, mlpBase, preAttn, preMlp, qn;
    };
    struct Weights {
        Layer layers[kLayers];
        Dense fc;
        MBuf hiddenNorm, norm, kn, hiddenRank, before, after;
    } w;
    WeightStore ws;
    int nVocab = 0, mask = 0;
    std::vector<int> tapLayers;
    DenseOps ops;
    struct Pipes { Pipe embed, norm, act, context, prep, attn, before, after, rank; } ps;
    struct { MBuf ids, dyn, in2, sums2, logits, rank; } s;
    struct Live {
        MBuf ringK, ringV;   // [layer][position % kRing][8 heads][128], fp16
        Cmd ahead;
        bool ready = false;
    } live[4];
    int on = 0;

    void encode(Cmd& c, const Shared& shared);
    /// Picks the drafts from what the GPU left in logits and rank.
    int grow(int next, int* out, int* after, int k, const Dice& dice, int place) const;
};
