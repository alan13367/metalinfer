#pragma once
#include "base/sampling.h"
#include "model/dense_ops.h"
#include "model/model.h"
#include <functional>
#include <string>
#include <vector>

/// DFlash-2, a draft model. From the streams that the large model has after 5 of
/// its layers it guesses a whole block of tokens at once: the last token and 7
/// masks go in, and come out as 16 candidates for each place. A small table of
/// which token follows which then picks one per place.
///
/// The kernels are in kernels/dflash.metal, for the two shapes below.
class DFlash {
public:
    static constexpr int kLayers = 5, kHeadDim = 128;
    static constexpr int kBlock = 8;         // DB in the kernels
    static constexpr int kWindow = 2048;     // tokens it sees, the block included

    /// What sets the draft models of two families apart.
    struct Shape {
        int hidden, inter, heads, kv;
        bool causal;     // whether a token of the block sees only the ones before it
        double trust;    // below 1: it is surer of itself than it should be
        int common;      // it only proposes the first so many tokens, and the last kSpecial; 0: all
        int places;      // most tokens of a run, for all lanes together
    };
    static constexpr int kSpecial = 512;     // what a tokenizer adds at the end, such as the marks around tool calls
    static constexpr Shape kGlimmer = {6656, 19968, 32, 8, false, 0.7, 0, 8}, kQwen4 = {2048, 6144, 16, 2, true, 0.7, 131072, 32};

    /// Reads the config. Nothing else works, and present() is false, until then.
    void open(const std::string& dir, int vocab, const Shape& shape);
    bool present() const { return nVocab > 0; }
    /// Buffers for passes of up to `chunk` tokens, and caches of `ring` positions (a
    /// power of two): the window and a chunk have to fit.
    void allocState(int chunk, int ring);
    void loadWeights();
    void release() { drop(); ws.release(); w = {}; }
    void loadPipelines();

    /// The distances 0, 1, 2 ... for a Span whose tokens follow each other.
    MBuf line() const { return s.line; }
    /// Number of tokens it can propose.
    int columns() const { return of.common ? of.common + kSpecial : nVocab; }
    /// Which of its inputs the stream after this layer is, or -1.
    int tapAfter(int layer) const;
    /// Keeps T rows of x, the streams after the layer of input number `slot`, as those
    /// of the tokens from `first` on.
    void encodeTap(Cmd& c, MBuf x, int slot, int first, int T) const;
    /// Some tokens of a pass that belong to one lane. `depth`: their distances
    /// from position `at`.
    struct Span { int lane, first, T; Arg at; MBuf depth; };
    /// Turns the T kept rows into context. The other buffers are scratch: `fused` and `p`
    /// hold a stream and 10 heads' keys per token, `in` and `sums` the input of a matrix.
    void encodeContext(Cmd& c, int T, const std::vector<Span>& spans, MBuf fused, MBuf in, MBuf sums, MBuf p) const;

    /// What a draft shares with the large model: two of its matrices, and scratch.
    struct Shared {
        std::function<void(Cmd&, MBuf ids, MBuf x, int T)> embed;                  // T tokens to streams
        std::function<void(Cmd&, MBuf in, MBuf sums, MBuf logits, int T)> head;    // inputs of a matrix to logits[T][columns()]
        MBuf x, in, sums, p, act, actSums, q, y, ySums, br;
    };
    /// Drafts up to 7 tokens to follow `next`, or fewer for each of several lanes if they do
    /// not fit in a run otherwise. par: where the position of `next` is, one buffer for each of them. With
    /// `after` they are a tree, as in Model::draft: the places in it that are likeliest to
    /// be reached. chance[i]: that the reply gets to out[i].
    void draft(const std::vector<Drafting*>& all, const std::vector<MBuf>& par, const Shared& shared);
    /// Forgets the pass encoded in advance.
    void drop() { ahead = {}; aheadOf.clear(); }
    /// Goes on with another lane.
    void use(int lane);
    MBuf ringK() const { return live[on].ringK; }
    MBuf ringV() const { return live[on].ringV; }
    /// Bytes of a token's keys in one layer of a ring, or of its values.
    size_t vec() const { return (size_t)of.kv * kHeadDim * kHalf; }

private:
    struct Layer {
        Dense q, k, v, o, gate, up, down, attnConv, mlpConv;
        MBuf attnBase, mlpBase, preAttn, preMlp, qn;
    };
    struct Weights {
        Layer layers[kLayers];
        Dense fc;
        MBuf hiddenNorm, norm, kn, hiddenRank, before, after, ropeFreq;
    } w;
    Shape of = kGlimmer;
    WeightStore ws;
    int nVocab = 0, mask = 0, nRing = 0;
    double ropeTheta = 0;
    std::vector<int> tapLayers;
    DenseOps ops;
    struct Pipes { Pipe norm, act, tap, context, prep, attn, before, after, rank; } ps;
    struct { MBuf taps, tapSums, line, ids, dyn, in2, sums2, logits, rank; } s;   // taps: [token][5][hidden]
    struct Live {
        MBuf ringK, ringV;   // [layer][position % nRing][key/value heads][128], fp16
    } live[Model::kLanes];
    int on = 0;
    Cmd ahead;                 // the next pass,
    std::vector<int> aheadOf;  // if it is for these lanes
    double nap = 0;          // how long draft() may sleep before polling

    /// Tokens in the block of each of n lanes: a power of two, so that none lies in two tiles.
    int rowsOf(int n) const { return std::min(kBlock, of.places / (n == 3 ? 4 : n)); }
    void encode(Cmd& c, const std::vector<int>& lanes, const std::vector<MBuf>& par, const Shared& shared);
    /// Picks the drafts from what the GPU left in logits and rank, in `rows` rows from `first` on.
    int grow(const Drafting& d, int first, int rows) const;
};
