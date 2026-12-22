#pragma once
#include "qwen4/config.h"
#include "qwen4/layers.h"
#include "qwen4/offload.h"
#include "gpu/tiled.h"
#include "model/dflash.h"
#include "model/model.h"
#include "qwen4/vision.h"
#include <array>
#include <vector>

/// Qwen4-35B-A3B in oQ4e: linear attention, sparse attention, hyper-connections
/// and 256 experts. The kernels are specialised for its shapes.
class Qwen4 final : public Model {
public:
    static constexpr int kChunk = 4096;   // tokens per prefill chunk
    static constexpr int kGpuChunk = 2048;   // the same without the Neural Engine, where more gain nothing
    static constexpr int kShared = 24;       // tokens of a pass that several lanes share, USERS in the kernels

    void load(const std::string& dir, const ModelOptions& options) override;
    void sleep() override;
    void wake() override;
    bool shared() const override { return offload.ready(); }
    bool sees() const override { return vision.present(); }
    void reset() override;
    void attach(Sequence* to) override;
    void ensure(int tokens) override;
    size_t snapBytes() const override;
    void save(MBuf blob) override;
    void restore(MBuf blob, int at) override;
    bool prefill(const int* ids, int n, const PrefillHooks* hooks = nullptr, const std::vector<ImageSpan>& images = {}) override;
    void step(const int* ids, int T, const int* after) override;
    int widest() const override { return flash ? kShared : kStep; }
    void stepAll(const std::vector<Part>& parts) override;
    void commit(int accepted, const int* path) override;
    int draft(int next, int* out, int k, const Dice& dice, int place, int* after, double* chance) override;
    void draftAll(const std::vector<Drafting*>& all) override;
    using Model::draft;
    float* logits(int t = 0) const override { return (float*)s.logits.host() + (size_t)t * cfg.vocab; }
    DraftCosts costs() const override {
        if (flash) return {.pass = 11, .many = 2.5, .check = 1, .draft = 2.4, .token = 0, .depth = 7, .tile = 6};
        return {.pass = 11.5, .many = 1.2, .check = 1.2, .draft = 0, .token = 0.95, .depth = 6};
    }
    void profile(int T, int ctx) override;

private:
    static constexpr int kDraftVocab = 131072;   // the draft only considers the most common tokens
    static constexpr int kPleRing = 8192; // PLE conv history (power of two, > kChunk + 9)
    static constexpr int kFlashRing = 4096;       // positions in the caches of the draft model (power of two)
    static constexpr int kHidden = 512;   // hidden streams kept for the draft head (power of two)
    static constexpr int kGrow = 32768;   // KV cache growth step, tokens
    static constexpr size_t kScores = 16 << 20;   // block scores held at once
    static constexpr size_t kArena = 24640;       // scratch floats per token that stages share
    static constexpr int kParts = 4;              // of a chunk shared with the Neural Engine
    static constexpr int kMinShared = 384;        // smallest chunk worth sharing with the Neural Engine

    Qwen4Config cfg;
    WeightStore ws;
    QMat embed, lmHead;
    HcW mixer;
    struct { HcW mixer; QMat fcE, fcH; MBuf normE, normH; } mtp;
    std::vector<LayerW> layers;           // the MTP layer, if any, comes last
    bool speculate = false, useAne = false;   // speculate: with the MTP layer
    bool flash = false;                   // or with a draft model
    DFlash drafter;
    DFlash::Shared drafting;

    MBuf ropeFreq;
    struct Inputs { MBuf ids, rows; } in[3], mixed;   // of the chunks of a prefill, and of a shared pass
    typedef std::array<int, 3> Ngram;     // a token and the two before it, which choose its table rows
    struct Ahead { Cmd cmd; int limit = 0; };
    /// The live state of a lane: the recurrences at its position.
    struct Live {
        int replays = 0, replaySlot = 0;  // accepted updates gdnState does not have yet
        std::vector<MBuf> gdnState, gdnReplay, gdnRing, idxRaw;
        MBuf pleRing;
        int mtpPos = 0;                   // positions the draft head has seen
        MBuf hidden;                      // ring of final hidden streams
        int stepT = 0;                    // tokens of the uncommitted step()
        MBuf par;                         // see setPassArgs()
        Inputs in;                        // of step()
        Ngram stepRows[kStep];            // whose rows are in there
        Ahead ahead[kStep + 1];           // passes encoded in advance, by width
    } live[kLanes];
    Live& me() { return live[on]; }
    const Live& me() const { return live[on]; }
    /// Some tokens of a pass that belong to one lane. limit: the longest context
    /// that the encoded pass has to handle; replay: the updates it applies first.
    struct Span { int lane, first, T; Arg at; int limit; MBuf replay; };
    typedef std::vector<Span> Spans;
    struct { std::vector<Part> parts; std::vector<int> limits; Cmd cmd; } together;   // the next shared pass, if its parts are alike

    struct Scratch {
        MBuf x, nrm, dn, mxd, br, p, gy, q, rl, idx, sc, slot, act, sact, sg, plE, plP, plG, iq, score, sel, logits, settle;
        MBuf mE, mEn, mEp, mHn, mHp, mLog, mIds, mOut, mBest;
        MBuf up, qkv, sg2, xout, shd, ord, inv, task, args, rms;   // prefill only
    } s;
    MBuf arena;
    Offload offload;
    Vision vision;
    struct Pipes {
        Pipe proj, head, hcDown, oproj, hcUp, gdnProj, router, topk, glu, sglu, moeDown;
    } one, multi;
    struct { Pipe hcNorm, attnPrep, idxKeys, idxRaw, idxQuery, idxScore, idxSelect, attnStep, attnShort, attnBatch, gdnStep, gdnConv, pleGate, pleAdd; } ps;
    struct {
        Pipe embed, image, rows, score, dot, hcAct, hcMix, conv, ring, gdn, gnorm, glu, sort, xglu, xdown, moeSum;
    } pf;
    struct { Tiled wide, up, proj, oproj, router, sglu, sdown, head, hcDown; } qmm;
    Pipe sharedDown, sharedUp, pRms, pMtpSum, pHidden, pArgPart, pArgPick, pAnePut, pAneGet, pAnePutGates, pAneGetGates, pAneNorm, pAneStream, pAneAdd;

    Cmd lastPass;
    bool holdLast = false;   // the chunk being encoded leaves the update of its last token pending
    double napSec[kShared + 1] = {0};       // how long step() may sleep before polling

    void loadWeights();
    HcW loadHc(const std::string& prefix);
    AttnW loadAttn(const std::string& prefix);
    GdnW loadGdn(const std::string& prefix);
    MoeW loadMoe(const std::string& prefix);
    PleW loadPle(const std::string& prefix);
    void loadPipelines();
    static void layoutArena(Scratch& s, MBuf arena, size_t T);
    void allocState();
    void clearState();
    void enterLane() override;
    /// Token i of a list and the two before it.
    Ngram ngramAt(const std::vector<int>& tokens, int i) const;
    /// Where the 16 table rows of a token are.
    static void ngramRows(const PleW& pw, const Ngram& tok, NgramRow* out);
    void readStepRows(const Ngram* tok, int first, int n);
    void readIds(const Inputs& to, int first, int T);
    void readRows(const Inputs& to, int first, int T);
    void readInputs(const Inputs& to, int first, int T);
    void encodeRows(Cmd& c, const Inputs& from, int T);
    void encodeInputs(Cmd& c, const Inputs& from, int T, const Spans& spans);
    template <class Fn> void statePieces(int at, Fn f) const;
    void encodeState(Cmd& c, MBuf blob, int at, bool save);
    enum Mul { kProj, kHead, kDown, kOut, kGdnProj };
    void encodeMul(Cmd& c, Mul kind, const QMat& w, MBuf x, MBuf y, int T, int rows, MBuf ring = {}, MBuf conv = {}, Arg at = 0);
    /// Whether a context of n tokens has more key blocks than attention may use.
    static bool needsSparse(int n) { return n / 4 > 512; }
    /// `score`: where in s.score the scores of the key blocks go.
    void encodeAttn(Cmd& c, int li, const Span& n, size_t score = 0);
    void encodeHC(Cmd& c, const HcW& h, int T, bool write);
    void encodeMoe(Cmd& c, int li, int T);
    void encodeGdnStep(Cmd& c, int li, const Span& n);
    void encodeSettle(Cmd& c);
    void encodeLayer(Cmd& c, int li, int T, const Spans& spans, bool write);
    void encodeChunkHC(Cmd& c, const HcW& h, int T, bool write);
    void encodeChunkMix(Cmd& c, const HcW& h, int T);
    // Parts of a layer for a chunk.
    void encodePle(Cmd& c, int li, int T, int at, bool write);
    void encodeMixer(Cmd& c, int li, int T, int at, bool hold);
    void encodeRouting(Cmd& c, int li, int T);
    void encodeExperts(Cmd& c, int li);
    void encodeExpertsOut(Cmd& c, int li, int T);
    void encodeChunk(Cmd& c, int li, int T, int at, bool write);
    Scratch partScratch(int index, int first, int size) const;
    void encodeShared(Cmd& c, int T);
    /// What the draft model needs from a chunk of T tokens: the last ones it can see.
    static int flashFirst(int T) { return std::max(0, T - DFlash::kWindow); }
    /// Keeps the input of layer li's attention for the draft model, if it wants it. s holds
    /// the T tokens of a pass from number `first` on, of `all`.
    void encodeTap(Cmd& c, int li, int first, int T, int all);
    void encodeFlash(Cmd& c, const Spans& spans, int all);
    void encodeHidden(Cmd& c, MBuf x, MBuf hidden, Arg at, int T);
    void encodeMtp(Cmd& c, MBuf streams, MBuf next, int T, int at, bool logits);
    int encodeCatchUp(Cmd& c, int next, bool logits);
    void flushMtp(int next);
    void encodeStep(Cmd& c, const Inputs& from, int T, const Spans& spans, bool allLogits, bool early = false);
    /// T tokens of a lane as part of a step, from place `first` on.
    Span spanOf(int lane, int first, int T, int limit) const { return {lane, first, T, live[lane].par, limit, live[lane].par.at(2 * sizeof(int))}; }
    /// Takes the tokens of a step into the sequence of the lane in use.
    void take(const int* ids, int T);
    /// Runs a pass of T tokens that was encoded in advance. Meanwhile `rows` reads their
    /// n-gram rows, and `encode` prepares the next one.
    void run(Cmd c, int T, const std::function<void()>& rows, const std::function<void()>& encode);
    void setPassArgs();
    void dropAhead() {
        for (Live& l : live) for (Ahead& a : l.ahead) a = {};
        together = {};
        drafter.drop();
    }
};
