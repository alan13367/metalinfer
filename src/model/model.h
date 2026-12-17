#pragma once
#include "model/config.h"
#include "model/layers.h"
#include "model/offload.h"
#include "model/sequence.h"
#include "model/tiled.h"
#include "model/vision.h"
#include <array>
#include <atomic>
#include <functional>
#include <string>
#include <vector>

/// Optional hooks into a long prefill.
struct PrefillHooks {
    std::vector<int> marks;                  // absolute positions where a chunk must end
    std::function<MBuf(int pos)> snapshot;   // chunk boundary: where to save the state, or nothing
    std::function<bool(int pos)> progress;   // tokens done so far, also after each picture; false stops after the running chunk
};

struct ModelOptions {
    int maxContext = 262144;
    bool speculate = true;   // keep the MTP draft head ready, if the model has one
    bool weights = true;     // false: leave them on disk until wake()
    bool ane = false;        // let the Neural Engine help with prefill
};

/// The network and its live state: a position in one attached sequence.
///
/// Tokens enter through prefill(), in chunks of up to kChunk, or through step()
/// and commit(), a few at a time with the option to take the last ones back.
class Model {
public:
    static constexpr int kStep = 8;       // tokens per step()
    static constexpr int kChunk = 4096;   // tokens per prefill chunk
    static constexpr int kGpuChunk = 2048;   // the same without the Neural Engine, where more gain nothing

    void load(const std::string& dir, const ModelOptions& options = {});

    /// Frees the weights, 20 GB, and keeps every sequence. Nothing but wake()
    /// and destruction may follow while they are gone.
    void sleep();
    /// Reads the weights again if they are gone.
    void wake();
    bool awake() const { return weightsIn; }
    /// Whether the Neural Engine helps with prefill by now: it needs a few
    /// seconds more than the weights.
    bool shared() const { return offload.ready(); }

    const ModelConfig& config() const { return cfg; }
    /// Whether the checkpoint can see pictures.
    bool sees() const { return vision.present(); }
    int maxContext() const { return maxSeq; }
    /// Number of tokens processed in the attached sequence.
    int position() const { return pos; }
    const std::vector<int>& history() const { return seq->history; }

    /// Empties the attached sequence.
    void reset();
    /// Switches to another sequence. The live state is undefined until
    /// restore() or reset().
    void attach(Sequence* to);
    Sequence* attached() { return seq; }
    /// Falls back to the built-in sequence, emptied, if `q` is attached.
    void detach(Sequence* q);
    /// Makes room for `tokens` positions in the attached sequence.
    void ensure(int tokens);

    /// The recurrences at the current position, as one blob of snapBytes().
    size_t snapBytes() const;
    void save(MBuf blob);
    void restore(MBuf blob, int at);

    /// Appends n tokens. Afterwards logits() holds the last token's logits.
    /// False if a hook stopped it; `pos` then says how far it got. `images` are
    /// those of the whole sequence, whose placeholders are among the ids.
    bool prefill(const int* ids, int n, const PrefillHooks* hooks = nullptr, const std::vector<ImageSpan>& images = {});
    /// Appends T <= kStep tokens, logits for all of them. Then commit()
    /// keeps the first `accepted` ones and takes the rest back.
    void step(const int* ids, int T);
    void commit(int accepted);
    /// Proposes up to k tokens to follow `next`, the token sampled from the
    /// current logits. Returns how many were written.
    int draft(int next, int* out, int k);
    /// Logits after the last prefill, or after token t of the last step().
    float* logits(int t = 0) const { return (float*)s.logits.host() + (size_t)t * cfg.vocab; }

    /// Keeps macOS from reclaiming the model's memory while it is idle, for a
    /// moment; call it about twice a second. Safe from any thread.
    void keepResident() { if (weightsIn) Metal::get().holdResident(); }

    /// Prints GPU time per kernel for one pass of T tokens after ctx others.
    void profile(int T, int ctx);

    /// Seconds spent since the caller last cleared them.
    struct Times { double step = 0, gpu = 0, draft = 0, host = 0; } times;

private:
    static constexpr int kDraftVocab = 131072;   // the draft only considers the most common tokens
    static constexpr int kPleRing = 8192; // PLE conv history (power of two, > kChunk + 9)
    static constexpr int kHidden = 512;   // hidden streams kept for the draft head (power of two)
    static constexpr int kStepInputs = 3; // in[] slot of step(); prefill uses the ones before
    static constexpr int kGrow = 32768;   // KV cache growth step, tokens
    static constexpr size_t kScores = 16 << 20;   // block scores held at once
    static constexpr size_t kArena = 24640;       // scratch floats per token that stages share
    static constexpr int kParts = 4;              // of a chunk shared with the Neural Engine
    static constexpr int kMinShared = 384;        // smallest chunk worth sharing with the Neural Engine

    ModelConfig cfg;
    WeightStore ws;
    QMat embed, lmHead;
    HcW mixer;
    struct { HcW mixer; QMat fcE, fcH; MBuf normE, normH; } mtp;
    std::vector<LayerW> layers;           // the MTP layer, if any, comes last
    int maxSeq = 0;
    bool speculate = false, useAne = false;
    std::atomic<bool> weightsIn{false};

    // --- live state: position, the recurrences at that position, and the
    // sequence whose KV cache is attached.
    Sequence own;                              // used unless attach() picks another
    Sequence* seq = &own;
    int pos = 0;
    int replays = 0, replaySlot = 0;      // accepted updates gdnState does not have yet
    std::vector<MBuf> gdnState, gdnReplay, gdnRing, idxRaw;
    MBuf pleRing, ropeFreq;
    int mtpPos = 0;                       // positions the draft head has seen
    MBuf hidden;                          // ring of final hidden streams
    int stepT = 0;                        // tokens of the uncommitted step()

    struct Scratch {
        MBuf x, nrm, dn, mxd, br, p, gy, q, rl, idx, sc, slot, act, sact, sg, plE, plP, plG, iq, score, sel, logits, par, settle;
        MBuf mE, mEn, mEp, mHn, mHp, mLog, mIds, mOut, mBest;
        MBuf up, qkv, sg2, xout, shd, ord, inv, task, args, rms;   // prefill only
    } s;
    MBuf arena;
    Offload offload;
    Vision vision;
    struct Inputs { MBuf ids, rows; } in[kStepInputs + 1];
    typedef std::array<int, 3> Ngram;     // a token and the two before it, which choose its table rows
    Ngram stepRows[kStep];                // whose rows in[kStepInputs] holds
    struct Pipes {
        Pipe proj, head, hcDown, oproj, hcUp, gdnProj, router, topk, glu, sglu, moeDown;
    } one, multi;
    struct { Pipe hcNorm, attnPrep, idxKeys, idxRaw, idxQuery, idxScore, idxSelect, attnStep, attnShort, attnBatch, gdnStep, pleGate, pleAdd; } ps;
    struct {
        Pipe embed, image, rows, score, dot, hcAct, hcMix, conv, ring, gdn, gnorm, glu, sort, xglu, xdown, moeSum;
    } pf;
    struct { Tiled wide, up, proj, oproj, router, sglu, sdown; } qmm;
    Pipe sharedDown, pRms, pMtpSum, pHidden, pArgPart, pArgPick, pAnePut, pAneGet, pAnePutGates, pAneGetGates, pAneNorm, pAneStream, pAneAdd;

    struct Ahead { Cmd cmd; int limit = 0; } ahead[kStep + 1];   // passes encoded in advance, by width
    Cmd lastPass;
    double napSec[kStep + 1] = {0};       // how long step() may sleep before polling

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
    /// Token i of a list and the two before it.
    Ngram ngramAt(const std::vector<int>& tokens, int i) const;
    /// Where the 16 table rows of a token are.
    static void ngramRows(const PleW& pw, const Ngram& tok, NgramRow* out);
    void readStepRows(const Ngram* tok, int first, int n);
    void readInputs(const Inputs& to, int first, int T);
    void encodeInputs(Cmd& c, const Inputs& from, int T);
    template <class Fn> void statePieces(int at, Fn f) const;
    void encodeState(Cmd& c, MBuf blob, int at, bool save);
    enum Mul { kProj, kHead, kDown, kOut, kGdnProj };
    void encodeMul(Cmd& c, Mul kind, const QMat& w, MBuf x, MBuf y, int T, int rows, MBuf ring = {}, MBuf conv = {}, Arg at = 0);
    /// Whether a context of n tokens has more key blocks than attention may use.
    static bool needsSparse(int n) { return n / 4 > 512; }
    void encodeAttn(Cmd& c, int li, int T, Arg at, int limit);
    void encodeHC(Cmd& c, const HcW& h, int T, bool write);
    void encodeMoe(Cmd& c, const MoeW& m, int T);
    void encodeGdnStep(Cmd& c, int li, int T, MBuf replay);
    void encodeSettle(Cmd& c);
    void encodeLayer(Cmd& c, int li, int T, Arg at, int limit, bool write);
    void encodeChunkHC(Cmd& c, const HcW& h, int T, bool write);
    void encodeChunkMix(Cmd& c, const HcW& h, int T);
    // Parts of a layer for a chunk.
    void encodePle(Cmd& c, int li, int T, int at, bool write);
    void encodeMixer(Cmd& c, int li, int T, int at);
    void encodeRouting(Cmd& c, int li, int T);
    void encodeExperts(Cmd& c, int li);
    void encodeExpertsOut(Cmd& c, int li, int T);
    void encodeChunk(Cmd& c, int li, int T, int at, bool write);
    Scratch partScratch(int index, int first, int size) const;
    void encodeShared(Cmd& c, int T);
    void encodeHidden(Cmd& c, MBuf x, Arg at, int T);
    void encodeMtp(Cmd& c, MBuf streams, MBuf next, int T, int at, bool logits);
    int encodeCatchUp(Cmd& c, int next, bool logits);
    void flushMtp(int next);
    void encodeStep(Cmd& c, int T, int limit, bool allLogits);
    void setPassArgs();
    void dropAhead() { for (Ahead& a : ahead) a = {}; }
};
