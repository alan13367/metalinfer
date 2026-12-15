#pragma once
#include "model/config.h"
#include "model/layers.h"
#include "model/sequence.h"
#include <functional>
#include <string>
#include <vector>

/// Optional hooks into a long prefill.
struct PrefillHooks {
    std::vector<int> marks;                  // absolute positions where a chunk must end
    std::function<MBuf(int pos)> snapshot;   // chunk boundary: where to save the state, or nothing
    std::function<bool(int pos)> progress;   // tokens done so far; false stops after the running chunk
};

struct ModelOptions {
    int maxContext = 262144;
    bool speculate = true;   // keep the MTP draft head ready, if the model has one
};

/// The network and its live state: a position in one attached sequence.
///
/// Tokens enter through prefill(), in chunks of up to kChunk, or through step()
/// and commit(), a few at a time with the option to take the last ones back.
class Model {
public:
    static constexpr int kStep = 4;       // tokens per step()
    static constexpr int kChunk = 2048;   // tokens per prefill chunk

    void load(const std::string& dir, const ModelOptions& options = {});

    const ModelConfig& config() const { return cfg; }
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
    /// False if a hook stopped it; `pos` then says how far it got.
    bool prefill(const int* ids, int n, const PrefillHooks* hooks = nullptr);
    /// Appends T <= kStep tokens, logits for all of them. The GDN state after
    /// each token is kept until commit() picks how many were accepted.
    void step(const int* ids, int T);
    void commit(int accepted);
    /// Proposes up to k tokens to follow `next`, the token sampled from the
    /// current logits. Returns how many were written.
    int draft(int next, int* out, int k);
    /// Logits after the last prefill, or after token t of the last step().
    float* logits(int t = 0) const { return (float*)s.logits.host() + (size_t)t * cfg.vocab; }

    /// Keeps macOS from reclaiming the model's memory while it is idle, for a
    /// moment; call it about twice a second. Safe from any thread.
    void keepResident() { Metal::get().holdResident(); }

    /// Prints GPU time per kernel for one pass of T tokens after ctx others.
    void profile(int T, int ctx);

    /// Seconds spent since the caller last cleared them.
    struct Times { double step = 0, draft = 0, host = 0; } times;

private:
    static constexpr int kDraftVocab = 131072;   // the draft only considers the most common tokens
    static constexpr int kPleRing = 4096; // PLE conv history (power of two, > kChunk + 9)
    static constexpr int kSlots = kStep + 1;
    static constexpr int kGrow = 32768;   // KV cache growth step, tokens
    static constexpr size_t kScores = 16 << 20;   // block scores held at once

    ModelConfig cfg;
    WeightStore ws;
    QMat embed, lmHead;
    HcW mixer;
    struct { HcW mixer; QMat fcE, fcH; MBuf normE, normH; } mtp;
    std::vector<LayerW> layers;           // the MTP layer, if any, comes last
    int maxSeq = 0;
    bool speculate = false;

    // --- live state: position, the recurrences at that position, and the
    // sequence whose KV cache is attached.
    Sequence own;                              // used unless attach() picks another
    Sequence* seq = &own;
    int pos = 0;
    int gdnCur = 0;                       // live GDN state slot
    std::vector<MBuf> gdnState, gdnRing, idxRaw;
    MBuf pleRing, ropeFreq;
    int mtpPending = 0;                   // hidden states the draft head has not seen
    MBuf mtpH, hPrev;                     // where they are
    int stepT = 0;                        // tokens of the uncommitted step()

    struct Scratch {
        MBuf x, nrm, dn, mxd, br, p, gy, q, rl, idx, sc, act, sact, sg, plE, plP, plG, iq, score, sel, logits, par;
        MBuf mE, mEn, mEp, mHn, mHp, mLog;
        MBuf up, qkv, sg2, xout, shd, ord, inv, task, args;   // prefill only
    } s;
    struct { MBuf ids, rows; } in[3];     // prefill inputs of the chunks in flight
    struct Pipes {
        Pipe proj, one, head, hcDown, oproj, hcUp, gdnProj, gdnStep, router;
    } pt[kStep + 1];
    struct { Pipe hcNorm, attnPrep, idxKeys, idxQuery, idxScore, idxSelect, attnStep, attnShort, attnBatch, topk, glu, sglu, moeDown, pleGate, pleAdd; } ps;
    struct {
        Pipe embed, rows, score, dot, hcAct, hcMix, conv, ring, gdn, gnorm, glu, sort, xglu, xdown, moeSum;
    } pf;
    struct Tiled { Pipe big, rest; };     // 128- and 32-token tiles of one matrix kernel
    struct { Tiled wide, up, proj, oproj, router, sglu, sdown; } qmm;
    Pipe pRms, pMtpSum, pCopy;

    Cmd ahead;                            // next fused pass, encoded in advance
    int aheadT = 0, aheadLimit = 0;       // its width, and the context length it can handle
    double napSec[kStep + 1] = {0};       // how long step() may sleep before polling

    void loadWeights();
    HcW loadHc(const std::string& prefix);
    AttnW loadAttn(const std::string& prefix);
    GdnW loadGdn(const std::string& prefix);
    MoeW loadMoe(const std::string& prefix);
    PleW loadPle(const std::string& prefix);
    void loadPipelines();
    void allocState();
    void clearState();
    struct NgramRow { const uint8_t *w, *s, *b; int fd; const uint8_t* base; };
    /// Table rows of history[first, first+T), with their reads queued.
    void ngramRows(const PleW& pw, int first, int T, NgramRow* out) const;
    void hostInputs(int T);
    void chunkInputs(int slot, int first, int T);
    template <class Fn> void statePieces(int at, Fn f) const;
    void encodeState(Cmd& c, MBuf blob, int at, bool save);
    enum Mul { kProj, kHead, kDown, kOut, kGdnProj };
    void encodeMul(Cmd& c, Mul kind, const QMat& w, MBuf x, MBuf y, int T, int rows, MBuf ring = {}, MBuf conv = {}, Arg at = 0);
    /// Whether a context of n tokens has more key blocks than attention may use.
    static bool needsSparse(int n) { return n / 4 > 512; }
    void encodeAttn(Cmd& c, int li, int T, Arg at, int limit);
    void encodeHC(Cmd& c, const HcW& h, int T, bool write);
    void encodeLayer(Cmd& c, int li, int T, Arg at, int limit, bool write);
    /// Y[T][rows] = X[T] . W; W has M rows, X and Y are padded to 32 tokens.
    void encodeTiled(Cmd& c, const Tiled& p, MBuf w, MBuf sb, MBuf x, MBuf y, int M, int xStride, int yStride, int T);
    void encodeChunkHC(Cmd& c, const HcW& h, int T, bool write);
    void encodeChunk(Cmd& c, int li, int T, int at, bool write);
    void encodeMtp(Cmd& c, MBuf hidden, int T, int at, bool logits);
    void flushMtp(int next);
    void embedding(int id, float* out) const;
    void encodeStep(Cmd& c, int T, int limit, bool allLogits);
    void setPassArgs(int T, bool keepStates);
};
