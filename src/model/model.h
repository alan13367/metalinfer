#pragma once
#include "base/json.h"
#include "base/sampling.h"
#include "model/sequence.h"
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

/// Optional hooks into a long prefill.
struct PrefillHooks {
    std::vector<int> marks;                  // absolute positions worth a snapshot
    std::function<MBuf(int pos)> snapshot;   // called at marks and after chunks: where to save the state, or nothing
    std::function<bool(int pos)> progress;   // tokens done so far, also after each picture; false stops after the running chunk
    std::function<bool(const ImageId&)> needed;   // asked at the end: whether a prompt that is not read yet has this picture
};

struct ModelOptions {
    int maxContext = 262144;
    bool speculate = true;   // keep the draft head or draft model ready, if there is one
    std::string draft;       // directory of a separate draft model; empty: none
    bool weights = true;     // false: leave them on disk until wake()
    bool ane = false;        // let the Neural Engine help with prefill
};

/// What a pass and its drafts cost, in milliseconds on an M4 Max. Only their
/// proportions matter.
struct DraftCosts {
    double pass;    // checking one token
    double many;    // checking more than one, in addition
    double check;   // and for every draft among them
    double draft;   // drafting at all
    double token;   // and for every drafted token
    int depth;      // most tokens worth drafting at once
    double tile = 0;   // and for every 16 tokens after the first 16
};

/// What Model::draftAll does for one lane; see Model::draft for the arguments.
struct Drafting {
    int lane = 0, next = 0, most = 0;
    const Dice* dice = nullptr;
    int place = 0;
    int* out = nullptr;
    int* after = nullptr;
    double* chance = nullptr;
    int got = 0;   // how many it wrote
};

/// A network and its live state: a position in one attached sequence. Each
/// family of models is a subclass, and loadModel() in cli/session.h picks it.
///
/// Tokens enter through prefill(), or through step() and commit(), a few at a
/// time with the option to take the last ones back.
///
/// It has a live state for each of a few lanes, so that several sequences can
/// share a pass. use() picks the lane that everything else is about.
class Model {
public:
    static constexpr int kStep = 8;       // tokens per step()
    static constexpr int kLanes = 4;

    Model() = default;
    virtual ~Model() = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    virtual void load(const std::string& dir, const ModelOptions& options) = 0;

    /// Frees the weights and keeps every sequence. Nothing but wake() and
    /// destruction may follow while they are gone.
    virtual void sleep() = 0;
    /// Reads the weights again if they are gone.
    virtual void wake() = 0;
    bool awake() const { return weightsIn; }
    /// Whether the Neural Engine helps with prefill by now: it needs a few
    /// seconds more than the weights.
    virtual bool shared() const { return false; }

    /// Number of logits, a multiple of 64.
    int vocab() const { return nVocab; }
    /// Whether the checkpoint can see pictures.
    virtual bool sees() const { return false; }
    int maxContext() const { return maxSeq; }
    /// Number of tokens processed in the attached sequence.
    int position() const { return pos; }
    const std::vector<int>& history() const { return seq->history; }

    /// Goes on with another lane. The first use of one takes memory for its state.
    void use(int lane) {
        if (lane == on) return;
        check(lane >= 0 && lane < kLanes, "no such lane");
        const int was = on;
        change(lane);
        try {
            enterLane();
        } catch (...) {   // no memory
            change(was);
            enterLane();
            throw;
        }
    }
    int lane() const { return on; }

    /// Empties the attached sequence.
    virtual void reset() = 0;
    /// Switches to another sequence. The live state is undefined until
    /// restore() or reset().
    virtual void attach(Sequence* to) = 0;
    Sequence* attached() { return seq; }
    /// Falls back to the built-in sequence, emptied, if `q` is attached.
    void detach(Sequence* q);
    /// Makes room for `tokens` positions in the attached sequence.
    virtual void ensure(int tokens) = 0;

    /// What cannot be rewound by position alone, as one blob of snapBytes().
    virtual size_t snapBytes() const = 0;
    virtual void save(MBuf blob) = 0;
    virtual void restore(MBuf blob, int at) = 0;

    /// Appends n tokens. Afterwards logits() holds the last token's logits.
    /// False if a hook stopped it; position() then says how far it got. `images`
    /// are those of the whole sequence, whose placeholders are among the ids.
    virtual bool prefill(const int* ids, int n, const PrefillHooks* hooks = nullptr, const std::vector<ImageSpan>& images = {}) = 0;
    /// Whether the tokens of a pass may form a tree, so that a place can have
    /// more than one draft.
    virtual bool branches() const { return false; }
    /// Appends T <= kStep tokens, logits for all of them. Each follows the one
    /// before it or, in a model that branches, the one with the index after[t] < t.
    /// Then commit() keeps `accepted` of them and takes the rest back: the first
    /// ones, or those with the indices in `path`, which begins with 0 and in which
    /// each follows the one before it.
    virtual void step(const int* ids, int T, const int* after = nullptr) = 0;
    virtual void commit(int accepted, const int* path = nullptr) = 0;
    /// What one lane adds to a shared pass, as in step().
    struct Part { int lane; const int* ids; int T; const int* after; };
    /// Most tokens of a pass that several lanes share.
    virtual int widest() const { return kStep; }
    /// step() for several lanes at once, with widest() tokens in total at most. The
    /// logits of all parts follow each other. Each lane then needs its commit().
    virtual void stepAll(const std::vector<Part>& parts) = 0;
    /// Proposes up to k tokens to follow `next`, the token sampled from the
    /// current logits. Returns how many were written. The reply's tokens are picked
    /// with `dice`, and the first draft is number `place`. With `after`, a model that
    /// branches may propose a tree, for a pass that begins with `next`: after[i] is the
    /// index in that pass of the token that out[i] follows. chance[i] becomes an estimate
    /// of how likely the reply gets to out[i], or stays as it is if the model has none.
    virtual int draft(int next, int* out, int k, const Dice& dice, int place, int* after = nullptr, double* chance = nullptr) = 0;
    int draft(int next, int* out, int k) { return draft(next, out, k, {.params = {.greedy = true}}, 0); }
    /// draft() for several lanes in the time of one, with fewer tokens for each. Only for
    /// models with a draft model: those whose costs() have no price per token.
    virtual void draftAll(const std::vector<Drafting*>&) { die("this model drafts for one request at a time"); }
    virtual DraftCosts costs() const = 0;
    /// Logits after the last prefill, or after token t of the last step().
    virtual float* logits(int t = 0) const = 0;

    /// Keeps macOS from reclaiming the model's memory while it is idle, for a
    /// moment; call it about twice a second. Safe from any thread.
    void keepResident() { if (weightsIn) Metal::get().holdResident(); }

    /// Prints GPU time per kernel for one pass of T tokens after ctx others.
    virtual void profile(int T, int ctx) = 0;

    /// Seconds spent since the caller last cleared them.
    struct Times { double step = 0, gpu = 0, draft = 0, host = 0; } times;

protected:
    int nVocab = 0, maxSeq = 0;
    std::atomic<bool> weightsIn{false};
    Sequence own[kLanes];       // used unless attach() picks another
    Sequence* seq = &own[0];
    int pos = 0;
    int on = 0;                 // the lane in use
    /// The lane has changed. Takes the memory that is missing, and may throw.
    virtual void enterLane() = 0;
    /// Sequence and position of any lane.
    Sequence* seqOf(int lane) const { return lane == on ? seq : places[lane].seq; }
    int posOf(int lane) const { return lane == on ? pos : places[lane].pos; }

private:
    struct Place { Sequence* seq = nullptr; int pos = 0; } places[kLanes];
    void change(int lane) {
        places[on] = {seq, pos};
        on = lane;
        seq = places[on].seq ? places[on].seq : &own[on];
        pos = places[on].pos;
    }
};
