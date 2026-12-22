#pragma once
#include "model/model.h"
#include <exception>
#include <functional>
#include <memory>
#include <vector>

/// What one request adds to a pass that several share.
struct SharedStep {
    Model::Part part;
    Drafting* draft = nullptr;  // to be done before the pass, whose tokens then follow part.ids[0]
    int first = 0;              // where its logits begin
    double sec = 0;             // what the pass took
    std::exception_ptr error;   // if it failed
};

/// Keeps recent conversations in memory so that a request only has to process
/// the tokens the model has not seen yet.
///
/// A session is one token sequence with its KV cache. The KV cache can be cut
/// back to any position for free; the recurrent layers cannot, so their state
/// is snapshotted at useful positions and a request resumes from the last
/// snapshot (or the live state) inside the prefix it shares with a session.
///
/// Several requests can be under way, each with a session and a lane of the model of
/// its own. One of them has the model at a time.
class SessionCache {
    struct Session;
    typedef std::shared_ptr<MBuf> Blob;

public:
    struct Limits {
        int snapshots = 12;        // at most, 67 MB each for Qwen4, 124 MB for Muse Glimmer
        size_t snapshotBytes = (size_t)900 << 20;   // fewer if they are large, but at least 4
        int spareTokens = 65536;   // cache for other sessions next to one full context
        int sessions = 8;
        int together = Model::kLanes;   // requests under way at once
    };
    struct Start {
        int reused = 0;            // prompt tokens that were already cached
        bool ok = false;           // false if the progress callback stopped it
    };
    /// How a request shares the model with others. Without these it does not.
    struct Relay {
        std::function<bool()> due;    // whether another one should have it now
        std::function<bool()> pass;   // lets them, and returns when it is back; false if nobody wants the reply any more
        std::function<std::pair<int, int>()> writers;   // how many write their replies, and which of them this one is
        /// Hands in a step, and returns with the model once `run` has had it. False as in pass.
        std::function<bool(SharedStep&, const std::function<void(const std::vector<SharedStep*>&)>& run)> share;
    };
    /// A request's hold on its session: until it is destroyed, others neither
    /// continue the session nor free it. Only for use by the one who has the model.
    class Use {
    public:
        Use(SessionCache& cache, Relay relay) : cache(cache), relay(std::move(relay)) {}
        ~Use();
        Use(const Use&) = delete;
        Use& operator=(const Use&) = delete;
        /// Lets another request have the model if one is due. Call it between two
        /// chunks of a prompt. False if nobody wants the reply any more.
        bool yield();
        /// How many requests share the next step, and how many tokens of it are this one's.
        struct Room { int sharers, tokens; };
        Room room() const;
        /// Model::step(), in one pass with those of other requests. Returns the index
        /// of the first logits. commit() has to follow before the next call. With `draft`
        /// T is 1, and drafts that are made for all requests at once follow in ids.
        int step(const int* ids, int T, const int* after, Drafting* draft = nullptr);
        int ran = 0;          // how many tokens of the last step were in the pass: some drafts may be left out, or added by `draft`
        bool wanted = true;   // false once nobody wants the reply any more
        /// Forgets the session, after an error left it in an unknown state.
        void drop();
        double away = 0;   // seconds that others had the model

    private:
        friend SessionCache;
        SessionCache& cache;
        const Relay relay;
        Session* s = nullptr;
    };
    enum class Entry { kNow, kLater, kFull };

    explicit SessionCache(Model& model) : SessionCache(model, Limits()) {}
    SessionCache(Model& model, const Limits& l) : m(model), limits(l) {}
    /// Frees everything; the model falls back to its own, empty sequence.
    ~SessionCache();
    SessionCache(const SessionCache&) = delete;
    SessionCache& operator=(const SessionCache&) = delete;

    /// Brings the model to the end of `prompt`, reusing what it can. `marks`
    /// are positions worth a snapshot, such as the end of the system prompt.
    /// progress(done, total) counts the tokens that were not cached. It is called
    /// with 0 first, and after that may return false to give up; what was processed
    /// stays cached. It is also called after each picture that is new. With `use`
    /// others may have the model between two chunks.
    Start start(const std::vector<int>& prompt, std::vector<int> marks, const std::function<bool(int, int)>& progress = {},
                const std::vector<ImageSpan>& images = {}, Use* use = nullptr);

    /// Whether a request for `prompt` may begin next to the ones under way: kFull if
    /// there is no room, and kLater if one of them is still reading what they have in
    /// common, as when an agent starts several others with the same instructions.
    Entry entry(const std::vector<int>& prompt, const std::vector<ImageSpan>& images) const;

    size_t size() const { return sessions.size(); }
    /// Tokens that all caches together have room for.
    size_t room() const {
        size_t n = 0;
        for (auto& s : sessions) n += s->seq.cap;
        return n;
    }

private:
    struct Snap { int pos; Blob blob; };
    struct Session {
        Sequence seq;
        std::vector<Snap> snaps;   // ascending positions
        int prompt = 0;            // length of the last prompt
        uint64_t used = 0;         // clock of the last request
        int lane = -1;             // of the model that has its live state
        bool busy = false;         // a request holds it, whose prompt and marks these are:
        Sequence goal;             // without buffers
        std::vector<int> marks;
        int size() const { return (int)seq.history.size(); }
    };

    Model& m;
    const Limits limits;
    std::vector<std::unique_ptr<Session>> sessions;
    Session* live[Model::kLanes] = {};   // whose state is in each lane
    std::vector<Blob> blobs;
    uint64_t clock = 0;

    /// How far the model got with s. In the middle of a prefill the history already
    /// has the whole prompt.
    int done(const Session& s) const { return m.attached() == &s.seq ? m.position() : s.size(); }
    /// The last position up to `limit` at which s can be continued, or 0.
    int resumable(const Session& s, int limit) const;
    /// Where a prompt goes on: after `from` tokens of `best`, if any, or of a copy.
    struct Match { Session* best = nullptr; int from = 0; bool copy = false; };
    Match match(const std::vector<int>& prompt, const std::vector<ImageSpan>& images) const;
    /// The live state in the lane in use is about to be replaced: keep it if it is worth it.
    void saveLive();
    /// Takes a session out of its lane.
    void unload(Session* s);
    /// Frees a session.
    void remove(Session* s);
    /// Frees the caches of the longest unused sessions until `s` fits at N tokens.
    void makeRoom(Session* s, Session* keep, int N);
    /// A state buffer nobody uses, made by dropping the least useful snapshot
    /// once the budget is spent.
    Blob blob(Session* cur);
    size_t maxSnapshots() const;
};
