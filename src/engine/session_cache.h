#pragma once
#include "model/model.h"
#include <functional>
#include <memory>
#include <vector>

/// Keeps recent conversations in memory so that a request only has to process
/// the tokens the model has not seen yet.
///
/// A session is one token sequence with its KV cache. The KV cache can be cut
/// back to any position for free; the recurrent layers cannot, so their state
/// is snapshotted at useful positions and a request resumes from the last
/// snapshot (or the live state) inside the prefix it shares with a session.
class SessionCache {
public:
    struct Limits {
        int snapshots = 12;        // at most, 67 MB each for Qwen4, 124 MB for Muse Glimmer
        size_t snapshotBytes = (size_t)900 << 20;   // fewer if they are large, but at least 4
        int spareTokens = 65536;   // cache for other sessions next to one full context
        int sessions = 8;
    };
    struct Start {
        int reused = 0;            // prompt tokens that were already cached
        bool ok = false;           // false if the progress callback stopped it
    };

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
    /// stays cached. It is also called after each picture that is new.
    Start start(const std::vector<int>& prompt, std::vector<int> marks, const std::function<bool(int, int)>& progress = {},
                const std::vector<ImageSpan>& images = {});

    /// Forgets the live session, after an error left it in an unknown state.
    void dropLive();

    size_t size() const { return sessions.size(); }

private:
    typedef std::shared_ptr<MBuf> Blob;
    struct Snap { int pos; Blob blob; };
    struct Session {
        Sequence seq;
        std::vector<Snap> snaps;   // ascending positions
        int prompt = 0;            // length of the last prompt
        uint64_t used = 0;         // clock of the last request
        int size() const { return (int)seq.history.size(); }
    };

    Model& m;
    const Limits limits;
    std::vector<std::unique_ptr<Session>> sessions;
    Session* live = nullptr;       // the one attached to the model
    std::vector<Blob> blobs;
    uint64_t clock = 0;

    /// The live state is about to be replaced: keep it if it is worth it.
    void saveLive();
    /// Frees the caches of the longest unused sessions until `s` fits at N tokens.
    void makeRoom(Session* s, Session* keep, int N);
    /// A state buffer nobody uses, made by dropping the least useful snapshot
    /// once the budget is spent.
    Blob blob(Session* cur);
    size_t maxSnapshots() const;
};
