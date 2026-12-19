#include "engine/session_cache.h"
#include <algorithm>
#include <cmath>

/// Length of the common prefix. The placeholders of all pictures are the same
/// token, so it ends before the first picture that is another one.
static int common(const Sequence& seq, const std::vector<int>& prompt, const std::vector<ImageSpan>& images) {
    const std::vector<int>& a = seq.history;
    const int n = int(std::mismatch(a.begin(), a.begin() + std::min(a.size(), prompt.size()), prompt.begin()).first - a.begin());
    for (size_t i = 0;; i++) {
        const int old = i < seq.pictures.size() ? seq.pictures[i].at : n, at = i < images.size() ? images[i].at : n;
        if (std::min(old, at) >= n) return n;
        if (old != at || seq.pictures[i].id != *images[i].image) return std::min(old, at);
    }
}

SessionCache::~SessionCache() {
    for (auto& s : sessions) {
        m.detach(&s->seq);
        s->seq.release();
    }
    for (auto& b : blobs) Metal::get().release(*b);
}

SessionCache::Start SessionCache::start(const std::vector<int>& prompt, std::vector<int> marks, const std::function<bool(int, int)>& progress,
                                        const std::vector<ImageSpan>& images) {
    const int N = (int)prompt.size();
    check(N > 0 && N <= m.maxContext(), "prompt too long");
    // At least the last token must run to produce logits.
    Session* best = nullptr;
    int from = 0;
    for (auto& s : sessions) {
        const int shared = common(s->seq, prompt, images), limit = std::min(shared, N - 1);
        int at = s.get() == live && m.position() <= limit ? m.position() : 0;
        for (auto& sn : s->snaps) if (sn.pos <= limit) at = std::max(at, sn.pos);
        if (at > from || (at && at == from && s->used > best->used)) { best = s.get(); from = at; }
    }
    // Continuing in place drops everything after `from`. If that would lose
    // much of another conversation, branch off a copy instead.
    Session* s = best;
    if (!s || (from < s->prompt - 1 && s->size() - from > 1024 && s->seq.cap + N <= m.maxContext() + limits.spareTokens)) {
        sessions.emplace_back(new Session);
        s = sessions.back().get();
    }
    s->used = ++clock;
    if (best) best->used = clock;
    makeRoom(s, best, N);

    if (!(s == live && from == m.position())) {
        // Hold on to the state we resume from: saving the live one may
        // push its snapshot out.
        Blob resume;
        if (from) for (auto& sn : best->snaps) if (sn.pos == from) resume = sn.blob;
        check(!from || resume, "missing snapshot");
        if (live && live != s) saveLive();
        m.attach(&s->seq);
        live = s;
        if (s != best && from) {   // branch
            m.ensure(N + 64);
            s->seq.copyPrefix(best->seq, from);
            for (auto& sn : best->snaps) if (sn.pos < from) s->snaps.push_back(sn);
        }
        if (from) m.restore(*resume, from);
        else m.reset();
        while (s->snaps.size() && s->snaps.back().pos >= from) s->snaps.pop_back();
        if (from) s->snaps.push_back({from, resume});
    }
    s->prompt = N;

    PrefillHooks h;
    marks.push_back(N - 1);   // where the next turn will pick up
    for (int k : marks) if (k > from && k < N) h.marks.push_back(k);
    h.snapshot = [&](int at) -> MBuf {
        const int last = s->snaps.empty() ? 0 : s->snaps.back().pos;
        const bool wanted = std::count(h.marks.begin(), h.marks.end(), at);
        if (at >= N || at == last || (!wanted && at - last < 16384)) return {};
        Blob b = blob(s);
        if (!b) return {};
        s->snaps.push_back({at, b});
        return *b;
    };
    if (progress) h.progress = [&](int at) { return progress(at - from, N - from); };
    if (progress) progress(0, N - from);
    Start r;
    r.reused = from;
    r.ok = m.prefill(prompt.data() + from, N - from, &h, images);
    while (s->snaps.size() && s->snaps.back().pos > m.position()) s->snaps.pop_back();
    if (!r.ok) s->prompt = m.position();
    return r;
}

void SessionCache::dropLive() {
    Session* s = live;
    live = nullptr;
    if (!s) return;
    m.detach(&s->seq);
    s->seq.release();
    sessions.erase(std::find_if(sessions.begin(), sessions.end(), [&](auto& x) { return x.get() == s; }));
}

void SessionCache::saveLive() {
    const int last = live->snaps.empty() ? 0 : live->snaps.back().pos;
    if (m.position() - last < 64) return;
    if (Blob b = blob(live)) {
        m.save(*b);
        live->snaps.push_back({m.position(), b});
    }
}

void SessionCache::makeRoom(Session* s, Session* keep, int N) {
    for (;;) {
        size_t total = std::max(N, s->seq.cap);
        Session* old = nullptr;
        for (auto& x : sessions) {
            if (x.get() == s) continue;
            total += x->seq.cap;
            if (x.get() != keep && (!old || x->used < old->used)) old = x.get();
        }
        if (!old || (total <= (size_t)m.maxContext() + limits.spareTokens && (int)sessions.size() <= limits.sessions)) return;
        if (old == live) live = nullptr;
        m.detach(&old->seq);
        old->seq.release();
        sessions.erase(std::find_if(sessions.begin(), sessions.end(), [&](auto& x) { return x.get() == old; }));
    }
}

size_t SessionCache::maxSnapshots() const {
    return std::min((size_t)limits.snapshots, std::max((size_t)4, limits.snapshotBytes / m.snapBytes()));
}

SessionCache::Blob SessionCache::blob(Session* cur) {
    for (;;) {
        for (auto& b : blobs) if (b.use_count() == 1) return b;
        if (blobs.size() < maxSnapshots()) {
            blobs.push_back(std::make_shared<MBuf>(Metal::get().allocNow(m.snapBytes())));
            return blobs.back();
        }
        // Losing a snapshot costs a later request the tokens since the one
        // before it. Idle sessions count less, the newest of the current
        // session is never dropped.
        Session* from = nullptr;
        size_t which = 0;
        double least = 1e300;
        for (auto& x : sessions) {
            int rank = 0;
            for (auto& y : sessions) rank += y->used > x->used;
            for (size_t i = 0; i < x->snaps.size(); i++) {
                if (x.get() == cur && i + 1 == x->snaps.size()) continue;
                const double cost = (x->snaps[i].pos - (i ? x->snaps[i - 1].pos : 0)) * pow(0.25, rank);
                if (cost < least) { least = cost; from = x.get(); which = i; }
            }
        }
        if (!from) return nullptr;
        from->snaps.erase(from->snaps.begin() + which);
    }
}
