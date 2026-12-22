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
    while (sessions.size()) remove(sessions.back().get());
    m.use(0);
    for (auto& b : blobs) Metal::get().release(*b);
}

void SessionCache::unload(Session* s) {
    if (s->lane < 0) return;
    const int was = m.lane();
    m.use(s->lane);
    m.detach(&s->seq);
    m.use(was);
    live[s->lane] = nullptr;
    s->lane = -1;
}

void SessionCache::remove(Session* s) {
    unload(s);
    s->seq.release();
    sessions.erase(std::find_if(sessions.begin(), sessions.end(), [&](auto& x) { return x.get() == s; }));
}

int SessionCache::resumable(const Session& s, int limit) const {
    int at = s.lane >= 0 && !s.busy && s.size() <= limit ? s.size() : 0;
    for (auto& sn : s.snaps) if (sn.pos <= limit) at = std::max(at, sn.pos);
    return at;
}

SessionCache::Match SessionCache::match(const std::vector<int>& prompt, const std::vector<ImageSpan>& images) const {
    const int N = (int)prompt.size();
    Match r;
    for (auto& s : sessions) {
        // At least the last token must run to produce logits.
        const int at = resumable(*s, std::min(common(s->seq, prompt, images), N - 1));
        if (at > r.from || (at && at == r.from && s->used > r.best->used)) { r.best = s.get(); r.from = at; }
    }
    // Continuing in place drops everything after `from`. If that would lose
    // much of another conversation, or one that is under way, branch off a copy instead.
    if (const Session* s = r.best)
        r.copy = s->busy || (r.from < s->prompt - 1 && s->size() - r.from > 1024 && s->seq.cap + N <= m.maxContext() + limits.spareTokens);
    return r;
}

SessionCache::Entry SessionCache::entry(const std::vector<int>& prompt, const std::vector<ImageSpan>& images) const {
    const int last = (int)prompt.size() - 1;
    const Match to = match(prompt, images);
    size_t room = prompt.size();
    // The one it goes on from stays, too, or its cache is used as it is.
    if (to.best && !to.best->busy) room = to.copy ? room + to.best->seq.cap : std::max(room, (size_t)to.best->seq.cap);
    int busy = 0;
    for (auto& s : sessions) {
        if (!s->busy) continue;
        busy++;
        room += std::max((size_t)s->seq.cap, s->goal.history.size());
    }
    if (!busy) return Entry::kNow;
    if (busy >= limits.together || room > (size_t)m.maxContext() + limits.spareTokens) return Entry::kFull;
    for (auto& s : sessions) {
        if (!s->busy) continue;
        const int shared = std::min(common(s->goal, prompt, images), last);
        for (int k : s->marks) if (k <= shared && k > done(*s) && k - to.from >= 512) return Entry::kLater;
    }
    return Entry::kNow;
}

SessionCache::Use::~Use() {
    if (s) s->busy = false;
}

bool SessionCache::Use::yield() {
    if (!s || !relay.due || !relay.due()) return wanted;
    const double t0 = nowSec();
    wanted &= relay.pass();
    cache.m.use(s->lane);
    away += nowSec() - t0;
    return wanted;
}

SessionCache::Use::Room SessionCache::Use::room() const {
    if (!relay.writers) return {1, Model::kStep};
    const auto [n, i] = relay.writers();
    const int all = cache.m.widest();
    return {n, std::min(Model::kStep, all * (i + 1) / n - all * i / n)};
}

/// Drafts for all steps that ask for it, and gives the places that are left in the pass
/// to the drafts that are likeliest to be right: as many as give the most tokens for the time.
static void draftFor(Model& m, const std::vector<SharedStep*>& all, int total) {
    std::vector<SharedStep*> asking;
    std::vector<Drafting*> drafts;
    for (SharedStep* x : all) if (x->draft) { asking.push_back(x); drafts.push_back(x->draft); }
    const int most = all.size() > 1 ? m.widest() : Model::kStep;
    if (drafts.empty() || total >= most) return;
    m.draftAll(drafts);
    const DraftCosts c = m.costs();
    double tokens = (double)all.size(), peak = 0;
    std::vector<int> widths(asking.size());
    auto weigh = [&] {
        const double rate = tokens / (c.pass + c.many + c.draft + c.check * total + c.tile * ((total - 1) / 16));
        if (rate <= peak) return;
        peak = rate;
        for (size_t i = 0; i < asking.size(); i++) widths[i] = asking[i]->part.T;
    };
    weigh();
    while (total < most) {
        SharedStep* best = nullptr;
        auto chance = [](const SharedStep* x) { return x->draft->chance[x->part.T - 1]; };
        for (SharedStep* x : asking) if (x->part.T <= x->draft->got && x->part.T < Model::kStep && (!best || chance(x) > chance(best))) best = x;
        if (!best) break;
        tokens += chance(best);
        best->part.T++;
        total++;
        weigh();
    }
    for (size_t i = 0; i < asking.size(); i++) asking[i]->part.T = widths[i];
}

int SessionCache::Use::step(const int* ids, int T, const int* after, Drafting* draft) {
    Model& m = cache.m;
    if (draft) draft->lane = s->lane;
    if (!relay.share) {
        check(!draft, "nobody to draft with");
        m.step(ids, T, after);
        return 0;
    }
    SharedStep mine{.part = {s->lane, ids, T, after}, .draft = draft, .error = {}};
    const double t0 = nowSec();
    wanted &= relay.share(mine, [&m](const std::vector<SharedStep*>& all) {
        // Together they are too long if a request has begun to write since the first
        // of them was made. Then some drafts are left out.
        const int widest = all.size() > 1 ? m.widest() : Model::kStep, most = std::min(Model::kStep, widest / (int)all.size());
        int total = 0;
        for (const SharedStep* x : all) total += x->part.T;
        if (total > widest) {
            total = 0;
            for (SharedStep* x : all) total += x->part.T = std::min(x->part.T, most);
        }
        const double begun = nowSec();
        std::exception_ptr error;
        try {
            draftFor(m, all, total);
            std::vector<Model::Part> parts;
            int first = 0;
            for (SharedStep* x : all) {
                x->first = first;
                first += x->part.T;
                parts.push_back(x->part);
            }
            if (parts.size() > 1) m.stepAll(parts);
            else {
                m.use(parts[0].lane);
                m.step(parts[0].ids, parts[0].T, parts[0].after);
            }
        } catch (...) {
            error = std::current_exception();
        }
        for (SharedStep* x : all) {
            x->sec = nowSec() - begun;
            x->error = error;
        }
    });
    m.use(s->lane);
    away += nowSec() - t0 - mine.sec;
    if (mine.error) std::rethrow_exception(mine.error);
    ran = mine.part.T;
    return mine.first;
}

void SessionCache::Use::drop() {
    if (s) cache.remove(s);
    s = nullptr;
}

SessionCache::Start SessionCache::start(const std::vector<int>& prompt, std::vector<int> marks, const std::function<bool(int, int)>& progress,
                                        const std::vector<ImageSpan>& images, Use* use) {
    const int N = (int)prompt.size();
    check(N > 0 && N <= m.maxContext(), "prompt too long");
    const Match to = match(prompt, images);
    Session *const best = to.best, *s = best;
    const int from = to.from;
    if (!s || to.copy) {
        sessions.emplace_back(new Session);
        s = sessions.back().get();
    }
    s->used = ++clock;
    if (best) best->used = clock;
    if (use) use->s = s;
    s->busy = true;
    // Whoever has no `use` is alone.
    struct Idle { Session* s; ~Idle() { if (s) s->busy = false; } } idle{use ? nullptr : s};
    makeRoom(s, best, N);

    int lane = s->lane;
    for (int l = 0; lane < 0 && l < Model::kLanes; l++) if (!live[l] || !live[l]->busy) lane = l;
    check(lane >= 0, "too many requests at once");
    m.use(lane);
    if (s->lane < 0 || from != m.position()) {
        // Hold on to the state we resume from: saving the live one may
        // push its snapshot out.
        Blob resume;
        if (from) for (auto& sn : best->snaps) if (sn.pos == from) resume = sn.blob;
        check(!from || resume, "missing snapshot");
        if (live[lane] && live[lane] != s) {
            try {
                saveLive();
            } catch (...) {
                remove(live[lane]);   // its state may be half saved, and nobody else would notice
                throw;
            }
            live[lane]->lane = -1;
        }
        m.attach(&s->seq);
        live[lane] = s;
        s->lane = lane;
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
    s->goal.cut(0);
    s->marks.clear();
    if (use) {
        s->goal.append(prompt.data(), N, images);
        s->marks = h.marks;
    }
    h.snapshot = [&](int at) -> MBuf {
        const int last = s->snaps.empty() ? 0 : s->snaps.back().pos;
        const bool wanted = std::count(h.marks.begin(), h.marks.end(), at);
        if (at >= N || at == last || (!wanted && at - last < 16384)) return {};
        Blob b = blob(s);
        if (!b) return {};
        s->snaps.push_back({at, b});
        return *b;
    };
    bool pause = false;
    // What this prompt still needs only counts if it goes on after a pause.
    h.needed = [&](const ImageId& id) {
        for (auto& x : sessions) {
            if (!x->busy || (x.get() == s && !pause)) continue;
            for (auto& p : x->goal.pictures) if (p.end() > done(*x) && p.id == id) return true;
        }
        return false;
    };
    if (progress) progress(0, N - from);
    Start r;
    r.reused = from;
    for (bool again = true; again;) {
        const int begun = m.position();
        pause = false;
        h.progress = [&](int at) {
            if (progress && !progress(at - from, N - from)) return false;
            // Not while pictures are looked at: each turn has to finish a chunk.
            pause = use && at > begun && at < N && use->relay.due && use->relay.due();
            return !pause;
        };
        r.ok = m.prefill(prompt.data() + begun, N - begun, &h, images);
        again = !r.ok && pause && use->yield();
    }
    while (s->snaps.size() && s->snaps.back().pos > m.position()) s->snaps.pop_back();
    if (!r.ok) s->prompt = m.position();
    return r;
}

void SessionCache::saveLive() {
    Session* s = live[m.lane()];
    const int last = s->snaps.empty() ? 0 : s->snaps.back().pos;
    if (m.position() - last < 64) return;
    if (Blob b = blob(s)) {
        m.save(*b);
        s->snaps.push_back({m.position(), b});
    }
}

void SessionCache::makeRoom(Session* s, Session* keep, int N) {
    for (;;) {
        size_t total = std::max(N, s->seq.cap);
        Session* old = nullptr;
        for (auto& x : sessions) {
            if (x.get() == s) continue;
            total += x->seq.cap;
            if (x.get() != keep && !x->busy && (!old || x->used < old->used)) old = x.get();
        }
        if (!old || (total <= (size_t)m.maxContext() + limits.spareTokens && (int)sessions.size() <= limits.sessions)) return;
        remove(old);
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
