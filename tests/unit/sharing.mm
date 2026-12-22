// Several requests that share a model: the queue, the session cache and the
// generation loop together, with a model that is only a hash of its history. A
// state that is mixed up or restored at the wrong place changes every later token.
#include "engine/generate.h"
#include "expect.h"
#include "model/picture_cache.h"
#include "server/turn_queue.h"
#include <cstring>
#include <future>
#include <random>
#include <thread>
#include <unistd.h>

typedef std::vector<int> Ids;
static constexpr int kVocab = 1024, kEnd = 1000, kBroken = 1001;

class FakeModel final : public Model {
public:
    static constexpr int kChunk = 128;
    long restored = 0, sharedPasses = 0;
    std::atomic<int> inside{0}, clashes{0};
    long passes = 0, breakAt = 0;   // which pass fails
    PictureCache pictures;
    int looks = 0;                  // pictures that went through the vision tower
    bool breakSave = false, breakLane = false, breakDrafts = false;   // the next one fails
    static inline bool blocks = false;   // drafts like a draft model, for several lanes at once
    long sharedDrafts = 0;
    bool entered[kLanes] = {};

    FakeModel() { nVocab = kVocab; maxSeq = 20000; out.resize(kStep * kVocab); }
    static uint64_t add(uint64_t h, int id) { return (h ^ (uint64_t)(id + 1)) * 0x9E3779B97F4A7C15u ^ h >> 29; }
    static int next(uint64_t h) { return int(h >> 40) % kEnd; }

    void load(const std::string&, const ModelOptions&) override {}
    void sleep() override {}
    void wake() override {}
    void enterLane() override {
        if (std::exchange(breakLane, false)) die("no memory");
        entered[on] = true;
    }
    void reset() override { pos = 0; h[on] = 0; seq->cut(0); }
    void attach(Sequence* to) override { if (seq != to) { seq = to; pos = 0; h[on] = 0xBAD; } }
    void ensure(int tokens) override { seq->cap = std::max(seq->cap, tokens); }
    size_t snapBytes() const override { return 16; }
    void save(MBuf blob) override {
        Inside in(*this);
        if (std::exchange(breakSave, false)) { h[on] = 0xBAD; die("save failed"); }
        write(blob, h[on], pos);
    }
    void restore(MBuf blob, int at) override {
        Inside in(*this);
        uint64_t s[2];
        memcpy(s, blob.host(), 16);
        EXPECT_EQ((int)s[1], at);
        h[on] = s[0];
        pos = at;
        seq->cut(at);
        restored++;
    }
    bool prefill(const int* ids, int n, const PrefillHooks* hooks, const std::vector<ImageSpan>& images) override {
        Inside in(*this);
        const int end = pos + n;
        for (const ImageSpan& i : images) {
            if (i.end() <= pos || i.at >= end || pictures.has(*i.image)) continue;
            pictures.put(*i.image, Metal::get().allocNow(16), (size_t)50 << 20);   // as if it was that large
            looks++;
        }
        ensure(end);
        seq->cut(pos);
        seq->append(ids, n, images);
        for (bool ok = true; pos < end && ok;) {
            const int e = std::min(pos + kChunk, end);
            for (const ImageSpan& i : images) if (i.at < e && i.end() > pos) pictures.get(*i.image);   // throws if it is gone
            while (pos < e) {
                check(seq->history[pos] != kBroken, "broken");
                h[on] = add(h[on], seq->history[pos++]);
                if (const MBuf b = std::count(hooks->marks.begin(), hooks->marks.end(), pos) || pos == e ? hooks->snapshot(pos) : MBuf(); b.valid()) write(b, h[on], pos);
            }
            usleep(300);
            ok = hooks->progress(pos);
        }
        seq->cut(pos);
        pictures.trim(hooks->needed);
        std::fill(out.begin(), out.end(), 0.f);   // replies that were not read are gone
        show(0, h[on]);
        return pos == end;
    }
    void step(const int* ids, int T, const int*) override { pass({{on, ids, T, nullptr}}); }
    void stepAll(const std::vector<Part>& parts) override { sharedPasses++; pass(parts); }
    void commit(int n, const int*) override { h[on] = after[on][n - 1]; pos += n; seq->cut(pos); }
    int draft(int id, int* to, int k, const Dice&, int, int*, double*) override {
        Inside in(*this);
        guess(h[on], id, to, k);
        return k;
    }
    void draftAll(const std::vector<Drafting*>& all) override {
        Inside in(*this);
        check(blocks && all.size() <= (size_t)kLanes, "should not draft together");
        sharedDrafts += all.size() > 1;
        if (all.size() > 1 && std::exchange(breakDrafts, false)) die("drafts failed");
        for (Drafting* d : all) {
            d->got = std::min(d->most, all.size() == 1 ? 7 : all.size() == 2 ? 3 : 1);
            guess(h[d->lane], d->next, d->out, d->got);
            for (int i = 0; i < d->got; i++) d->chance[i] = 0.9 - i * 0.1;
        }
    }
    DraftCosts costs() const override { return {10, 1, 0.1, 1, blocks ? 0 : 0.1, 5}; }
    float* logits(int t) const override { return const_cast<float*>(&out[(size_t)t * kVocab]); }
    void profile(int, int) override {}

private:
    struct Inside {
        FakeModel& m;
        explicit Inside(FakeModel& m) : m(m) { if (m.inside++) m.clashes++; }
        ~Inside() { m.inside--; }
    };
    uint64_t h[kLanes] = {}, after[kLanes][kStep];
    static void guess(uint64_t g, int id, int* to, int k) {   // the third one is wrong
        for (int i = 0; i < k; i++) { g = add(g, id); id = to[i] = i == 2 ? 7 : next(g); }
    }
    void pass(const std::vector<Part>& parts) {
        Inside in(*this);
        const int was = on;
        int row = 0;
        for (const Part& p : parts) {
            use(p.lane);
            ensure(pos + p.T);
            seq->cut(pos);
            seq->append(p.ids, p.T);
            for (int t = 0; t < p.T; t++) show(row++, after[on][t] = add(t ? after[on][t - 1] : h[on], p.ids[t]));
        }
        check(row <= kStep, "too many tokens for a shared pass");
        if (breakAt && ++passes == breakAt) die("pass failed");
        use(was);
        usleep(100);
    }
    std::vector<float> out;
    static void write(MBuf b, uint64_t h, int at) { const uint64_t s[2] = {h, (uint64_t)at}; memcpy(b.host(), s, 16); }
    void show(int t, uint64_t g) {
        std::fill_n(&out[(size_t)t * kVocab], kVocab, 0.f);
        out[(size_t)t * kVocab + next(g)] = 9;
    }
};

class FakeFormat final : public ChatFormat {
public:
    explicit FakeFormat(const Tokenizer& t) : ChatFormat(t) {}
    Prompt render(std::vector<ChatMsg>, const std::string&, const Json*) const override { return {}; }
    std::unique_ptr<ReplyParser> parser(const std::string&, const Json*) const override { return nullptr; }
    bool ends(int token) const override { return token == kEnd; }
    const ImageStyle& pictures() const override { return kQwen4Images; }
    int placeholder() const override { return 0; }
};

/// The reply to a prompt when nothing else happens.
static Ids expected(const Ids& prompt, int n) {
    uint64_t h = 0;
    for (int id : prompt) h = FakeModel::add(h, id);
    Ids r;
    while ((int)r.size() < n) { r.push_back(FakeModel::next(h)); h = FakeModel::add(h, r.back()); }
    return r;
}

struct Bench {
    const Tokenizer tokenizer;
    const FakeFormat format{tokenizer};
    FakeModel model;
    SessionCache cache{model, {.spareTokens = 10000}};
    TurnQueue turns{0.002};
    std::atomic<int> ended{0}, writing{0}, entries{0};
    std::atomic<bool> linger{false};   // replies take long until another request asks to enter
    size_t room = 0;   // the most that the caches had

    struct Result { GenResult g; std::string error; int place = -1; };

    Result ask(const Ids& ids, const Ids& marks, int n, int leaveAfter = -1, const std::vector<ImageSpan>& images = {}) {
        Prompt prompt;
        prompt.ids = ids;
        prompt.marks = marks;
        prompt.images = images;
        TurnQueue::Place place;
        place.entry = [&] {
            entries++;
            const auto e = cache.entry(prompt.ids, prompt.images);
            return e == SessionCache::Entry::kNow ? TurnQueue::Entry::kNow : e == SessionCache::Entry::kLater ? TurnQueue::Entry::kLater : TurnQueue::Entry::kFull;
        };
        GenParams gp;
        gp.sampling.greedy = true;
        gp.maxNew = n;
        int tokens = 0;
        GenHooks on;
        on.token = [&](int, const std::string&) {
            writing += !tokens;
            room = std::max(room, cache.room());
            if (linger && !entries) usleep(2000);
            return ++tokens != leaveAfter;
        };
        on.relay.due = [&] { return turns.due(place); };
        on.relay.pass = [&] { return turns.pass(place, [] { return true; }); };
        on.relay.writers = [&] { const auto w = turns.writers(place); return std::pair(w.count, w.index); };
        on.relay.share = [&](SharedStep& step, const auto& run) { return turns.share(place, step, run, [] { return true; }); };
        Result r;
        turns.enter(place, [] { return true; });
        try {
            r.g = generate(model, cache, tokenizer, format, prompt, gp, on);
        } catch (const std::exception& e) {
            r.error = e.what();
        }
        r.place = ended++;
        turns.leave(place);
        return r;
    }
};

static std::mt19937 rng(1);
static Ids text(int n) {
    Ids t(n);
    for (int& x : t) x = std::uniform_int_distribution<int>(0, kEnd - 1)(rng);
    return t;
}
static Ids join(Ids a, const Ids& b) { a.insert(a.end(), b.begin(), b.end()); return a; }

/// A short question does not wait for a long prompt that came first.
static void shortOneFirst() {
    Bench b;
    const Ids longer = text(15000), shorter = text(200);
    Bench::Result r[2];
    std::thread first([&] { r[0] = b.ask(longer, {}, 300); });
    usleep(5000);
    std::thread second([&] { r[1] = b.ask(shorter, {}, 40); });
    first.join();
    second.join();
    EXPECT_EQ(r[1].place, 0);
    EXPECT_EQ(r[0].g.ids == expected(longer, 300), true);
    EXPECT_EQ(r[1].g.ids == expected(shorter, 40), true);
    EXPECT_EQ(b.model.restored, 0);   // each has a lane of its own
    // The turns of others do not count as its own time.
    EXPECT_EQ(r[1].g.prefillSec + r[1].g.decodeSec < r[0].g.prefillSec + r[0].g.decodeSec, true);
    // And the next turn of the conversation finds all of it.
    const Ids next = join(join(longer, r[0].g.ids), text(10));
    EXPECT_EQ(b.ask(next, {}, 5).g.cached >= 14999, true);
}

/// What several agents have in common is only read once.
static void sameInstructions() {
    Bench b;
    const Ids system = text(4000);
    std::vector<Bench::Result> r(4);
    std::vector<Ids> prompts;
    std::vector<std::thread> t;
    for (int i = 0; i < 4; i++) prompts.push_back(join(system, text(300)));
    for (int i = 0; i < 4; i++) t.emplace_back([&, i] { r[i] = b.ask(prompts[i], {4000}, 100); });
    for (auto& x : t) x.join();
    int cached = 0;
    for (int i = 0; i < 4; i++) {
        EXPECT_EQ(r[i].g.ids == expected(prompts[i], 100), true);
        cached += r[i].g.cached == 4000;
    }
    EXPECT_EQ(cached, 3);
    EXPECT_EQ(b.model.sharedPasses > 20, true);
    EXPECT_EQ(b.model.sharedDrafts > 0, FakeModel::blocks);
    EXPECT_EQ(b.cache.size(), 4u);
}

/// Many at once: conversations that go on, share a beginning, are too long to
/// all fit, are left by the client or fail. None may disturb another.
static void crowd() {
    Bench b;
    const Ids system = text(1500);
    std::vector<std::thread> t;
    std::atomic<int> wrong{0}, answered{0}, failed{0};
    for (unsigned i = 0; i < 10; i++) {
        t.emplace_back([&, i] {
            std::mt19937 own(i + 5);
            auto random = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(own); };
            Ids talk = i % 3 ? system : Ids();
            for (int turn = 0; turn < 6; turn++) {
                for (int k = random(1, i == 9 ? 6000 : 900); k > 0; k--) talk.push_back(random(0, kEnd - 1));
                const int kind = random(0, 7), n = random(1, 80);
                Ids ids = talk;
                if (kind == 0) ids.insert(ids.end() - 1, kBroken);
                const auto r = b.ask(ids, {std::min(1500, (int)ids.size() - 1)}, n, kind == 1 ? random(1, n) : -1);
                if (kind == 0) { failed += r.error == "broken"; continue; }
                const Ids want = expected(ids, (int)r.g.ids.size());
                wrong += r.error.size() || r.g.ids != want || (kind != 1 && (int)want.size() != n);
                answered++;
                talk.insert(talk.end(), want.begin(), want.end());
            }
        });
    }
    for (auto& x : t) x.join();
    EXPECT_EQ(wrong.load(), 0);
    EXPECT_EQ(answered + failed, 60);
    EXPECT_EQ(failed > 0, true);
    EXPECT_EQ(b.model.clashes.load(), 0);
    EXPECT_EQ(b.cache.size() <= 8, true);
    TurnQueue::Place p;
    EXPECT_EQ(b.turns.enterAlone(p), true);   // nobody was left behind
    b.turns.leave(p);
}

/// A pass that fails ends the requests in it, and nothing else.
static void failure() {
    Bench b;
    b.model.breakAt = 30;
    std::vector<Bench::Result> r(4);
    std::vector<Ids> prompts;
    std::vector<std::thread> t;
    for (int i = 0; i < 4; i++) prompts.push_back(text(300));
    for (int i = 0; i < 4; i++) t.emplace_back([&, i] { r[i] = b.ask(prompts[i], {}, 200); });
    for (auto& x : t) x.join();
    int failed = 0;
    for (int i = 0; i < 4; i++) {
        failed += r[i].error == "pass failed";
        if (r[i].error.empty()) EXPECT_EQ(r[i].g.ids == expected(prompts[i], 200), true);
    }
    EXPECT_EQ(failed > 0, true);
    EXPECT_EQ(b.ask(prompts[0], {}, 50).g.ids == expected(prompts[0], 50), true);
}

/// So do drafts that fail for several requests.
static void failedDrafts() {
    Bench b;
    b.model.breakDrafts = true;
    const Ids prompts[2] = {text(300), text(300)};
    Bench::Result r[2];
    std::vector<std::thread> t;
    for (int i = 0; i < 2; i++) t.emplace_back([&, i] { r[i] = b.ask(prompts[i], {}, 300); });
    for (auto& x : t) x.join();
    for (int i = 0; i < 2; i++) EXPECT_EQ(r[i].error, "drafts failed");
    EXPECT_EQ(b.ask(prompts[0], {}, 50).g.ids == expected(prompts[0], 50), true);
}

/// Pictures that a prompt still needs stay while others have their turns, also if they
/// are too many together. Afterwards only as many as fit are kept.
static void picturesStay() {
    Bench b;
    std::vector<ImageSpan> images[2];
    std::vector<ImageId> all;
    for (int i = 0; i < 6; i++) {
        auto image = std::make_shared<Image>();
        image->rows = image->cols = 30;
        image->hash = std::to_string(i);
        images[i / 3].push_back({500 + i % 3 * 1200, image});
        all.push_back(*image);
    }
    const Ids prompts[2] = {text(4500), text(4500)};
    Bench::Result r[2];
    std::vector<std::thread> t;
    for (int i = 0; i < 2; i++) t.emplace_back([&, i] { r[i] = b.ask(prompts[i], {}, 20, -1, images[i]); });
    for (auto& x : t) x.join();
    for (int i = 0; i < 2; i++) EXPECT_EQ(r[i].g.ids == expected(prompts[i], 20), true);
    EXPECT_EQ(b.model.looks, 6);
    EXPECT_EQ(std::count_if(all.begin(), all.end(), [&](auto& id) { return b.model.pictures.has(id); }), 2);
}

/// A conversation whose state got lost while it was saved is read again.
static void failedSave() {
    Bench b;
    const Ids first = text(300);
    const Ids next = join(join(first, b.ask(first, {}, 100).g.ids), text(10));
    b.model.breakSave = true;
    EXPECT_EQ(b.ask(text(300), {}, 10).error, "save failed");
    EXPECT_EQ(b.ask(next, {}, 50).g.ids == expected(next, 50), true);
}

/// Without memory for a lane, the model stays where it was.
static void failedLane() {
    FakeModel m;
    m.breakLane = true;
    EXPECT_THROWS(m.use(1));
    EXPECT_EQ(m.lane(), 0);
    EXPECT_EQ(m.entered[1], false);
    m.use(1);
    EXPECT_EQ(m.lane() == 1 && m.entered[1], true);
}

/// A request that branches off a long, idle conversation waits if both do not fit
/// next to the ones under way.
static void limit() {
    Bench b;   // 30,000 tokens
    const Ids system = text(1000), main = join(system, text(13000));
    const Ids next = join(join(main, b.ask(main, {1000}, 10).g.ids), text(10));
    b.writing = 0;
    b.linger = true;
    const Ids branch = join(system, text(3500));
    Ids others[3];
    for (Ids& o : others) o = text(4900);
    std::vector<std::thread> t;
    for (const Ids& o : others) t.emplace_back([&] { EXPECT_EQ(b.ask(o, {}, 300).g.ids == expected(o, 300), true); });
    while (b.writing < 3) usleep(100);
    b.entries = 0;
    const auto r = b.ask(branch, {1000}, 20);
    for (auto& x : t) x.join();
    EXPECT_EQ(r.g.ids == expected(branch, 20), true);
    EXPECT_EQ(r.g.cached, 1000);
    EXPECT_EQ(b.room < 31000, true);   // replies may grow a little beyond it
    EXPECT_EQ(b.ask(next, {}, 5).g.cached >= 13999, true);   // and the long one is still there
}

/// Whether a request that waits is asked if anyone still wants its reply, while the
/// shared passes of another one bring a change every few milliseconds.
static bool askedWhileOthersWrite() {
    TurnQueue q;
    TurnQueue::Place writer;
    q.enter(writer, [] { return true; });
    std::atomic<bool> left{false};
    std::thread waiting([&] {
        TurnQueue::Place p;
        p.entry = [] { return TurnQueue::Entry::kFull; };
        if (q.enter(p, [] { return false; })) q.leave(p);
        else left = true;
    });
    for (const double t0 = nowSec(); !left && nowSec() - t0 < 4;) {
        q.writers(writer);
        SharedStep step{.part = {}, .error = {}};
        q.share(writer, step, [](const auto&) { usleep(5000); }, [] { return true; });
    }
    const bool ok = left;
    q.leave(writer);
    waiting.join();
    return ok;
}

int main() {
    Metal::get().dev = MTLCreateSystemDefaultDevice();   // only for its memory
    auto asked = std::async(std::launch::async, askedWhileOthersWrite);   // takes two seconds
    for (bool blocks : {false, true}) {
        FakeModel::blocks = blocks;
        shortOneFirst();
        sameInstructions();
        crowd();
        failure();
    }
    failedDrafts();
    FakeModel::blocks = false;
    picturesStay();
    failedSave();
    failedLane();
    limit();
    EXPECT_EQ(asked.get(), true);
    return finish("sharing");
}
