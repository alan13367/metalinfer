// Random conversations with pictures through SessionCache: extended, cut back,
// edited and interleaved, under a tight memory budget. After every prompt the logits must
// agree with an uncached run.
//
//   build/tests/sessions <model-dir> [seed] [rounds] [ane]
#include "base/simd.h"
#include "cli/session.h"
#include "engine/session_cache.h"
#include "expect.h"
#include "picture.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>
#include <unistd.h>

typedef std::vector<int> Ids;

struct Talk {
    Ids ids;
    std::vector<ImageSpan> images;
    void show(const std::shared_ptr<const Image>& image, int pad) {
        images.push_back({(int)ids.size(), image});
        ids.insert(ids.end(), image->tokens(), pad);
    }
    /// Ends it at n tokens, or before the picture that is there.
    void cut(size_t n) {
        for (; images.size() && images.back().end() > (int)n; images.pop_back()) n = std::min(n, (size_t)images.back().at);
        ids.resize(n);
    }
};

/// Where a picture and the text after it are, as in the original's get_rope_index.
static void testPositions() {
    const auto wide = Image::open(testPicture(10, 7, 1));
    Sequence q;
    q.rotary = Metal::get().allocNow(256 * 12);
    const Ids ids(200, 7);
    const std::vector<ImageSpan> images = {{4, wide}, {76, wide}};
    q.append(ids.data(), 200, images);
    q.place(0, 200);
    auto at = [&](int t) { const int* r = (const int*)q.rotary.host() + t * 3; return fmt("%d %d %d", r[0], r[1], r[2]); };
    EXPECT_EQ(at(3), "3 3 3");
    EXPECT_EQ(at(4), "4 4 4");
    EXPECT_EQ(at(13), "4 4 13");
    EXPECT_EQ(at(14), "4 5 4");
    EXPECT_EQ(at(73), "4 10 13");
    EXPECT_EQ(at(74), "14 14 14");    // 4 plus the longer side
    EXPECT_EQ(at(76), "16 16 16");
    EXPECT_EQ(at(145), "16 22 25");
    EXPECT_EQ(at(146), "26 26 26");
    const std::string before = at(120);
    q.cut(100);   // in the middle of the second one
    q.append(ids.data(), 100, images);
    q.place(100, 200);
    EXPECT_EQ(q.pictures.size(), 2u);
    EXPECT_EQ(at(120), before);
    EXPECT_EQ(at(199), "79 79 79");
    q.release();
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: sessions <model-dir> [seed] [rounds] [ane]\n"); return 2; }
    std::mt19937 rng(argc > 2 ? atoi(argv[2]) : 1);
    const int rounds = argc > 3 ? atoi(argv[3]) : 25;
    auto random = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };
    auto text = [&](int n) { Ids t(n); for (int& x : t) x = random(0, 50000); return t; };

    const bool ane = argc > 4;   // prefill shared with the Neural Engine
    Options o;
    o.model = argv[1];
    o.context = 16384;
    const std::unique_ptr<Model> model = loadModel(o, true, ane);
    Model& m = *model;
    auto waitForAne = [&] {   // the two processors round differently
        const double t0 = nowSec();
        while (ane && !m.shared() && nowSec() - t0 < 180) { usleep(100000); m.keepResident(); }
        EXPECT_EQ(m.shared(), ane);
    };
    waitForAne();
    const int V = m.vocab();
    const TextSide ts(o);
    const bool qwen = familyOfDir(argv[1]) == Family::Qwen4;
    const int pad = m.sees() ? ts.format->placeholder() : 0;
    std::vector<std::shared_ptr<const Image>> pictures;   // pairs of the same size
    for (unsigned i = 0; i < 6; i++) 
        pictures.push_back(Image::open(testPicture(i < 2 ? 16 : i < 4 ? 24 : 9, i < 2 ? 12 : i < 4 ? 30 : 9, i), Image::kAuto, ts.format->pictures()));
    testPositions();
    auto logits = [&] { return std::vector<float>(m.logits(), m.logits() + V); };
    auto maxDiff = [&](const std::vector<float>& a, const std::vector<float>& b) {
        double d = 0;
        for (int i = 0; i < V; i++) d = std::isfinite(a[i] - b[i]) ? std::max(d, (double)fabsf(a[i] - b[i])) : 1e9;
        return d;
    };

    {   // Resuming from a snapshot repeats the computation, up to rounding: the last token
        // was part of a chunk before. The chunks of Glimmer do not end at the marks either.
        SessionCache cache(m);
        const Ids a = text(5000), b = text(3000);
        cache.start(a, {1234});
        const auto first = logits();
        cache.start(b, {});
        EXPECT_EQ(cache.start(a, {1234}).reused, 4999);
        EXPECT_EQ(maxDiff(first, logits()) <= (qwen ? 0.001 : 0.5), true);
        m.sleep();
        EXPECT_EQ(m.awake(), false);
        m.wake();
        waitForAne();
        EXPECT_EQ(cache.start(a, {1234}).reused, 4999);
        EXPECT_EQ(maxDiff(first, logits()) <= (qwen ? 0.001 : 0.5), true);
        Ids edited(a.begin(), a.begin() + 2500);
        const Ids tail = text(500);
        edited.insert(edited.end(), tail.begin(), tail.end());
        EXPECT_EQ(cache.start(edited, {1234}).reused, 1234);
    }

    if (m.sees()) {   // Pictures of one size have the same tokens, but must not be taken for each other.
        SessionCache cache(m);
        Talk a{text(600), {}}, b;
        b = a;
        a.show(pictures[0], pad);
        b.show(pictures[1], pad);
        const Ids end = text(300);
        for (Talk* t : {&a, &b}) t->ids.insert(t->ids.end(), end.begin(), end.end());
        cache.start(a.ids, {500, 700}, {}, a.images);   // the second mark is in the middle of the picture
        const auto first = logits();
        EXPECT_EQ(cache.start(b.ids, {500, 700}, {}, b.images).reused, 500);
        EXPECT_EQ(maxDiff(first, logits()) > 0.1, true);
        EXPECT_EQ(cache.start(a.ids, {500, 700}, {}, a.images).reused, 500);
        EXPECT_EQ(maxDiff(first, logits()) < 1, true);
        Talk edited = a;
        edited.cut(a.ids.size() - 200);
        edited.ids.push_back(1);
        EXPECT_EQ(cache.start(edited.ids, {}, {}, edited.images).reused, 700);
        const auto resumed = logits();
        SessionCache other(m);
        EXPECT_EQ(other.start(edited.ids, {}, {}, edited.images).reused, 0);
        EXPECT_EQ(maxDiff(resumed, logits()) < 1, true);
        EXPECT_EQ(cache.start(a.ids, {}, {}, {}).reused <= 600, true);   // the placeholders alone are no picture
    }

    SessionCache cache(m, {.snapshots = 4, .spareTokens = 8192});
    const Ids system = text(1500);
    std::vector<Talk> talks;
    double worst = 0;
    long total = 0, reused = 0;
    for (int round = 0; round < rounds; round++) {
        size_t k;
        if (talks.empty() || (talks.size() < 5 && random(0, 3) == 0)) {
            talks.push_back({system, {}});
            k = talks.size() - 1;
        } else {
            k = (size_t)random(0, (int)talks.size() - 1);
            if (random(0, 9) == 0 || talks[k].ids.size() > 12000) talks[k].cut((size_t)random(1501, 4000) < talks[k].ids.size() ? 1501 : talks[k].ids.size());
        }
        Ids& talk = talks[k].ids;
        const std::vector<ImageSpan>& images = talks[k].images;
        for (int i = m.sees() ? random(-2, 2) : 0; i > 0; i--) talks[k].show(pictures[(size_t)random(0, 5)], pad);
        const Ids more = text(random(1, 1800));
        talk.insert(talk.end(), more.begin(), more.end());

        const auto st = cache.start(talk, {1500}, {}, images);
        EXPECT_EQ(st.ok && m.history() == talk && m.position() == (int)talk.size(), true);
        total += (long)talk.size();
        reused += st.reused;
        const auto cached = logits();

        // A reply with drafts, some of which get rejected.
        Ids reply;
        int next = argmax(cached.data(), V);
        for (int s = random(0, 12); s > 0; s--) {
            int ids[Model::kStep] = {next};
            const int drafted = m.draft(next, ids + 1, random(0, Model::kStep - 1));
            m.step(ids, 1 + drafted);
            int n = 1;
            reply.push_back(next);
            next = argmax(m.logits(0), V);
            while (n <= drafted && next == ids[n]) {
                reply.push_back(next);
                next = argmax(m.logits(n++), V);
            }
            m.commit(n);
        }

        // The same prompt without any cache.
        Sequence* const was = m.attached();
        const int at = m.position();
        MBuf state = Metal::get().allocNow(m.snapBytes());
        m.save(state);
        Sequence fresh;
        m.attach(&fresh);
        m.reset();
        m.prefill(talk.data(), (int)talk.size(), nullptr, images);
        const auto uncached = logits();
        m.attach(was);
        fresh.release();
        m.restore(state, at);
        Metal::get().release(state);

        const double d = maxDiff(cached, uncached);
        worst = std::max(worst, d);
        // Random tokens give flat distributions, so near-ties may swap; the
        // chosen token must still be about as likely.
        const float best = *std::max_element(uncached.begin(), uncached.end());
        EXPECT_EQ(best - uncached[argmax(cached.data(), V)] < 1.0f, true);
        printf("%3d: talk %zu, %5zu tokens, %zu pictures, %5d reused, max logit difference %.3f, %zu sessions\n", round, k, talk.size(), images.size(), st.reused, d, cache.size());
        if (random(0, 2)) talk.insert(talk.end(), reply.begin(), reply.end());
    }
    EXPECT_EQ(worst < 4, true);
    EXPECT_EQ(reused > total / 4, true);
    return finish("sessions");
}
