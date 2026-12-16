// Random conversations through SessionCache: extended, cut back, edited and
// interleaved, under a tight memory budget. After every prompt the logits must
// agree with an uncached run.
//
//   build/tests/sessions <model-dir> [seed] [rounds] [ane]
#include "base/simd.h"
#include "engine/session_cache.h"
#include "expect.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>
#include <unistd.h>

extern unsigned char kernels_metal[];
extern unsigned int kernels_metal_len;

typedef std::vector<int> Ids;

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: sessions <model-dir> [seed] [rounds] [ane]\n"); return 2; }
    std::mt19937 rng(argc > 2 ? atoi(argv[2]) : 1);
    const int rounds = argc > 3 ? atoi(argv[3]) : 25;
    auto random = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };
    auto text = [&](int n) { Ids t(n); for (int& x : t) x = random(0, 50000); return t; };

    Metal::get().init((const char*)kernels_metal, kernels_metal_len);
    Model m;
    const bool ane = argc > 4;   // prefill shared with the Neural Engine
    m.load(argv[1], {.maxContext = 16384, .ane = ane});
    const double t0 = nowSec();
    while (ane && !m.shared() && nowSec() - t0 < 180) { usleep(100000); m.keepResident(); }
    EXPECT_EQ(m.shared(), ane);
    const int V = m.config().vocab;
    auto logits = [&] { return std::vector<float>(m.logits(), m.logits() + V); };
    auto maxDiff = [&](const std::vector<float>& a, const std::vector<float>& b) {
        double d = 0;
        for (int i = 0; i < V; i++) d = std::max(d, (double)fabsf(a[i] - b[i]));
        return d;
    };

    {   // Resuming from a snapshot repeats the same computation exactly.
        SessionCache cache(m);
        const Ids a = text(5000), b = text(3000);
        cache.start(a, {1234});
        const auto first = logits();
        cache.start(b, {});
        EXPECT_EQ(cache.start(a, {1234}).reused, 4999);
        EXPECT_EQ(maxDiff(first, logits()), 0.0);
        Ids edited(a.begin(), a.begin() + 2500);
        const Ids tail = text(500);
        edited.insert(edited.end(), tail.begin(), tail.end());
        EXPECT_EQ(cache.start(edited, {1234}).reused, 1234);
    }

    SessionCache cache(m, {.snapshots = 4, .spareTokens = 8192});
    const Ids system = text(1500);
    std::vector<Ids> talks;
    double worst = 0;
    long total = 0, reused = 0;
    for (int round = 0; round < rounds; round++) {
        size_t k;
        if (talks.empty() || (talks.size() < 5 && random(0, 3) == 0)) {
            talks.push_back(system);
            k = talks.size() - 1;
        } else {
            k = (size_t)random(0, (int)talks.size() - 1);
            if (random(0, 9) == 0 || talks[k].size() > 12000) talks[k].resize((size_t)random(1501, 4000) < talks[k].size() ? 1501 : talks[k].size());
        }
        Ids& talk = talks[k];
        const Ids more = text(random(1, 1800));
        talk.insert(talk.end(), more.begin(), more.end());

        const auto st = cache.start(talk, {1500});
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
        m.prefill(talk.data(), (int)talk.size());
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
        printf("%3d: talk %zu, %5zu tokens, %5d reused, max logit difference %.3f, %zu sessions\n", round, k, talk.size(), st.reused, d, cache.size());
        if (random(0, 2)) talk.insert(talk.end(), reply.begin(), reply.end());
    }
    EXPECT_EQ(worst < 4, true);
    EXPECT_EQ(reused > total / 4, true);
    return finish("sessions");
}
