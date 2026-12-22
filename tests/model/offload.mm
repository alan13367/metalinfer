// Prefill shared with the Neural Engine against the GPU alone: the logits, and
// what the next tokens make of the state it leaves.
//
//   build/tests/offload <model-dir>
#include "engine/session_cache.h"
#include "expect.h"
#include "picture.h"
#include "qwen4/qwen4.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <unistd.h>

extern unsigned char kernels_metal[];
extern unsigned int kernels_metal_len;

/// The hand-over between the GPU and the Neural Engine when something goes wrong.
static void testQueue() {
    const AneBuf x = AneBuf::make(64), y = AneBuf::make(64);
    AneProgram twice, broken;   // the second one is never loaded
    twice.output(twice.scale(twice.input(64), {2}));
    EXPECT_EQ(twice.load(), true);
    __fp16* out = (__fp16*)y.gpu.host();
    MBuf seen = Metal::get().allocNow(4);
    auto job = [&](AneQueue& q, Cmd& c, const AneProgram& p) {
        const uint64_t n = q.push({&p, {{x}}, {{y}}, c.cb});
        c.signalEvent(q.ready, n);
        return n;
    };
    // The GPU copies the first output value once the job has ended.
    auto copyAfter = [&](AneQueue& q, Cmd& c, uint64_t n) {
        c.splitHeld([&q, n](id<MTLCommandBuffer> cb) { q.commitAfter(n, cb); });
        c.finish();
        id<MTLBlitCommandEncoder> e = [c.cb blitCommandEncoder];
        [e copyFromBuffer:y.gpu.b sourceOffset:0 toBuffer:seen.b destinationOffset:0 size:4];
        [e endEncoding];
        c.split();
    };
    std::fill_n((__fp16*)x.gpu.host(), 64 * kAneTokens, (__fp16)1.5f);
    {   // 6 seconds without an answer: macOS aborts GPU work that waits for 5.
        AneQueue q;
        out[0] = 0;
        Cmd c;
        c.begin();
        id<MTLCommandBuffer> late = nil;
        c.splitHeld([&](id<MTLCommandBuffer> cb) { late = cb; });
        const uint64_t n = job(q, c, twice);
        copyAfter(q, c, n);
        c.commit();
        sleep(6);
        [late commit];
        c.wait();
        EXPECT_EQ((float)*(__fp16*)seen.host(), 3.0f);
        EXPECT_EQ(q.failed(), false);
    }
    {   // A failed job still lets the GPU go on.
        AneQueue q;
        Cmd c;
        c.begin();
        copyAfter(q, c, job(q, c, broken));
        copyAfter(q, c, job(q, c, twice));
        c.wait();
        EXPECT_EQ(q.failed(), true);
    }
    {   // The signal for a job never comes.
        AneQueue q;
        Cmd c;
        c.begin();
        q.push({&twice, {{x}}, {{y}}, c.cb});
    }
    MBuf a = x.gpu, b = y.gpu;
    for (MBuf* m : {&a, &b, &seen}) Metal::get().release(*m);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: offload <model-dir>\n"); return 2; }
    Metal::get().init((const char*)kernels_metal, kernels_metal_len);
    testQueue();
    constexpr int kAfter = 8;   // tokens fed one by one after each prefill
    const std::vector<int> sizes = {384, 500, 1024, 1031, 2048, 2500, 4096, 9001};
    std::mt19937 rng(5);
    std::vector<int> block(150), ids;   // repeats, which keeps the distributions from being flat
    for (int& x : block) x = std::uniform_int_distribution<int>(0, 50000)(rng);
    for (int i = 0; i < sizes.back() + kAfter; i++) ids.push_back(block[i % 150]);

    // And one with two pictures, which begin in different chunks.
    const int pictured = 3000;
    std::vector<int> seen(ids.begin(), ids.begin() + pictured + kAfter);
    const std::vector<ImageSpan> images = {{700, Image::open(testPicture(30, 20, 1))}, {2100, Image::open(testPicture(20, 25, 2))}};
    for (auto& i : images) std::fill(seen.begin() + i.at, seen.begin() + i.end(), 248056);   // <|image_pad|>

    std::vector<std::vector<float>> truth;
    for (bool ane : {false, true}) {
        Qwen4 m;
        const double t0 = nowSec();
        m.load(argv[1], {.maxContext = 16384, .ane = ane});
        while (ane && !m.shared() && nowSec() - t0 < 180) { usleep(100000); m.keepResident(); }
        EXPECT_EQ(m.shared(), ane);
        const int V = m.vocab();
        size_t at = 0;
        // KL divergence from the GPU's distribution, which weighs a token by how likely it is.
        auto compare = [&](double& sum, int& same) {
            const float* l = m.logits();
            double z = 0;
            const float top = *std::max_element(l, l + V);
            for (int v = 0; v < V; v++) z += exp(l[v] - top);
            std::vector<float> p(V);
            for (int v = 0; v < V; v++) p[v] = l[v] - top - (float)log(z);
            if (!ane) { truth.push_back(std::move(p)); return; }
            const std::vector<float>& t = truth[at++];
            for (int v = 0; v < V; v++) sum += exp(t[v]) * (t[v] - p[v]);
            same += l[std::max_element(t.begin(), t.end()) - t.begin()] == top;
        };
        for (size_t k = 0; k <= sizes.size(); k++) {
            const bool pictures = k == sizes.size();
            const int n = pictures ? pictured : sizes[k], *in = pictures ? seen.data() : ids.data();
            m.reset();
            m.prefill(in, n, nullptr, pictures ? images : std::vector<ImageSpan>());
            double first = 0, later = 0;
            int same = 0;
            compare(first, same);
            for (int i = 0; i < kAfter; i++) {
                m.step(in + n + i, 1, nullptr);
                m.commit(1, nullptr);
                compare(later, same);
            }
            if (!ane) continue;
            printf("%5d tokens%s: KL %.5f, afterwards %.5f, same best one %d/%d\n", n, pictures ? " with pictures" : "", first, later / kAfter, same, kAfter + 1);
            EXPECT_EQ(first < 0.05 && later / kAfter < 0.05, true);   // text gives 0.005 on average
            EXPECT_EQ(same, kAfter + 1);
        }
        if (!ane) { m.sleep(); continue; }   // two copies do not fit
        // The weights may go and come back at any time.
        m.reset();
        m.sleep();
        EXPECT_EQ(m.shared(), false);
        m.wake();
        m.prefill(ids.data(), 2500);   // most likely before the Neural Engine is ready again
        EXPECT_EQ(m.position(), 2500);
        m.sleep();                      // while it still loads
    }
    return finish("offload");
}
