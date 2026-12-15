#include "engine/sampler.h"
#include "base/simd.h"
#include "expect.h"
#include <map>
#include <vector>

int main() {
    const int V = 1024;
    std::vector<float> logits(V, -20.0f);
    logits[700] = 3.0f; logits[5] = 2.0f; logits[900] = 1.0f; logits[64] = 0.5f;
    std::mt19937_64 rng(1);
    EXPECT_EQ(argmax(logits.data(), V), 700);
    SamplingParams p;
    p.greedy = true;
    EXPECT_EQ(sampleToken(logits.data(), V, p, rng), 700);
    p = {.temperature = 0};
    EXPECT_EQ(sampleToken(logits.data(), V, p, rng), 700);

    auto draw = [&](const SamplingParams& q) {
        std::map<int, int> n;
        for (int i = 0; i < 20000; i++) n[sampleToken(logits.data(), V, q, rng)]++;
        return n;
    };
    auto n = draw({.temperature = 1, .topK = 2, .topP = 1});
    EXPECT_EQ(n.size(), 2u);
    EXPECT_EQ(std::abs(n[700] / 20000.0 - 0.731) < 0.02, true);   // e^3 / (e^3 + e^2)
    EXPECT_EQ(draw({.temperature = 1, .topK = 0, .topP = 0.6f}).size(), 1u);
    EXPECT_EQ(draw({.temperature = 1, .topK = 20, .topP = 0.95f}).size(), 4u);
    return finish("sampler");
}
