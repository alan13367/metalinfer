#include "engine/sampler.h"
#include "base/simd.h"
#include "expect.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

int main() {
    const int V = 1024;
    std::vector<float> logits(V, -20.0f);
    logits[700] = 3.0f; logits[5] = 2.0f; logits[900] = 1.0f; logits[64] = 0.5f;
    EXPECT_EQ(argmax(logits.data(), V), 700);
    SamplingParams p;
    p.greedy = true;
    EXPECT_EQ(sampleToken(logits.data(), V, {p, 1}, 0), 700);
    p = {.temperature = 0};
    EXPECT_EQ(sampleToken(logits.data(), V, {p, 1}, 0), 700);

    auto draw = [&](const SamplingParams& q) {
        std::map<int, int> n;
        for (int i = 0; i < 20000; i++) n[sampleToken(logits.data(), V, {q, 1}, i)]++;
        return n;
    };
    auto n = draw({.temperature = 1, .topK = 2, .topP = 1});
    EXPECT_EQ(n.size(), 2u);
    EXPECT_EQ(std::abs(n[700] / 20000.0 - 0.731) < 0.02, true);   // e^3 / (e^3 + e^2)
    EXPECT_EQ(draw({.temperature = 1, .topK = 0, .topP = 0.6f}).size(), 1u);
    EXPECT_EQ(draw({.temperature = 1, .topK = 20, .topP = 0.95f}).size(), 4u);

    // Similar logits get the same token for the same seed and place, far more
    // often than two independent draws would.
    std::vector<float> other = logits;
    other[700] -= 0.1f; other[900] += 0.1f;
    const SamplingParams all = {.temperature = 1, .topK = 20, .topP = 1};
    int same = 0, again = 0;
    for (int i = 0; i < 20000; i++) {
        const int a = sampleToken(logits.data(), V, {all, 1}, i);
        same += a == sampleToken(other.data(), V, {all, 1}, i);
        again += a == sampleToken(logits.data(), V, {all, 2}, i);
    }
    EXPECT_EQ(same > 19000, true);
    EXPECT_EQ(again < 11000, true);

    // score() ranks what pick() chooses from, also with top-p and greedy.
    const std::pair<float, int> top[] = {{3.0f, 700}, {2.0f, 5}, {1.0f, 900}, {0.5f, 64}};
    int agree = 0, excluded = 0;
    for (int i = 0; i < 2000; i++) {
        const Dice dice{{.temperature = 0.8f, .topK = 20, .topP = 0.9f}, 3};
        double scores[4];
        dice.score(top, 4, i, scores);
        agree += top[std::max_element(scores, scores + 4) - scores].second == dice.pick(top, 4, i);
        excluded += scores[3] == -INFINITY;
    }
    EXPECT_EQ(agree, 2000);
    EXPECT_EQ(excluded, 2000);   // the first three have 96% of the chances
    double scores[4];
    Dice{{.greedy = true}, 3}.score(top, 4, 0, scores);
    EXPECT_EQ(scores[0] > scores[1] && scores[2] > scores[3], true);
    return finish("sampler");
}
