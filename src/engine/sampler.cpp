#include "engine/sampler.h"
#include "base/simd.h"
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

// Only the top-K candidates are ever materialised.
int sampleToken(const float* logits, int V, const SamplingParams& gp, std::mt19937_64& rng) {
    if (gp.greedy || gp.temperature <= 0) return argmax(logits, V);
    typedef std::pair<float, int> P;
    static thread_local std::vector<P> top;
    const int K = gp.topK > 0 ? std::min(gp.topK, V) : V;
    auto better = [](const P& a, const P& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
    top.clear();
    if (K > 1024) {
        for (int i = 0; i < V; i++) top.push_back({logits[i], i});
        std::partial_sort(top.begin(), top.begin() + K, top.end(), better);
        top.resize(K);
    } else {
        // Min-heap of the best K; blocks below its floor are skipped whole.
        for (int i = 0; i < K; i++) top.push_back({logits[i], i});
        std::make_heap(top.begin(), top.end(), better);
        for (int i = K; i < V;) {
            const int e = std::min(V, i + 64);
            if (e - i < 64 || blockMax(logits + i, 64) > top.front().first)
                for (int j = i; j < e; j++)
                    if (logits[j] > top.front().first) {
                        std::pop_heap(top.begin(), top.end(), better);
                        top.back() = {logits[j], j};
                        std::push_heap(top.begin(), top.end(), better);
                    }
            i = e;
        }
        std::sort(top.begin(), top.end(), better);
    }
    static thread_local std::vector<float> probs;
    probs.resize(K);
    float sum = 0;
    for (int i = 0; i < K; i++) { probs[i] = expf((top[i].first - top[0].first) / gp.temperature); sum += probs[i]; }
    float cum = 0, tot = 0;
    int keep = 0;
    while (keep < K) {
        tot += probs[keep];
        cum += probs[keep++] / sum;
        if (cum > gp.topP) break;
    }
    std::uniform_real_distribution<float> u(0, tot);
    float r = u(rng);
    for (int i = 0; i < keep; i++) {
        r -= probs[i];
        if (r <= 0) return top[i].second;
    }
    return top[keep - 1].second;
}
