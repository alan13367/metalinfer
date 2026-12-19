#include "engine/sampler.h"
#include "base/simd.h"
#include <algorithm>
#include <utility>
#include <vector>

// Only the top-K candidates are ever materialised.
int sampleToken(const float* logits, int V, const Dice& dice, int place) {
    if (!dice.params.random()) return argmax(logits, V);
    typedef std::pair<float, int> P;
    static thread_local std::vector<P> top;
    const int K = dice.params.topK > 0 ? std::min(dice.params.topK, V) : V;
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
    return dice.pick(top.data(), K, place);
}
