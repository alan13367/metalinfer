#include "base/sampling.h"
#include <algorithm>
#include <cmath>
#include <vector>

/// SplitMix64's finaliser: every bit of x affects all of the result.
static uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

void Dice::score(const std::pair<float, int>* top, int n, int place, double* scores) const {
    if (!params.random()) {
        for (int i = 0; i < n; i++) scores[i] = top[i].first;
        return;
    }
    const uint64_t here = mix(seed + 0x9e3779b97f4a7c15ull * (uint64_t)(place + 1));
    double sum = 0, before = 0;
    for (int i = 0; i < n; i++) sum += exp((double)(top[i].first - top[0].first) / params.temperature);
    for (int i = 0; i < n; i++) {
        if (before > params.topP * sum) { scores[i] = -INFINITY; continue; }
        const double logit = (double)(top[i].first - top[0].first) / params.temperature;
        const double u = ((mix(here ^ mix((uint64_t)top[i].second + 1)) >> 11) + 0.5) * 0x1p-53;   // in (0, 1)
        scores[i] = logit - log(-log(u));
        before += exp(logit);
    }
}

int Dice::pick(const std::pair<float, int>* top, int n, int place) const {
    if (!params.random()) return top[0].second;
    static thread_local std::vector<double> scores;
    scores.resize(n);
    score(top, n, place, scores.data());
    return top[std::max_element(scores.begin(), scores.end()) - scores.begin()].second;
}
