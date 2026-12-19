#include "base/sampling.h"
#include <cmath>

/// SplitMix64's finaliser: every bit of x affects all of the result.
static uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

int Dice::pick(const std::pair<float, int>* top, int n, int place) const {
    if (!params.random()) return top[0].second;
    const uint64_t here = mix(seed + 0x9e3779b97f4a7c15ull * (uint64_t)(place + 1));
    double sum = 0;
    for (int i = 0; i < n; i++) sum += exp((double)(top[i].first - top[0].first) / params.temperature);
    double best = -INFINITY, before = 0;
    int at = top[0].second;
    for (int i = 0; i < n && before <= params.topP * sum; i++) {
        const double logit = (double)(top[i].first - top[0].first) / params.temperature;
        const double u = ((mix(here ^ mix((uint64_t)top[i].second + 1)) >> 11) + 0.5) * 0x1p-53;   // in (0, 1)
        const double score = logit - log(-log(u));
        if (score > best) best = score, at = top[i].second;
        before += exp(logit);
    }
    return at;
}
