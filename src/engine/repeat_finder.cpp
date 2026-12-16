#include "engine/repeat_finder.h"
#include <algorithm>
#include <cstdint>

static constexpr int kBits = 18;

unsigned RepeatFinder::slot(const int* last) {
    uint64_t h = 0;
    for (int i = 0; i < kShortest; i++) h = (h ^ (uint64_t)(unsigned)last[-i]) * 0x9E3779B97F4A7C15ull;
    return (unsigned)(h >> (64 - kBits));
}

void RepeatFinder::add(const std::vector<int>& text, int size) {
    if (head.empty()) head.assign((size_t)1 << kBits, -1);
    for (int i = (int)prev.size(); i < size; i++) {
        prev.push_back(-1);
        if (i + 1 < kShortest) continue;
        int& h = head[slot(&text[i])];
        prev[i] = h;
        h = i;
    }
}

RepeatFinder::Match RepeatFinder::find(const std::vector<int>& text) const {
    Match best;
    const int end = (int)text.size() - 1;
    if (head.empty() || end + 1 < kShortest) return best;
    int tries = kTries;
    for (int p = head[slot(&text[end])]; p >= 0 && tries-- > 0 && best.length < kLongest; p = prev[p]) {
        if (p >= end) continue;
        int n = 0;
        while (n < kLongest && n <= p && text[p - n] == text[end - n]) n++;
        if (n >= kShortest && n > best.length) best = {p + 1, n};
    }
    return best;
}
