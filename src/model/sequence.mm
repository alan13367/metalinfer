#include "model/sequence.h"
#include <algorithm>
#include <cstring>

void Sequence::release() {
    for (auto* v : {&k, &v, &pool}) for (auto& b : *v) Metal::get().release(b);
    Metal::get().release(rotary);
    cap = 0;
    cut(0);
}

void Sequence::copyPrefix(const Sequence& from, int n) {
    check(n <= from.cap && n <= cap, "copyPrefix");
    for (size_t i = 0; i < from.k.size(); i++) {
        if (!from.k[i].valid()) continue;
        memcpy(k[i].host(), from.k[i].host(), n * vec);
        memcpy(v[i].host(), from.v[i].host(), n * vec);
        if (i < from.pool.size() && from.pool[i].valid()) memcpy(pool[i].host(), from.pool[i].host(), n / 4 * 4 * kPool);
    }
    history.assign(from.history.begin(), from.history.begin() + n);
    pictures = from.pictures;
    cut(n);
    place(0, n);
}

void Sequence::cut(int n) {
    history.resize(n);
    while (pictures.size() && pictures.back().at >= n) pictures.pop_back();
}

void Sequence::append(const int* ids, int n, const std::vector<ImageSpan>& images) {
    const int first = (int)history.size();
    history.insert(history.end(), ids, ids + n);
    for (const ImageSpan& i : images) if (i.at >= first && i.at < first + n) pictures.push_back({i.at, *i.image});
}

void Sequence::place(int first, int last) {
    if (!rotary.valid()) return;   // this model counts positions by itself
    int* out = (int*)rotary.host();
    int shift = 0;   // of the text after the pictures so far, against its place in the cache
    size_t next = 0;
    for (int t = first; t < last; t++) {
        for (; next < pictures.size() && pictures[next].end() <= t; next++) {
            const ImageId& p = pictures[next].id;
            shift += std::max(p.rows, p.cols) - p.tokens();
        }
        int* r = out + (size_t)t * 3;
        r[0] = r[1] = r[2] = t + shift;
        if (next < pictures.size() && pictures[next].at <= t) {
            const int i = t - pictures[next].at, start = pictures[next].at + shift, cols = pictures[next].id.cols;
            r[0] = start;
            r[1] = start + i / cols;
            r[2] = start + i % cols;
        }
    }
}
