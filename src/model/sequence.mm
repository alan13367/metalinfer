#include "model/sequence.h"
#include <cstring>

void Sequence::release() {
    for (auto* v : {&k, &v, &pool}) for (auto& b : *v) Metal::get().release(b);
    cap = 0;
    history.clear();
}

void Sequence::copyPrefix(const Sequence& from, int n) {
    check(n <= from.cap && n <= cap, "copyPrefix");
    for (size_t i = 0; i < from.k.size(); i++) {
        if (!from.k[i].valid()) continue;
        memcpy(k[i].host(), from.k[i].host(), n * kVec);
        memcpy(v[i].host(), from.v[i].host(), n * kVec);
        memcpy(pool[i].host(), from.pool[i].host(), n / 4 * 4 * kPool);
    }
}
