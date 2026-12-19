#include "model/picture_cache.h"
#include <algorithm>

bool PictureCache::has(const ImageId& id) const {
    return std::any_of(all.begin(), all.end(), [&](const Entry& e) { return e.id == id; });
}

MBuf PictureCache::get(const ImageId& id) {
    for (Entry& e : all) if (e.id == id) { e.used = ++clock; return e.rows; }
    die("the embeddings of an image are missing");
}

void PictureCache::put(const ImageId& id, MBuf rows, size_t bytes) { all.push_back({id, rows, bytes, ++clock}); }

void PictureCache::trim() {
    size_t total = 0;
    for (const Entry& e : all) total += e.bytes;
    while (total > kKeep) {
        auto oldest = std::min_element(all.begin(), all.end(), [](const Entry& a, const Entry& b) { return a.used < b.used; });
        total -= oldest->bytes;
        Metal::get().release(oldest->rows);
        all.erase(oldest);
    }
}
