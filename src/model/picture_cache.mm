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

void PictureCache::trim(const std::function<bool(const ImageId&)>& needed) {
    size_t total = 0;
    for (const Entry& e : all) total += e.bytes;
    while (total > kKeep) {
        auto oldest = all.end();
        for (auto e = all.begin(); e != all.end(); ++e)
            if ((oldest == all.end() || e->used < oldest->used) && !(needed && needed(e->id))) oldest = e;
        if (oldest == all.end()) return;
        total -= oldest->bytes;
        Metal::get().release(oldest->rows);
        all.erase(oldest);
    }
}
