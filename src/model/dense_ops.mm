#include "model/dense_ops.h"
#include <algorithm>

void DenseOps::load() {
    for (int i = 0; i < 3; i++) {
        const std::string n = "dense" + std::to_string(i + 4);
        auto p = [&](const char* t) { return Metal::get().pipe(n + t); };
        of[i] = {p("_step"), p("_step_o"), p("_step_wide"), p("_many"), p("_one"), p("_one_wide")};
    }
}

void DenseOps::run(Cmd& c, const Dense& d, MBuf x, MBuf sums, MBuf y, int stride, int T) const {
    const Set& k = of[d.bits - 4];
    const bool wide = d.K == 19968, narrow = d.K <= 4096;   // the MLP of Muse Glimmer; the queries of all
    auto tiles = [&](Pipe p, int first, int n, int rows, int simds) {   // a threadgroup computes `rows` rows
        c.bind(p, {d.w, d.e, d.sb, x.at((size_t)first * d.K * kHalf), sums.at((size_t)first * (d.K / 64) * F), y.at((size_t)first * stride * F)},
               {d.K, stride});
        c.groups2(p, d.M / rows, n, simds);
    };
    if (T == 1) return tiles(wide ? k.oneWide : k.one, 0, 1, wide ? 32 : 64, wide ? 8 : 4);
    // Tiles of 32 tokens, then of 8 for the rest, unless that fills a large one. A single
    // large one would keep few of the cores busy.
    const int big = T > 32 ? (T + 7) / 32 : 0, rest = std::max(0, T - big * 32);
    if (big) tiles(k.many, 0, big, 64, 1);
    if (!rest) return;
    // Up to 4096 columns are too few to split 64 rows at a time.
    if (wide) tiles(k.stepWide, big * 32, (rest + 7) / 8, 32, 8);
    else if (narrow) tiles(k.stepO, big * 32, (rest + 7) / 8, 32, 4);
    else tiles(k.step, big * 32, (rest + 7) / 8, 64, 4);
}
