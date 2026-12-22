#include "gpu/tiled.h"
#include <algorithm>

void encodeTiled(Cmd& c, const Tiled& p, MBuf w, MBuf sb, MBuf x, MBuf y, int M, int xStride, int yStride, int T) {
    const int rows = std::min(M, yStride);
    auto run = [&](Pipe kernel, int first, size_t cols, size_t blocks, int simds) {
        const size_t t = (size_t)first * sizeof(float);
        c.bind(kernel, {w, sb, x.at(t * xStride), y.at(t * yStride)}, {M, xStride, yStride});
        c.groups2(kernel, cols, blocks, simds);
    };
    auto fewFor = [&](int n) { return std::find_if(p.few.begin(), p.few.end(), [&](const Tiled::Few& f) { return n <= f.most; }); };
    check(p.rest || fewFor(T) != p.few.end(), "no kernel for this many tokens");
    const int big = fewFor(T) != p.few.end() ? 0 : T / 128, left = T - big * 128;
    if (big) run(p.big, 0, (rows + 31) / 32, big, 4);
    if (!left) return;
    const auto few = fewFor(left);
    if (few == p.few.end()) return run(p.rest, big * 128, (rows + 31) / 32, (left + 31) / 32, 1);
    auto tiles = [&](const Tiled::Few& f, int first, int n) {
        run(f.pipe, first, (rows + f.rows - 1) / f.rows, (n + f.tokens - 1) / f.tokens, f.simds);
    };
    const int over = left % few->tokens;
    if (p.last.pipe && few == p.few.begin() && over && over <= p.last.tokens) {
        if (left > over) tiles(*few, big * 128, left - over);
        return tiles(p.last, T - over, over);
    }
    // More blocks of tokens at once than this read their weights from memory instead of the cache.
    constexpr int kSlice = 512;
    for (int t = big * 128; t < T; t += kSlice) {
        if (t > big * 128) c.barrier();
        tiles(*few, t, std::min(kSlice, T - t));
    }
}
