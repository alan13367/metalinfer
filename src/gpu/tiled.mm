#include "gpu/tiled.h"
#include <algorithm>

void encodeTiled(Cmd& c, const Tiled& p, MBuf w, MBuf sb, MBuf x, MBuf y, int M, int xStride, int yStride, int T) {
    const int tiles = (T + 31) / 32, big = tiles / 4, rest = tiles % 4, cols = (std::min(M, yStride) + 31) / 32;
    if (big) {
        c.bind(p.big, {w, sb, x, y}, {M, xStride, yStride});
        c.groups2(p.big, cols, big, 4);
    }
    if (rest) {
        const size_t t = (size_t)big * 128 * sizeof(float);
        c.bind(p.rest, {w, sb, x.at(t * xStride), y.at(t * yStride)}, {M, xStride, yStride});
        c.groups2(p.rest, cols, rest, 1);
    }
}
