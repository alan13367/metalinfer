#pragma once
#include <cstdint>
#include <string>

/// An uncompressed TIFF file of width x height pixels, for tests. `color(x, y)`
/// gives 0xRRGGBB, `orientation` is the EXIF value.
template <class F> std::string tiffFile(int width, int height, F color, int orientation = 1) {
    std::string f = "II*";
    auto u16 = [&](int v) { f += (char)(v & 255); f += (char)(v >> 8); };
    auto u32 = [&](uint32_t v) { u16(v & 0xFFFF); u16(v >> 16); };
    f += '\0';
    u32(8);
    const struct { int tag, type; uint32_t value; } entries[] = {
        {256, 4, (uint32_t)width}, {257, 4, (uint32_t)height}, {258, 3, 8}, {259, 3, 1}, {262, 3, 2}, {273, 4, 8 + 2 + 10 * 12 + 4},
        {274, 3, (uint32_t)orientation}, {277, 3, 3}, {278, 4, (uint32_t)height}, {279, 4, (uint32_t)width * height * 3}};
    u16(10);
    for (auto& e : entries) { u16(e.tag); u16(e.type); u32(1); u32(e.value); }
    u32(0);
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) for (const int shift : {16, 8, 0}) f += (char)(color(x, y) >> shift & 255);
    return f;
}

/// A picture of cols x rows tokens with stripes, whose colours depend on the seed.
inline std::string testPicture(int cols, int rows, unsigned seed) {
    return tiffFile(cols * 32, rows * 32, [&](int x, int y) { return ((x / 20 + y / 50 + seed) * 2654435761u) >> 8; });
}
