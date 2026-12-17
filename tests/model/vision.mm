// The vision tower alone, which needs only 1.5 GB: times it, and writes what
// vision_reference.py compares with MLX.
//
//   build/tests/vision <model-dir> <picture> <out> [low|auto|high] [repeats]
//
// Writes <out>.rgb, the resized pixels, and <out>.f32, the embeddings.
#include "base/file.h"
#include "expect.h"
#include "model/vision.h"
#include "picture.h"
#include <algorithm>
#include <cmath>
#include <cstring>

extern unsigned char kernels_metal[];
extern unsigned int kernels_metal_len;

static void write(const std::string& path, const void* data, size_t bytes) {
    FILE* f = fopen(path.c_str(), "wb");
    check(f && fwrite(data, 1, bytes, f) == bytes, "cannot write " + path);
    fclose(f);
}

/// What an earlier pass left in the buffers must not matter, whatever the size.
static void testLeftovers(const char* dir, const Vision::Scratch& scratch) {
    const std::pair<int, int> sizes[] = {{9, 8}, {9, 9}, {10, 9}, {11, 9}, {43, 3}, {16, 12}, {31, 21}, {47, 23}};
    for (auto [cols, rows] : sizes) {
        Image image = *Image::open(testPicture(cols, rows, 3));
        EXPECT_EQ(image.cols, cols);
        Vision vision;
        vision.open(dir);
        std::vector<__fp16> first;
        for (const float left : {0.0f, NAN}) {
            for (const MBuf& b : {scratch.x, scratch.y, scratch.rest}) std::fill_n((float*)b.host(), b.b.length / 4, left);
            image.hash = left == 0 ? "zeros" : "nans";
            vision.look(image, scratch);
            const __fp16* e = (const __fp16*)vision.embeddings(image).host();
            const std::vector<__fp16> now(e, e + (size_t)image.tokens() * 2048);
            EXPECT_EQ(std::all_of(now.begin(), now.end(), [](float v) { return std::isfinite(v); }), true);
            if (first.empty()) first = now;
            EXPECT_EQ(now == first, true);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: vision <model-dir> <picture> <out> [low|auto|high] [repeats]\n"); return 2; }
    const std::string size = argc > 4 ? argv[4] : "auto", out = argv[3];
    Metal& mt = Metal::get();
    mt.init((const char*)kernels_metal, kernels_metal_len);
    const auto image = Image::open(readFile(argv[2]), size == "low" ? Image::kLow : size == "high" ? Image::kHigh : Image::kAuto);
    const size_t n = Vision::kPatches;
    const Vision::Scratch scratch = {mt.allocNow(n * 1152 * 4), mt.allocNow(n * 1152 * 4), mt.allocNow(n * Vision::kRest * 4)};

    testLeftovers(argv[1], scratch);
    for (int i = 0; i < (argc > 5 ? atoi(argv[5]) : 1); i++) {
        double t = nowSec();
        const std::vector<uint8_t> rgb = image->pixels();
        const double decode = nowSec() - t;
        Vision vision;
        vision.open(argv[1]);
        t = nowSec();
        vision.look(*image, scratch);
        const double cold = nowSec() - t;
        Image other = *image;
        other.hash = "another";
        t = nowSec();
        vision.look(other, scratch);
        printf("%dx%d tokens = %d: decoding %.3fs, %.3fs with the weights, %.3fs without\n", image->cols, image->rows, image->tokens(),
               decode, cold, nowSec() - t);

        const __fp16* e = (const __fp16*)vision.embeddings(*image).host();
        std::vector<float> f(e, e + (size_t)image->tokens() * 2048);
        float most = 0;
        for (const float v : f) most = std::isfinite(v) ? std::max(most, std::fabs(v)) : INFINITY;
        EXPECT_EQ(std::isfinite(most), true);
        EXPECT_EQ(memcmp(e, vision.embeddings(other).host(), f.size() * 2), 0);
        printf("largest value %.2f\n", most);
        write(out + ".rgb", rgb.data(), rgb.size());
        write(out + ".f32", f.data(), f.size() * 4);
        vision.tidy();
        EXPECT_EQ(vision.ready(*image), true);
    }
    return finish("vision");
}
