// The vision tower of a model alone, which needs 1.5 GB for Qwen4 and 5 GB for
// Muse Glimmer: times it, and writes what vision_reference.py or
// glimmer_vision_reference.py compares with MLX.
//
//   build/tests/vision <model-dir> <picture> <out> [low|auto|high] [repeats]
//
// Writes <out>.rgb, the resized pixels, and <out>.f32, the embeddings.
#include "base/file.h"
#include "expect.h"
#include "glimmer/vision.h"
#include "qwen4/vision.h"
#include "picture.h"
#include "text/family.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>

extern unsigned char kernels_metal[];
extern unsigned int kernels_metal_len;

/// What the towers have in common.
struct Tower {
    std::function<void(const Image&)> look;
    std::function<MBuf(const ImageId&)> embeddings;
    std::function<void()> tidy;
    int width;   // of an embedding
};

static void write(const std::string& path, const void* data, size_t bytes) {
    FILE* f = fopen(path.c_str(), "wb");
    check(f && fwrite(data, 1, bytes, f) == bytes, "cannot write " + path);
    fclose(f);
}

static std::vector<__fp16> rowsOf(const Tower& t, const ImageId& id) {
    const __fp16* e = (const __fp16*)t.embeddings(id).host();
    return {e, e + (size_t)id.tokens() * t.width};
}

static bool allFinite(const std::vector<__fp16>& v) {
    return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

/// What an earlier pass left in the buffers must not matter, whatever the size.
static void testLeftovers(const char* dir, const Vision::Scratch& scratch) {
    const std::pair<int, int> sizes[] = {{9, 8}, {9, 9}, {10, 9}, {11, 9}, {43, 3}, {16, 12}, {31, 21}, {47, 23}};
    for (auto [cols, rows] : sizes) {
        Image image = *Image::open(testPicture(cols, rows, 3));
        EXPECT_EQ(image.cols, cols);
        Vision vision;
        vision.open(dir);
        const Tower t = {{}, [&](const ImageId& id) { return vision.embeddings(id); }, {}, 2048};
        std::vector<__fp16> first;
        for (const float left : {0.0f, NAN}) {
            for (const MBuf& b : {scratch.x, scratch.y, scratch.rest}) std::fill_n((float*)b.host(), b.b.length / 4, left);
            image.hash = left == 0 ? "zeros" : "nans";
            vision.look(image, scratch);
            const std::vector<__fp16> now = rowsOf(t, image);
            EXPECT_EQ(allFinite(now), true);
            if (first.empty()) first = now;
            EXPECT_EQ(now == first, true);
        }
    }
}

/// Sizes around those of the windows and tiles. Every embedding of Muse Glimmer
/// has a mean square of 1.
static void testSizes(const Tower& t) {
    const std::pair<int, int> sizes[] = {{1, 1}, {2, 1}, {9, 9}, {14, 14}, {16, 16}, {17, 15}, {33, 17}, {43, 3}, {3, 43}, {47, 23}};
    for (auto [cols, rows] : sizes) {
        const auto image = Image::open(testPicture(cols, rows, 3), Image::kAuto, kGlimmerImages);
        t.look(*image);
        const std::vector<__fp16> e = rowsOf(t, *image);
        EXPECT_EQ(allFinite(e), true);
        double worst = 0;
        for (int i = 0; i < image->tokens(); i++) {
            double square = 0;
            for (int k = 0; k < t.width; k++) square += (double)e[(size_t)i * t.width + k] * e[(size_t)i * t.width + k];
            worst = std::max(worst, std::abs(square / t.width - 1));
        }
        EXPECT_EQ(worst < 0.01, true);
    }
}

static void measure(const Tower& t, const Image& image, const std::string& out) {
    double at = nowSec();
    const std::vector<uint8_t> rgb = image.pixels();
    const double decode = nowSec() - at;
    at = nowSec();
    t.look(image);
    const double cold = nowSec() - at;
    Image other = image;
    other.hash = "another";
    at = nowSec();
    t.look(other);
    printf("%dx%d tokens = %d: decoding %.3fs, %.3fs with the weights, %.3fs without\n", image.cols, image.rows, image.tokens(),
           decode, cold, nowSec() - at);

    const std::vector<__fp16> e = rowsOf(t, image);
    EXPECT_EQ(allFinite(e), true);
    EXPECT_EQ(e == rowsOf(t, other), true);
    const std::vector<float> f(e.begin(), e.end());
    float most = 0;
    for (const float v : f) most = std::max(most, std::fabs(v));
    printf("largest value %.2f\n", most);
    write(out + ".rgb", rgb.data(), rgb.size());
    write(out + ".f32", f.data(), f.size() * 4);
    t.tidy();
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: vision <model-dir> <picture> <out> [low|auto|high] [repeats]\n"); return 2; }
    const std::string size = argc > 4 ? argv[4] : "auto", dir = argv[1];
    const int repeats = argc > 5 ? atoi(argv[5]) : 1;
    Metal& mt = Metal::get();
    mt.init((const char*)kernels_metal, kernels_metal_len);
    const Family family = familyOfDir(dir);
    check(family != Family::None, "the engine cannot run " + dir);
    const auto image = Image::open(readFile(argv[2]), size == "low" ? Image::kLow : size == "high" ? Image::kHigh : Image::kAuto,
                                   family == Family::Glimmer ? kGlimmerImages : kQwen4Images);
    if (family == Family::Glimmer) {
        const Json config = parseJson(readFile(dir + "/config.json"));
        for (int i = 0; i < repeats; i++) {
            GlimmerVision vision;
            vision.open(dir, config);
            const Tower t = {[&](const Image& p) { vision.look(p); }, [&](const ImageId& id) { return vision.embeddings(id); },
                             [&] { vision.rest(); vision.trim(); }, 6656};
            measure(t, *image, argv[3]);
            if (i == 0) testSizes(t);
            t.tidy();
        }
        return finish("vision");
    }
    const size_t n = Vision::kPatches;
    const Vision::Scratch scratch = {mt.allocNow(n * 1152 * 4), mt.allocNow(n * 1152 * 4), mt.allocNow(n * Vision::kRest * 4)};
    testLeftovers(dir.c_str(), scratch);
    for (int i = 0; i < repeats; i++) {
        Vision vision;
        vision.open(dir);
        const Tower t = {[&](const Image& p) { vision.look(p, scratch); }, [&](const ImageId& id) { return vision.embeddings(id); },
                         [&] { vision.tidy(); }, 2048};
        measure(t, *image, argv[3]);
        EXPECT_EQ(vision.ready(*image), true);
    }
    return finish("vision");
}
