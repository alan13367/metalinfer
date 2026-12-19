#include "image/image.h"
#include "base/common.h"
#include <CommonCrypto/CommonDigest.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_set>

namespace {

/// Releases a Core Foundation object at the end of the scope.
template <class T> struct Ref {
    T p;
    Ref(T x) : p(x) {}
    ~Ref() { if (p) CFRelease(p); }
    Ref(const Ref&) = delete;
    operator T() const { return p; }
};

CGImageSourceRef openSource(const std::string& file) {
    const Ref<CFDataRef> data(CFDataCreateWithBytesNoCopy(nullptr, (const UInt8*)file.data(), (CFIndex)file.size(), kCFAllocatorNull));
    return data ? CGImageSourceCreateWithData(data, nullptr) : nullptr;
}

constexpr int kMinPixels = 65536;                  // smaller pictures are enlarged to this, as in preprocessor_config.json
constexpr long long kMaxStored = 100'000'000;      // pixels of a file that is worth decoding; each takes 11 bytes meanwhile

/// Whether all of the picture is there. ImageIO would draw the part of a file
/// that was cut off without a word.
bool complete(CGImageSourceRef source, const std::string& file) {
    if (file.compare(0, 4, "\x89PNG") == 0 && file.rfind("IEND") == std::string::npos) return false;   // missing rows stay empty
    const Ref<CGImageRef> picture(CGImageSourceCreateImageAtIndex(source, 0, nullptr));
    const Ref<CFDataRef> decoded(picture ? CGDataProviderCopyData(CGImageGetDataProvider(picture)) : nullptr);
    return decoded && CGImageSourceGetStatusAtIndex(source, 0) == kCGImageStatusComplete;
}

/// Weights of the source pixels that make up one target pixel.
struct Taps { int first; std::vector<float> w; };

double cubic(double x) {
    x = std::abs(x);
    const double a = -0.5;
    return x < 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0.0;
}

double lanczos3(double x) {
    if (x == 0) return 1;
    x *= M_PI;
    return std::abs(x) < 3 * M_PI ? 3 * std::sin(x) * std::sin(x / 3) / (x * x) : 0.0;
}

std::vector<Taps> tapsFor(int from, int to, bool lanczos) {
    const auto filter = lanczos ? lanczos3 : cubic;
    const double scale = (double)from / to, wide = std::max(scale, 1.0), support = (lanczos ? 3 : 2) * wide;
    std::vector<Taps> out(to);
    for (int i = 0; i < to; i++) {
        const double center = (i + 0.5) * scale;
        const int first = std::max(0, (int)(center - support + 0.5)), last = std::min(from, (int)(center + support + 0.5));
        Taps& t = out[i];
        t.first = first;
        double sum = 0;
        for (int x = first; x < last; x++) sum += filter((x - center + 0.5) / wide);
        for (int x = first; x < last; x++) t.w.push_back((float)(filter((x - center + 0.5) / wide) / sum));
    }
    return out;
}

void fitQwen4(int width, int height, int maxPixels, int& cols, int& rows) {
    constexpr int S = 32;
    // nearbyint rounds halves to even, like the original's round().
    double h = std::nearbyint((double)height / S), w = std::nearbyint((double)width / S);
    if (h * w * S * S > maxPixels) {
        const double shrink = std::sqrt((double)height * width / maxPixels);
        h = std::max(1.0, std::floor(height / shrink / S));
        w = std::max(1.0, std::floor(width / shrink / S));
    } else if (h * w * S * S < kMinPixels) {
        const double grow = std::sqrt(kMinPixels / ((double)height * width));
        h = std::ceil(height * grow / S);
        w = std::ceil(width * grow / S);
    }
    rows = (int)h;
    cols = (int)w;
}

/// Of the sizes next to the ideal one, the one with the closest aspect ratio.
void fitGlimmer(int width, int height, int maxPixels, int& cols, int& rows) {
    constexpr int S = 28;
    const int most = std::min(4096, maxPixels / (S * S));
    double h = (double)height / S, w = (double)width / S;
    const double ratio = w / h;
    if (h * w > most) {
        h = std::sqrt(most / ratio);
        w = h * ratio;
    }
    rows = std::max(1, (int)std::nearbyint(h));
    cols = std::max(1, (int)std::nearbyint(w));
    double best = INFINITY;
    for (const double r : {std::floor(h), std::ceil(h)}) for (const double c : {std::floor(w), std::ceil(w)}) {
        if (r < 1 || c < 1 || r * c > most) continue;
        const double off = std::abs(r / c - (double)height / width);
        if (off > best || (off == best && r * c < rows * cols)) continue;
        best = off;
        rows = (int)r;
        cols = (int)c;
    }
}

}  // namespace

const ImageStyle kQwen4Images = {32, false, fitQwen4}, kGlimmerImages = {28, true, fitGlimmer};

std::vector<uint8_t> resizeRgb(const std::vector<uint8_t>& rgb, int width, int height, int toWidth, int toHeight, bool lanczos) {
    if (width == toWidth && height == toHeight) return rgb;
    const std::vector<Taps> across = tapsFor(width, toWidth, lanczos), down = tapsFor(height, toHeight, lanczos);
    const size_t line = (size_t)toWidth * 3;
    std::vector<float> wide((size_t)height * line);
    for (int y = 0; y < height; y++)
        for (int x = 0; x < toWidth; x++) {
            const uint8_t* in = &rgb[((size_t)y * width + across[x].first) * 3];
            float r = 0, g = 0, b = 0;
            for (const float w : across[x].w) { r += w * in[0]; g += w * in[1]; b += w * in[2]; in += 3; }
            float* out = &wide[y * line + x * 3];
            out[0] = r; out[1] = g; out[2] = b;
        }
    std::vector<uint8_t> out((size_t)toHeight * line);
    std::vector<float> sum(line);
    for (int y = 0; y < toHeight; y++) {
        std::fill(sum.begin(), sum.end(), 0.0f);
        const float* in = &wide[down[y].first * line];
        for (const float w : down[y].w) {
            for (size_t i = 0; i < line; i++) sum[i] += w * in[i];
            in += line;
        }
        for (size_t i = 0; i < line; i++) out[y * line + i] = (uint8_t)std::clamp(std::nearbyint(sum[i]), 0.0f, 255.0f);
    }
    return out;
}

std::shared_ptr<const Image> Image::open(std::string file, int maxPixels, const ImageStyle& style) {
    const Ref<CGImageSourceRef> source(openSource(file));
    const Ref<CFDictionaryRef> info(source && CGImageSourceGetCount(source) ? CGImageSourceCopyPropertiesAtIndex(source, 0, nullptr) : nullptr);
    check(info, "unreadable image: not a picture, or an unknown format");
    auto number = [&](CFStringRef key, int fallback) {
        int v = fallback;
        const void* n = CFDictionaryGetValue(info, key);
        if (n && CFGetTypeID(n) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)n, kCFNumberIntType, &v);
        return v;
    };
    auto out = std::make_shared<Image>();
    out->width = number(kCGImagePropertyPixelWidth, 0);
    out->height = number(kCGImagePropertyPixelHeight, 0);
    out->orientation = number(kCGImagePropertyOrientation, 1);
    if (out->orientation < 1 || out->orientation > 8) out->orientation = 1;
    int w = out->width, h = out->height;
    check(w > 0 && h > 0, "unreadable image: it has no size");
    check((long long)w * h <= kMaxStored, fmt("the image is too large: %dx%d pixels", w, h));
    check(std::max(w, h) <= 200LL * std::min(w, h), fmt("the image is too narrow: %dx%d pixels", w, h));
    if (out->orientation > 4) std::swap(w, h);
    out->style = &style;
    style.fit(w, h, maxPixels, out->cols, out->rows);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(file.data(), (CC_LONG)file.size(), digest);
    out->hash.assign((const char*)digest, sizeof digest);
    // Decoding takes time, and a conversation brings its pictures along with every request.
    static std::mutex mutex;
    static std::unordered_set<std::string> intact;
    const bool known = [&] { std::lock_guard lock(mutex); return intact.count(out->hash) > 0; }();
    if (!known) {
        check(complete(source, file), "unreadable image: it is damaged or incomplete");
        std::lock_guard lock(mutex);
        if (intact.size() >= 4096) intact.clear();
        intact.insert(out->hash);
    }
    out->file = std::move(file);
    return out;
}

std::vector<uint8_t> Image::pixels() const {
    const Ref<CGImageSourceRef> source(openSource(file));
    const Ref<CGImageRef> picture(source ? CGImageSourceCreateImageAtIndex(source, 0, nullptr) : nullptr);
    check(picture, "unreadable image: it is damaged");
    const int w = (int)CGImageGetWidth(picture), h = (int)CGImageGetHeight(picture);
    check(w == width && h == height, "unreadable image: its size is not what it says");
    std::vector<uint8_t> rgbx((size_t)w * h * 4);
    const Ref<CGColorSpaceRef> srgb(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    const Ref<CGContextRef> canvas(CGBitmapContextCreate(rgbx.data(), w, h, 8, (size_t)w * 4, srgb, (uint32_t)kCGImageAlphaNoneSkipLast | (uint32_t)kCGBitmapByteOrder32Big));
    check(canvas, "cannot decode the image");
    const CGRect all = CGRectMake(0, 0, w, h);
    CGContextSetRGBFillColor(canvas, 1, 1, 1, 1);   // what shows through transparent parts
    CGContextFillRect(canvas, all);
    CGContextSetInterpolationQuality(canvas, kCGInterpolationNone);
    CGContextDrawImage(canvas, all, picture);

    const bool turned = orientation > 4;
    const int W = turned ? h : w, H = turned ? w : h;
    std::vector<uint8_t> rgb((size_t)W * H * 3);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int sx = turned ? y : x, sy = turned ? x : y;   // stored pixel that is shown at x, y
            if (orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8) sx = w - 1 - sx;
            if (orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7) sy = h - 1 - sy;
            std::copy_n(&rgbx[((size_t)sy * w + sx) * 4], 3, &rgb[((size_t)y * W + x) * 3]);
        }
    return resizeRgb(rgb, W, H, cols * style->token, rows * style->token, style->lanczos);
}
