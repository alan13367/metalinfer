#include "image/image.h"
#include "base/base64.h"
#include "expect.h"
#include "picture.h"
#include "text/prompt.h"
#include <algorithm>

static std::string fitted(int width, int height, int maxPixels, const ImageStyle& style = kQwen4Images) {
    int cols, rows;
    style.fit(width, height, maxPixels, cols, rows);
    return std::to_string(cols) + "x" + std::to_string(rows);
}

static void sizes() {   // the expected ones are from the models' own image processors
    EXPECT_EQ(fitted(1920, 1080, Image::kAuto), "52x29");
    EXPECT_EQ(fitted(1920, 1080, Image::kHigh), "60x34");
    EXPECT_EQ(fitted(900, 700, Image::kAuto), "28x22");
    EXPECT_EQ(fitted(1, 1, Image::kAuto), "8x8");
    EXPECT_EQ(fitted(100, 20000, Image::kLow), "1x226");
    EXPECT_EQ(fitted(80, 48, Image::kAuto), "11x7");
    EXPECT_EQ(fitted(1920, 1080, Image::kAuto, kGlimmerImages), "59x33");
    EXPECT_EQ(fitted(1920, 1080, Image::kHigh, kGlimmerImages), "69x39");
    EXPECT_EQ(fitted(900, 700, Image::kAuto, kGlimmerImages), "32x25");
    EXPECT_EQ(fitted(4000, 3000, Image::kHigh, kGlimmerImages), "73x55");
    EXPECT_EQ(fitted(10, 12, Image::kAuto, kGlimmerImages), "1x1");
    EXPECT_EQ(fitted(100, 20000, Image::kLow, kGlimmerImages), "1x258");
    EXPECT_EQ(fitted(42, 42, Image::kAuto, kGlimmerImages), "2x2");   // of two that fit as well, the larger
}

static void resizing() {
    const std::vector<uint8_t> flat(40 * 30 * 3, 77);
    const auto same = resizeRgb(flat, 40, 30, 64, 64);
    EXPECT_EQ(same.size(), 64u * 64 * 3);
    EXPECT_EQ(std::count(same.begin(), same.end(), 77), 64 * 64 * 3);
    std::vector<uint8_t> lines(64 * 64 * 3);   // thin black and white lines average out
    for (size_t i = 0; i < lines.size(); i++) lines[i] = i / 3 % 2 ? 255 : 0;
    const auto grey = resizeRgb(lines, 64, 64, 16, 16);
    EXPECT_EQ(std::abs(grey[(8 * 16 + 8) * 3] - 127) <= 2, true);
    const auto flatToo = resizeRgb(flat, 40, 30, 64, 20, true);
    EXPECT_EQ(std::count(flatToo.begin(), flatToo.end(), 77), 64 * 20 * 3);
}

static const std::string kPng = base64Decode(   // two red pixels above two blue ones
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEUlEQVR4nGP4z8AARAxg8j8AG/ID/fPnS7EAAAAASUVORK5CYII=");

static void files() {
    const std::string file = testPicture(9, 8, 1);
    const auto image = Image::open(file);
    EXPECT_EQ(image->cols, 9);
    EXPECT_EQ(image->rows, 8);
    const auto rgb = image->pixels();
    EXPECT_EQ(rgb.size(), 9u * 8 * 32 * 32 * 3);
    EXPECT_EQ(std::string(rgb.begin(), rgb.end()) == file.substr(file.size() - rgb.size()), true);
    EXPECT_EQ(*image == *Image::open(file), true);
    EXPECT_EQ(*image == *Image::open(testPicture(9, 8, 2)), false);
    EXPECT_EQ(*image == *Image::open(file, 65536), false);   // the same file in another size
    EXPECT_THROWS(Image::open(""));
    EXPECT_THROWS(Image::open("not a picture"));
    EXPECT_THROWS(Image::open(kPng.substr(0, kPng.size() - 12)));   // the end is missing
    EXPECT_EQ(Image::open(kPng)->tokens(), 64);
    EXPECT_THROWS(Image::open(tiffFile(1000, 4, [](int, int) { return 0; })));   // too narrow
}

static void orientations() {
    // Where the stored top left corner is shown: left or right, top or bottom.
    const char* corner[] = {"", "left top", "right top", "right bottom", "left bottom", "left top", "right top", "right bottom", "left bottom"};
    for (int o = 1; o <= 8; o++) {
        const auto image = Image::open(tiffFile(384, 256, [](int x, int y) { return x < 192 && y < 128 ? 0xFF0000 : 0x0000FF; }, o));
        EXPECT_EQ(image->cols, o > 4 ? 8 : 12);
        const auto rgb = image->pixels();
        const int w = image->cols * 32, h = image->rows * 32;
        std::string at;
        for (const bool right : {false, true}) for (const bool bottom : {false, true})
            if (rgb[((size_t)(bottom ? h - 9 : 8) * w + (right ? w - 9 : 8)) * 3] > 200) at += std::string(right ? "right " : "left ") + (bottom ? "bottom" : "top");
        EXPECT_EQ(at, corner[o]);
    }
}

static std::string base64(const std::string& data) {
    const char* digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < data.size(); i += 3) {
        uint32_t v = 0;
        for (size_t k = 0; k < 3; k++) v = v << 8 | (i + k < data.size() ? (uint8_t)data[i + k] : 0);
        for (size_t k = 0; k < 4; k++) out += i + k <= data.size() ? digits[v >> (18 - 6 * k) & 63] : '=';
    }
    return out;
}

static void messages() {
    EXPECT_EQ(base64Decode("aGVs\nbG8="), "hello");
    EXPECT_EQ(base64Decode(base64("any bytes\xff")), "any bytes\xff");
    const std::string url = "data:image/tiff;base64," + base64(testPicture(30, 20, 1));
    auto parse = [](const std::string& content, const ImageStyle& style = kQwen4Images) {
        return readMessages(parseJson("[{\"role\":\"user\",\"content\":" + content + "}]"), style).at(0);
    };
    auto tokens = [](const ContentPart& p) { return p.image ? p.image->tokens() : 0; };

    ChatMsg m = parse(R"([{"type":"image_url","image_url":{"url":")" + url + R"("}},{"type":"text","text":"What is it?"}])");
    EXPECT_EQ(m.content, "");
    EXPECT_EQ(m.more.size(), 2u);
    EXPECT_EQ(tokens(m.more[0]), 600);
    EXPECT_EQ(m.more[1].text, "What is it?");
    m = parse(R"([{"type":"text","text":"A"},{"type":"image_url","image_url":{"url":")" + url + R"(","detail":"low"}},{"type":"input_image","image_url":")" + url + R"("}])");
    EXPECT_EQ(m.content, "A");
    EXPECT_EQ(tokens(m.more[0]), 19 * 13);
    EXPECT_EQ(tokens(m.more[1]), 600);
    m = parse(R"([{"type":"image_url","image_url":{"url":")" + url + R"("}}])", kGlimmerImages);
    EXPECT_EQ(tokens(m.more[0]), 35 * 23);
    EXPECT_EQ(m.more[0].image->pixels().size(), 35u * 23 * 28 * 28 * 3);
    m = parse(R"([{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}])");   // is not fetched
    EXPECT_EQ(m.content, "[image omitted: this model server does not download images]");
    EXPECT_EQ(m.more.size(), 0u);
    m = parse(R"([{"type":"input_audio","input_audio":{"data":"AAAA"}}])");
    EXPECT_EQ(m.content, "[input_audio omitted: this model server only reads text and images]");
    EXPECT_THROWS(parse(R"([{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}])"));
    EXPECT_THROWS(parse(R"([{"type":"image_url","image_url":{"url":"data:image/png,AAAA"}}])"));
}

int main() {
    sizes();
    resizing();
    files();
    orientations();
    messages();
    return finish("image");
}
