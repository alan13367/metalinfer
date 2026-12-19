#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/// How a family of models wants its pictures.
struct ImageStyle {
    int token;      // pixels a token covers, in each direction
    bool lanczos;   // the filter that resizes them; otherwise bicubic
    /// The size in tokens of a picture of width x height pixels, within `maxPixels`.
    void (*fit)(int width, int height, int maxPixels, int& cols, int& rows);
};
extern const ImageStyle kQwen4Images, kGlimmerImages;

/// What tells one picture from another: the file, and the size the model sees it in.
struct ImageId {
    int rows = 0, cols = 0;   // tokens
    std::string hash;         // SHA-256 of the file
    int tokens() const { return rows * cols; }
    bool operator==(const ImageId&) const = default;
};

/// A picture for the vision tower, which sees it as a grid of tokens. Only
/// pixels() decodes it, and open() the first time it sees a file.
class Image : public ImageId {
public:
    // Most pixels after resizing. The vision tower's time grows faster than
    // that number, and small text gets unreadable when it is too low.
    static constexpr int kLow = 512 * 512, kAuto = 1536 * 1024, kHigh = 2048 * 2048;

    /// Any format macOS can read; throws if it cannot, or if a part is missing. `file` holds its bytes.
    static std::shared_ptr<const Image> open(std::string file, int maxPixels = kAuto, const ImageStyle& style = kQwen4Images);

    /// The resized picture: rows*token lines of cols*token RGB values.
    std::vector<uint8_t> pixels() const;

private:
    std::string file;
    const ImageStyle* style = nullptr;
    int width = 0, height = 0;          // as stored
    int orientation = 1;                // EXIF: how to turn the stored pixels
};

/// A picture in a prompt: its placeholders start at token `at`.
struct ImageSpan {
    int at = 0;
    std::shared_ptr<const Image> image;
    int end() const { return at + image->tokens(); }
};

/// Resizes RGB pixels like the models' own image processors: bicubic or Lanczos,
/// and averaging where it shrinks.
std::vector<uint8_t> resizeRgb(const std::vector<uint8_t>& rgb, int width, int height, int toWidth, int toHeight, bool lanczos = false);
