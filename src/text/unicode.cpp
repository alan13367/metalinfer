#include "text/unicode.h"
#include "text/unicode_case.h"
#include "text/unicode_ranges.h"

/// Category bits (1 letter, 2 mark, 4 number) from the tables in unicode_ranges.h.
static uint8_t uniMask(uint32_t cp) {
    int lo = 0, hi = (int)(sizeof(kUniStart) / sizeof(kUniStart[0])) - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < kUniStart[mid]) hi = mid - 1;
        else if (cp > kUniEnd[mid]) lo = mid + 1;
        else return kUniMask[mid];
    }
    return 0;
}

bool uniIsLetterOrMark(uint32_t cp) { uint8_t m = uniMask(cp); return (m & 3) != 0; }

static int uniCase(uint32_t cp) {
    int lo = 0, hi = (int)(sizeof(kUniCase) / sizeof(kUniCase[0])) - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (cp < kUniCase[mid][0]) hi = mid - 1;
        else if (cp > kUniCase[mid][1]) lo = mid + 1;
        else return (int)kUniCase[mid][2];
    }
    return 0;
}

bool uniIsMark(uint32_t cp) { return (uniMask(cp) & 2) != 0; }
bool uniIsLower(uint32_t cp) { return uniCase(cp) == 1; }
bool uniIsUpper(uint32_t cp) { return uniCase(cp) == 2; }

bool uniIsNumber(uint32_t cp) { return (uniMask(cp) & 4) != 0; }

bool uniIsWS(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

std::pair<uint32_t, int> utf8Decode(const char* s, size_t n, size_t i) {
    uint8_t c = (uint8_t)s[i];
    if (c < 0x80) return {c, 1};
    auto cont = [&](size_t k) { return i + k < n && ((uint8_t)s[i + k] & 0xC0) == 0x80; };
    if ((c & 0xE0) == 0xC0 && cont(1)) {
        uint32_t cp = ((c & 0x1F) << 6) | ((uint8_t)s[i + 1] & 0x3F);
        if (cp >= 0x80) return {cp, 2};
    } else if ((c & 0xF0) == 0xE0 && cont(1) && cont(2)) {
        uint32_t cp = ((c & 0x0F) << 12) | (((uint8_t)s[i + 1] & 0x3F) << 6) | ((uint8_t)s[i + 2] & 0x3F);
        if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) return {cp, 3};
    } else if ((c & 0xF8) == 0xF0 && cont(1) && cont(2) && cont(3)) {
        uint32_t cp = ((c & 0x07) << 18) | (((uint8_t)s[i + 1] & 0x3F) << 12) |
                      (((uint8_t)s[i + 2] & 0x3F) << 6) | ((uint8_t)s[i + 3] & 0x3F);
        if (cp >= 0x10000 && cp <= 0x10FFFF) return {cp, 4};
    }
    return {0xFFFD, 1};
}

void utf8Encode(std::string& out, uint32_t cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
    else { out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
}

std::string trimWS(const std::string& s, bool left, bool right) {
    size_t b = 0, e = s.size();
    while (left && b < e) {
        auto [cp, len] = utf8Decode(s.data(), s.size(), b);
        if (!uniIsWS(cp)) break;
        b += len;
    }
    while (right && e > b) {
        size_t i = e - 1;   // start of the last code point
        while (i > b && ((uint8_t)s[i] & 0xC0) == 0x80) i--;
        auto [cp, len] = utf8Decode(s.data(), s.size(), i);
        (void)len;
        if (!uniIsWS(cp)) break;
        e = i;
    }
    return s.substr(b, e - b);
}
