#include "base/base64.h"
#include <array>
#include <cstdint>

std::string base64Decode(std::string_view text) {
    static const std::array<int8_t, 256> value = [] {
        std::array<int8_t, 256> v;
        v.fill(-1);
        const std::string_view digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (size_t i = 0; i < digits.size(); i++) v[(uint8_t)digits[i]] = (int8_t)i;
        return v;
    }();
    std::string out;
    out.reserve(text.size() / 4 * 3 + 3);
    uint32_t buf = 0;
    int bits = 0;
    for (const char ch : text) {
        if (ch == '=') break;
        const int v = value[(uint8_t)ch];
        if (v < 0) continue;
        buf = buf << 6 | (uint32_t)v;
        bits += 6;
        if (bits >= 8) { bits -= 8; out += (char)(buf >> bits & 0xFF); }
    }
    return out;
}
