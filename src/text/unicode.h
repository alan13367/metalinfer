#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

bool uniIsLetterOrMark(uint32_t cp);
bool uniIsNumber(uint32_t cp);
bool uniIsWS(uint32_t cp);

/// Decodes the code point at byte i of s[0, n). Returns {code point, bytes
/// used}. Invalid bytes yield U+FFFD and use 1 byte.
std::pair<uint32_t, int> utf8Decode(const char* s, size_t n, size_t i);
void utf8Encode(std::string& out, uint32_t cp);

/// Removes Unicode whitespace from the ends of a string.
std::string trimWS(const std::string& s, bool left = true, bool right = true);
