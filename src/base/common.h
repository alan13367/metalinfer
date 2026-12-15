#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

/// Reports a failure the caller cannot continue from.
[[noreturn]] void die(const std::string& message);
void check(bool ok, const std::string& message);

/// Monotonic clock, in seconds.
double nowSec();

/// printf into a string.
std::string fmt(const char* format, ...) __attribute__((format(printf, 1, 2)));
