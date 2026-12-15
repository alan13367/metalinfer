#include "base/common.h"
#include <cstdarg>
#include <cstdio>
#include <ctime>
#include <stdexcept>

void die(const std::string& message) { throw std::runtime_error(message); }

void check(bool ok, const std::string& message) {
    if (!ok) die(message);
}

double nowSec() {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

std::string fmt(const char* format, ...) {
    va_list ap, again;
    va_start(ap, format);
    va_copy(again, ap);
    std::string s((size_t)std::max(0, vsnprintf(nullptr, 0, format, ap)), '\0');
    va_end(ap);
    vsnprintf(s.data(), s.size() + 1, format, again);
    va_end(again);
    return s;
}
