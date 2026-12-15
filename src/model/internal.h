#pragma once
#include <cstddef>

// Shared by the files that implement Model.
constexpr size_t F = sizeof(float);
constexpr size_t kGdnSlot = (size_t)32 * 128 * 128;   // floats per GDN state
