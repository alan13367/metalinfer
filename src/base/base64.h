#pragma once
#include <string>
#include <string_view>

/// Decodes base64 up to the padding. Characters that do not belong are skipped.
std::string base64Decode(std::string_view text);
