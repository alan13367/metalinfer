#pragma once
#include "engine/sampler.h"
#include <cstdint>

/// How to generate a reply.
struct GenParams {
    SamplingParams sampling;
    int maxNew = 0;        // 0 = up to the end of the context
    int draft = -1;        // most tokens the model may draft per pass, 0 = no drafts at all, -1 = as the model likes
    uint64_t seed = 12345;
};
