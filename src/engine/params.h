#pragma once
#include "engine/sampler.h"
#include <cstdint>

/// How to generate a reply.
struct GenParams {
    SamplingParams sampling;
    int maxNew = 0;        // 0 = up to the end of the context
    int draft = 6;         // most tokens the MTP head may propose per pass, 0 = no drafts at all
    uint64_t seed = 12345;
};
