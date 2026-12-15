#pragma once
#include "engine/sampler.h"
#include <cstdint>

/// How to generate a reply.
struct GenParams {
    SamplingParams sampling;
    int maxNew = 0;        // 0 = up to the end of the context
    int draft = 2;         // tokens proposed by the MTP head per pass, 0 = off
    uint64_t seed = 12345;
};
