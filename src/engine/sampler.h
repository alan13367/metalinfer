#pragma once
#include <random>

struct SamplingParams {
    float temperature = 1.0f;   // 0 = greedy
    int topK = 20;              // 0 = no limit
    float topP = 0.95f;
    bool greedy = false;
};

/// Picks a token from V logits (V a multiple of 64).
int sampleToken(const float* logits, int V, const SamplingParams& params, std::mt19937_64& rng);
