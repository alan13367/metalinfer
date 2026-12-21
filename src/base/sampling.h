#pragma once
#include <cstdint>
#include <utility>

struct SamplingParams {
    float temperature = 1.0f;   // 0 = greedy
    int topK = 20;              // 0 = no limit
    float topP = 0.95f;
    bool greedy = false;
    bool random() const { return !greedy && temperature > 0; }
};

/// Picks tokens at random, with chances given by their logits. The chance lies
/// in noise that depends on the seed, the place in the reply and the token alone
/// (the Gumbel-max trick). So a draft model that picks with the same dice and has
/// similar logits gets the same token, not just one that is as likely.
struct Dice {
    SamplingParams params;
    uint64_t seed = 0;

    /// One of n candidates, sorted from the largest logit down, for the token
    /// number `place` of the reply. Applies temperature and top-p, not top-k.
    int pick(const std::pair<float, int>* top, int n, int place) const;
    /// What pick() compares: the largest score wins. -INFINITY for what top-p
    /// excludes.
    void score(const std::pair<float, int>* top, int n, int place, double* scores) const;
};
