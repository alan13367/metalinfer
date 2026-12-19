#pragma once
#include "base/sampling.h"

/// Picks token number `place` of a reply from V logits (V a multiple of 64).
int sampleToken(const float* logits, int V, const Dice& dice, int place);
