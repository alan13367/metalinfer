#pragma once
#include "base/json.h"

/// The kinds of models the engine can run.
enum class Family { None, Qwen4, Glimmer };

/// Reads a checkpoint's config.json. None if the engine has no kernels for this
/// architecture, size or quantisation.
Family familyOf(const Json& config);
/// The same for a model directory; None if there is no readable config.json.
Family familyOfDir(const std::string& dir);

/// Whether `config` is a DFlash-2 draft model for the Glimmer checkpoint `target`.
bool isGlimmerDraft(const Json& config, const Json& target);
