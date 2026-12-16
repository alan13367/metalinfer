#pragma once
#include <string>
#include <vector>

struct LocalModel {
    std::string name;   // of the directory
    std::string path;
};

/// The models on this Mac that the engine can run: under ~/Models, LM Studio's
/// folder and the Hugging Face cache.
std::vector<LocalModel> findModels();

/// Whether the engine can run the model in this directory.
bool isSupported(const std::string& dir);

/// Matches a name, or any part of it that fits only one model; upper and lower
/// case are the same. Throws if none or several fit.
LocalModel pickModel(const std::vector<LocalModel>& models, const std::string& name);

/// The model directory for --model (a path or a name), or with an empty `asked`
/// the default: $QWEN_MLX_MODEL, the one chosen with `use`, or the first found.
std::string resolveModel(const std::string& asked);
