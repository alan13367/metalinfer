#pragma once
#include "cli/options.h"
#include "model/model.h"
#include "text/tokenizer.h"

/// Sets up the GPU and loads the model named by the options.
void loadModel(Model& m, const Options& o, bool speculate);
/// The file name of the model directory.
std::string modelName(const Options& o);
