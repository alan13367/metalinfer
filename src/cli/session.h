#pragma once
#include "cli/options.h"
#include "engine/params.h"
#include "model/model.h"
#include "text/chat_format.h"
#include "text/tokenizer.h"

/// The text side of the model named by the options.
struct TextSide {
    Tokenizer tokenizer;
    std::unique_ptr<ChatFormat> format;
    explicit TextSide(const Options& o);
};

/// Sets up the GPU and loads the model named by the options. `ane`: prefill may
/// use the Neural Engine, which rounds differently once it is ready. Says how
/// long it took unless `quiet`.
std::unique_ptr<Model> loadModel(const Options& o, bool speculate, bool ane = false, bool quiet = false);
/// The options' sampling, completed by the model's generation_config.json.
GenParams genParams(const Options& o);
/// The file name of the model directory.
std::string modelName(const Options& o);
