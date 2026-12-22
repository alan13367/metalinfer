#pragma once
#include "engine/params.h"
#include "engine/session_cache.h"
#include "text/chat_format.h"
#include "text/tokenizer.h"
#include <functional>
#include <string>
#include <vector>

struct GenResult {
    std::vector<int> ids;
    std::string text;
    bool eos = false, stopped = false;           // ended by the model / by a callback
    int prompt = 0, cached = 0, fresh = 0;       // prompt tokens: all, reused, processed
    double prefillSec = 0, decodeSec = 0;
    int passes = 0, drafted = 0, accepted = 0;   // speculative decoding counters
    int copied = 0;                              // accepted ones that repeated the context
};

struct GenHooks {
    /// Every token with the text it completes (empty inside a split UTF-8
    /// character). A last call with id -1 may bring leftover text. Returning
    /// false ends the generation.
    std::function<bool(int tok, const std::string& piece)> token;
    /// Before the prefill, with 0 and the number of tokens that were not cached,
    /// then after each new picture and every two to three seconds. Returning false
    /// then ends it.
    std::function<bool(int done, int total)> progress;
    /// To share the model with other requests.
    SessionCache::Relay relay;
};

/// Answers a prompt, reusing cached conversations.
GenResult generate(Model& m, SessionCache& cache, const Tokenizer& tk, const ChatFormat& format, const Prompt& prompt, const GenParams& gp, const GenHooks& on = {});
