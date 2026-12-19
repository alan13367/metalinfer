#pragma once
#include "engine/params.h"
#include "text/prompt.h"
#include <string>
#include <vector>

/// A POST /v1/chat/completions body.
struct ChatRequest {
    std::vector<ChatMsg> messages;
    Json tools;                        // null if there are none or they are turned off
    std::string effort;                // as ChatFormat::render() takes it
    GenParams params;
    std::vector<std::string> stop;
    bool stream = false, includeUsage = false;

    /// Throws with a message for the client if the body is unusable. `defaults`
    /// holds what applies to fields the request leaves out; the seed is random.
    /// `pictures`: how the model wants them.
    static ChatRequest parse(const std::string& body, const GenParams& defaults, const ImageStyle& pictures);
};
