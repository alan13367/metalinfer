#pragma once
#include "base/json.h"
#include "image/image.h"
#include "text/tokenizer.h"
#include <string>
#include <utility>
#include <vector>

struct ToolCall {
    std::string id, name;
    std::vector<std::pair<std::string, std::string>> args;   // values as they appear in the prompt
};

/// A part of a message: a picture, or else text.
struct ContentPart {
    std::string text;
    std::shared_ptr<const Image> image = {};
};

struct ChatMsg {
    std::string role;                    // system | user | assistant | tool | developer
    std::string content;
    std::string reasoning;               // assistant only
    std::vector<ToolCall> calls = {};    // assistant only
    std::string callId = {};             // tool only
    std::vector<ContentPart> more = {};  // further parts after `content`
};

/// Parses an OpenAI `messages` array. Pictures have to be in it, as data: URLs.
std::vector<ChatMsg> readMessages(const Json& messages);

struct Prompt {
    std::vector<int> ids;
    std::vector<int> marks;   // good places for a state snapshot
    std::vector<ImageSpan> images = {};
};

/// Renders a conversation up to the start of the next reply, token for token
/// like the model's own encoding_qwen4.py.
/// effort: xhigh | high | low | off. tools: an OpenAI `tools` array or null.
/// Message text is encoded as plain text, so it cannot inject control tokens.
Prompt renderPrompt(const Tokenizer& tk, std::vector<ChatMsg> msgs, const std::string& effort, const Json* tools = nullptr);
