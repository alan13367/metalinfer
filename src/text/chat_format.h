#pragma once
#include "text/family.h"
#include "text/prompt.h"
#include "text/reply_parser.h"
#include <memory>

/// How a family of models writes conversations: the prompt, the structure of a
/// reply, and the tokens that end one.
class ChatFormat {
public:
    /// The tokenizer has to outlive it.
    static std::unique_ptr<ChatFormat> create(Family family, const Tokenizer& tokenizer);
    virtual ~ChatFormat() = default;

    /// Renders a conversation up to the start of the next reply, token for token
    /// like the model's own template. effort: xhigh | high | medium | low | off.
    /// tools: an OpenAI `tools` array or null. Message text is encoded as plain
    /// text, so it cannot inject control tokens.
    virtual Prompt render(std::vector<ChatMsg> msgs, const std::string& effort, const Json* tools = nullptr) const = 0;
    /// For the reply to a prompt rendered with the same effort and tools.
    virtual std::unique_ptr<ReplyParser> parser(const std::string& effort, const Json* tools = nullptr) const = 0;
    /// Whether this token ends a reply.
    virtual bool ends(int token) const = 0;
    /// How the model wants its pictures, which have to be opened that way.
    virtual const ImageStyle& pictures() const = 0;
    /// The token that stands for every part of a picture.
    virtual int placeholder() const = 0;

protected:
    explicit ChatFormat(const Tokenizer& tokenizer) : tk(tokenizer) {}
    /// Puts the results of parallel calls in the order of the calls.
    static void sortResults(std::vector<ChatMsg>& msgs);
    const Tokenizer& tk;
};

std::unique_ptr<ChatFormat> qwen4Format(const Tokenizer& tokenizer);
std::unique_ptr<ChatFormat> glimmerFormat(const Tokenizer& tokenizer);
