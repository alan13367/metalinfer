#pragma once
#include "text/reply_parser.h"
#include "text/tokenizer.h"

/// The control tokens that structure a reply of Muse Glimmer.
struct GlimmerTokens {
    int start, message, eom;
    explicit GlimmerTokens(const Tokenizer& tk)
        : start(tk.specialId("<|start|>")), message(tk.specialId("<|message|>")), eom(tk.specialId("<|eom|>")) {}
    GlimmerTokens(int start, int message, int eom) : start(start), message(message), eom(eom) {}
};

/// A reply is a row of messages, each with a recipient in its header:
///   assistant to=self<|message|>reasoning<|eom|><|start|>assistant to=user<|message|>answer
/// Every other recipient than self, commentary and user is a tool, and the
/// message one call to it, written as <atem:invoke name="..."> elements.
class GlimmerReplyParser final : public ReplyParser {
public:
    /// answering: the prompt already holds the header of a message to the user.
    GlimmerReplyParser(GlimmerTokens tokens, bool answering, const Json* tools)
        : ReplyParser(tools), tokens_(tokens), state_(answering ? Text : Header), thinking_(!answering) {}

    void feed(int token, const std::string& text) override;
    void end() override;
    bool thinking() const override { return thinking_; }

private:
    enum State { Header, Reasoning, Text, Head, Params, Value, Done };
    const GlimmerTokens tokens_;
    State state_;
    bool thinking_;
    std::string buf_;   // unparsed text of the current header or call

    void openMessage();
    void closeMessage();
    /// Consumes one construct from buf_; false when more text is needed.
    bool advance();
};
