#pragma once
#include "text/reply_parser.h"
#include "text/tokenizer.h"

/// The control tokens that structure a reply of Qwen4.
struct Qwen4Tokens {
    int thinkEnd, callOpen, callClose;
    explicit Qwen4Tokens(const Tokenizer& tk)
        : thinkEnd(tk.specialId("</think>")), callOpen(tk.specialId("<tool_call>")), callClose(tk.specialId("</tool_call>")) {}
    Qwen4Tokens(int think, int open, int close) : thinkEnd(think), callOpen(open), callClose(close) {}
};

/// Replies like: reasoning</think>answer<tool_call><function=NAME><parameter=KEY>...
class Qwen4ReplyParser final : public ReplyParser {
public:
    Qwen4ReplyParser(Qwen4Tokens tokens, bool thinking, const Json* tools) : ReplyParser(tools), tokens_(tokens), thinking_(thinking) {}

    void feed(int token, const std::string& text) override;
    void end() override;
    bool thinking() const override { return thinking_; }

private:
    enum State { Text, Head, Params, Value, Done } state_ = Text;
    const Qwen4Tokens tokens_;
    bool thinking_;
    bool first_ = false;   // nothing of the current value has been read yet
    std::string buf_;      // unparsed text of the current call

    /// Consumes one construct from buf_; false when more text is needed.
    bool advance();
    bool readHead();
    bool readParam();
    bool readValue();
    void finishCall();
};
