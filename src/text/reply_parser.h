#pragma once
#include "base/json.h"
#include "text/tokenizer.h"
#include <functional>
#include <random>
#include <string>

/// The control tokens that structure a reply.
struct ReplyTokens {
    int thinkEnd, callOpen, callClose;
    explicit ReplyTokens(const Tokenizer& tk)
        : thinkEnd(tk.specialId("</think>")), callOpen(tk.specialId("<tool_call>")), callClose(tk.specialId("</tool_call>")) {}
    ReplyTokens(int think, int open, int close) : thinkEnd(think), callOpen(open), callClose(close) {}
};

/// Splits a generated reply into reasoning, answer text and tool calls while it
/// streams. Tool arguments are turned into JSON on the fly; string values are
/// passed on as they grow.
class ReplyParser {
public:
    std::function<void(const std::string& text)> onReasoning, onContent;
    std::function<void(int index, const std::string& id, const std::string& name)> onCall;
    std::function<void(int index, const std::string& json)> onArgs;

    /// tools: the `tools` array of the request, or null to leave calls as text.
    ReplyParser(ReplyTokens tokens, bool thinking, const Json* tools);

    void feed(int token, const std::string& text);
    /// The reply is over; closes a call that was cut off.
    void end();

    bool thinking() const { return thinking_; }
    int calls() const { return calls_; }

private:
    enum State { Text, Head, Params, Value, Done } state_ = Text;
    const ReplyTokens tokens_;
    const Json* tools_;
    const Json* props_ = nullptr;             // parameter schemas of the current call
    bool thinking_;
    bool started_ = false;                    // answer text has begun
    bool isString_ = false, first_ = false;   // current value: is a string / nothing of it read yet
    int calls_ = 0;
    size_t nargs_ = 0;
    std::string kind_;                        // declared type of the current value
    std::string buf_;                         // unparsed text of the current call
    std::string space_;                       // whitespace held back from the answer
    std::mt19937_64 rng_;

    void content(const std::string& text);
    void args(const std::string& json);
    /// Consumes one construct from buf_; false when more text is needed.
    bool advance();
    bool readHead();
    bool readParam();
    bool readValue();
    void finishCall();
};
