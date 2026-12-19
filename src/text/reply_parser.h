#pragma once
#include "base/json.h"
#include <functional>
#include <random>
#include <string>

/// Splits a generated reply into reasoning, answer text and tool calls while it
/// streams. Tool arguments are turned into JSON on the fly; string values are
/// passed on as they grow.
class ReplyParser {
public:
    std::function<void(const std::string& text)> onReasoning, onContent;
    std::function<void(int index, const std::string& id, const std::string& name)> onCall;
    std::function<void(int index, const std::string& json)> onArgs;

    virtual ~ReplyParser() = default;
    virtual void feed(int token, const std::string& text) = 0;
    /// The reply is over; closes a call that was cut off.
    virtual void end() = 0;
    virtual bool thinking() const = 0;
    int calls() const { return calls_; }

protected:
    /// tools: the `tools` array of the request, or null to leave calls as text.
    explicit ReplyParser(const Json* tools);

    const Json* tools_;

    /// Passes on answer text. Whitespace around the answer is an artefact of the
    /// format: it is held back until more text follows.
    void content(const std::string& text);
    /// Forgets the whitespace held back.
    void dropSpace() { space_.clear(); }

    // A call: its name, then for each argument its key and its value in pieces.
    void beginCall(const std::string& name);
    void beginArg(const std::string& key);
    bool argIsString() const { return isString_; }
    /// More of a string value.
    void argText(const std::string& text) { args(jsonEscape(text)); }
    /// The rest of a value; all of it unless it is a string.
    void endArg(const std::string& text);
    void endCall() { args("}"); }

private:
    const Json* props_ = nullptr;   // parameter schemas of the current call
    bool started_ = false;          // answer text has begun
    bool isString_ = false;
    int calls_ = 0;
    size_t nargs_ = 0;
    std::string kind_;              // declared type of the current value
    std::string space_;             // whitespace held back from the answer
    std::mt19937_64 rng_;

    void args(const std::string& json) { onArgs(calls_ - 1, json); }
};
