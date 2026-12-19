#include "text/qwen4_reply.h"
#include "text/unicode.h"
#include <algorithm>

void Qwen4ReplyParser::feed(int token, const std::string& text) {
    if (thinking_) {
        if (token == tokens_.thinkEnd) thinking_ = false;
        else if (text.size()) onReasoning(text);
    } else if (state_ == Text) {
        if (tools_ && token == tokens_.callOpen) {
            dropSpace();
            buf_.clear();
            state_ = Head;
        } else content(text);
    } else if (token == tokens_.callClose) {
        finishCall();
    } else {
        buf_ += text;
        while (advance()) {}
    }
}

void Qwen4ReplyParser::end() {
    if (state_ != Text) finishCall();
}

bool Qwen4ReplyParser::advance() {
    switch (state_) {
        case Head: return readHead();
        case Params: return readParam();
        case Value: return readValue();
        default: return false;
    }
}

/// <function=NAME>
bool Qwen4ReplyParser::readHead() {
    const size_t a = buf_.find("<function="), e = a == std::string::npos ? a : buf_.find('>', a);
    if (e == std::string::npos) return false;
    std::string name = trimWS(buf_.substr(a + 10, e - a - 10));
    buf_.erase(0, e + 1);
    beginCall(name);
    state_ = Params;
    return true;
}

/// <parameter=NAME>, or the end of the call.
bool Qwen4ReplyParser::readParam() {
    const size_t a = buf_.find("<parameter="), f = buf_.find("</function>");
    if (f < a) { state_ = Done; return false; }
    const size_t e = a == std::string::npos ? a : buf_.find(">\n", a);
    if (e == std::string::npos) return false;
    const std::string key = buf_.substr(a + 11, e - a - 11);
    buf_.erase(0, e + 1);   // keeps the newline, so that an empty value still ends in "\n</parameter>"
    beginArg(key);
    first_ = true;
    state_ = Value;
    return true;
}

/// The value up to "\n</parameter>".
bool Qwen4ReplyParser::readValue() {
    static const std::string kEnd = "\n</parameter>";
    if (first_) {
        // buf_ starts with the newline that ends the tag.
        if (buf_.size() < kEnd.size() && kEnd.compare(0, buf_.size(), buf_) == 0) return false;
        if (buf_.compare(0, kEnd.size(), kEnd) != 0) buf_.erase(0, 1);
        first_ = false;
    }
    const size_t e = buf_.find(kEnd);
    if (e != std::string::npos) {
        endArg(buf_.substr(0, e));
        buf_.erase(0, e + kEnd.size());
        state_ = Params;
        return true;
    }
    if (argIsString()) {   // everything that cannot be the start of the end tag
        size_t keep = std::min(buf_.size(), kEnd.size() - 1);
        while (keep && buf_.compare(buf_.size() - keep, keep, kEnd, 0, keep) != 0) keep--;
        if (buf_.size() > keep) argText(buf_.substr(0, buf_.size() - keep));
        buf_.erase(0, buf_.size() - keep);
    }
    return false;
}

void Qwen4ReplyParser::finishCall() {
    if (state_ == Value) endArg(buf_);
    const bool nameless = state_ == Head;
    if (!nameless) endCall();
    state_ = Text;
    dropSpace();
    if (nameless) content("<tool_call>" + buf_);   // not a call after all: show it rather than lose it
    buf_.clear();
}
