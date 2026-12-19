#include "text/glimmer_reply.h"
#include "text/unicode.h"
#include <algorithm>
#include <cstring>

void GlimmerReplyParser::feed(int token, const std::string& text) {
    if (token == tokens_.start) { closeMessage(); return; }
    if (token == tokens_.eom) { closeMessage(); return; }
    if (token == tokens_.message && state_ == Header) { openMessage(); return; }
    switch (state_) {
        case Reasoning: if (text.size()) onReasoning(text); break;
        case Text: content(text); break;
        case Header: buf_ += text; break;
        default:
            buf_ += text;
            while (advance()) {}
    }
}

void GlimmerReplyParser::end() {
    // A header without its message: nothing anyone should see.
    closeMessage();
}

void GlimmerReplyParser::openMessage() {
    const size_t at = buf_.find("to=");
    const std::string to = at == std::string::npos ? "user" : trimWS(buf_.substr(at + 3));
    buf_.clear();
    thinking_ = to == "self";
    if (thinking_) state_ = Reasoning;
    else if (!tools_ || to == "user" || to == "commentary") state_ = Text;
    else {
        dropSpace();
        state_ = Head;
    }
}

void GlimmerReplyParser::closeMessage() {
    if (state_ == Value) endArg(buf_);
    if (state_ == Value || state_ == Params || state_ == Done) endCall();
    if (state_ == Head) content(buf_);   // not a call after all: show it rather than lose it
    buf_.clear();
    state_ = Header;
}

/// Undoes the escapes of an attribute.
static std::string unescape(std::string s) {
    static const std::pair<const char*, const char*> kEscapes[] = {{"&lt;", "<"}, {"&gt;", ">"}, {"&quot;", "\""}, {"&#39;", "'"}, {"&amp;", "&"}};
    for (auto& [from, to] : kEscapes)
        for (size_t p = 0; (p = s.find(from, p)) != std::string::npos; p++) s.replace(p, strlen(from), to);
    return s;
}

bool GlimmerReplyParser::advance() {
    static const std::string kInvoke = "<atem:invoke name=\"", kParam = "<atem:parameter name=\"", kEnd = "</atem:parameter>";
    if (state_ == Head || state_ == Params) {
        const std::string& tag = state_ == Head ? kInvoke : kParam;
        const size_t a = buf_.find(tag), over = state_ == Params ? buf_.find("</atem:invoke>") : std::string::npos;
        if (over < a) { state_ = Done; return false; }
        const size_t e = a == std::string::npos ? a : buf_.find("\">", a + tag.size());
        if (e == std::string::npos) return false;
        const std::string name = unescape(buf_.substr(a + tag.size(), e - a - tag.size()));
        buf_.erase(0, e + 2);
        if (state_ == Head) beginCall(name);
        else beginArg(name);
        state_ = state_ == Head ? Params : Value;
        return true;
    }
    if (state_ != Value) return false;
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
