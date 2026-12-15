#include "text/reply_parser.h"
#include "text/unicode.h"
#include <algorithm>
#include <cmath>

/// Declared type of a parameter, as far as it matters for parsing its value.
static std::string typeOf(const Json& s) {
    const Json* t = s.find("type");
    if (t && t->type == Json::Str) return t->str;
    if (t && t->type == Json::Arr) {
        for (auto& v : t->arr) if (v.str != "null") return v.str;
        return "null";
    }
    for (const char* k : {"anyOf", "oneOf"})
        if (const Json* u = s.find(k)) for (auto& v : u->arr) {
            std::string r = typeOf(v);
            if (r.size() && r != "null") return r;
        }
    if (s.has("properties")) return "object";
    if (s.has("items")) return "array";
    if (const Json* e = s.find("enum")) {
        bool str = e->arr.size() > 0;
        for (auto& v : e->arr) str &= v.type == Json::Str || v.type == Json::Null;
        if (str) return "string";
    }
    return "";
}

/// A complete value of a parameter that is not declared as a string.
static std::string decodeValue(const std::string& raw, const std::string& kind) {
    if (trimWS(raw) == "null") return "null";   // also for nullable types
    if (kind == "boolean") {   // the model sometimes writes Python's True
        std::string t = trimWS(raw);
        std::transform(t.begin(), t.end(), t.begin(), ::tolower);
        if (t == "true" || t == "false") return t;
    }
    try {
        Json v = parseJson(raw);
        const bool ok = kind == "integer" ? v.type == Json::Num && v.num == floor(v.num)
                      : kind == "number" ? v.type == Json::Num
                      : kind == "boolean" ? v.type == Json::Bool
                      : kind == "object" ? v.type == Json::Obj
                      : kind == "array" ? v.type == Json::Arr
                      : kind == "null" ? v.type == Json::Null : true;
        if (ok) return kind == "integer" && v.str.find_first_of(".eE") != std::string::npos ? std::to_string((long long)v.num) : jsonDump(v);
    } catch (...) {}
    return jsonStr(raw);
}

ReplyParser::ReplyParser(ReplyTokens tokens, bool thinking, const Json* tools)
    : tokens_(tokens), tools_(tools && tools->type == Json::Arr && tools->size() ? tools : nullptr),
      thinking_(thinking), rng_(((uint64_t)std::random_device{}() << 32) ^ std::random_device{}()) {}

void ReplyParser::feed(int token, const std::string& text) {
    if (thinking_) {
        if (token == tokens_.thinkEnd) thinking_ = false;
        else if (text.size()) onReasoning(text);
    } else if (state_ == Text) {
        if (tools_ && token == tokens_.callOpen) {
            space_.clear();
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

void ReplyParser::end() {
    if (state_ != Text) finishCall();
}

/// Whitespace around the answer is an artefact of the format: it is held
/// back until more text follows.
void ReplyParser::content(const std::string& piece) {
    std::string t = space_ + piece, body = trimWS(t, !started_, false), kept = trimWS(body, false, true);
    if (kept.empty()) { space_ = started_ ? t : ""; return; }
    started_ = true;
    space_ = body.substr(kept.size());
    onContent(kept);
}

void ReplyParser::args(const std::string& json) { onArgs(calls_ - 1, json); }

bool ReplyParser::advance() {
    switch (state_) {
        case Head: return readHead();
        case Params: return readParam();
        case Value: return readValue();
        default: return false;
    }
}

/// <function=NAME>
bool ReplyParser::readHead() {
    const size_t a = buf_.find("<function="), e = a == std::string::npos ? a : buf_.find('>', a);
    if (e == std::string::npos) return false;
    std::string name = trimWS(buf_.substr(a + 10, e - a - 10));
    buf_.erase(0, e + 1);
    props_ = nullptr;
    for (const Json& t : tools_->arr) {
        const Json& f = t.has("function") ? t["function"] : t;
        const Json* n = f.find("name");
        if (!n || n->str != name) continue;
        if (const Json* ps = f.find("parameters")) props_ = ps->find("properties");
    }
    char id[40];
    snprintf(id, sizeof(id), "call_%016llx%08x", (unsigned long long)rng_(), (unsigned)rng_());
    onCall(calls_++, id, name);
    nargs_ = 0;
    args("{");
    state_ = Params;
    return true;
}

/// <parameter=NAME>, or the end of the call.
bool ReplyParser::readParam() {
    const size_t a = buf_.find("<parameter="), f = buf_.find("</function>");
    if (f < a) { state_ = Done; return false; }
    const size_t e = a == std::string::npos ? a : buf_.find(">\n", a);
    if (e == std::string::npos) return false;
    const std::string key = buf_.substr(a + 11, e - a - 11);
    buf_.erase(0, e + 1);   // keeps the newline, so that an empty value still ends in "\n</parameter>"
    const Json* schema = props_ ? props_->find(key) : nullptr;
    kind_ = schema ? typeOf(*schema) : "";
    isString_ = kind_ == "string";
    args((nargs_++ ? ", " : "") + jsonStr(key) + ": " + (isString_ ? "\"" : ""));
    first_ = true;
    state_ = Value;
    return true;
}

/// The value up to "\n</parameter>".
bool ReplyParser::readValue() {
    static const std::string kEnd = "\n</parameter>";
    if (first_) {
        // buf_ starts with the newline that ends the tag.
        if (buf_.size() < kEnd.size() && kEnd.compare(0, buf_.size(), buf_) == 0) return false;
        if (buf_.compare(0, kEnd.size(), kEnd) != 0) buf_.erase(0, 1);
        first_ = false;
    }
    const size_t e = buf_.find(kEnd);
    if (e != std::string::npos) {
        args(isString_ ? jsonEscape(buf_.substr(0, e)) + "\"" : decodeValue(buf_.substr(0, e), kind_));
        buf_.erase(0, e + kEnd.size());
        state_ = Params;
        return true;
    }
    if (isString_) {   // everything that cannot be the start of the end tag
        size_t keep = std::min(buf_.size(), kEnd.size() - 1);
        while (keep && buf_.compare(buf_.size() - keep, keep, kEnd, 0, keep) != 0) keep--;
        if (buf_.size() > keep) args(jsonEscape(buf_.substr(0, buf_.size() - keep)));
        buf_.erase(0, buf_.size() - keep);
    }
    return false;
}

void ReplyParser::finishCall() {
    if (state_ == Value) args(isString_ ? jsonEscape(buf_) + "\"" : decodeValue(buf_, kind_));
    const bool nameless = state_ == Head;
    if (!nameless) args("}");
    state_ = Text;
    space_.clear();
    if (nameless) content("<tool_call>" + buf_);   // not a call after all: show it rather than lose it
    buf_.clear();
}
