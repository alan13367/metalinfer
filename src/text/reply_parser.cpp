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

ReplyParser::ReplyParser(const Json* tools)
    : tools_(tools && tools->type == Json::Arr && tools->size() ? tools : nullptr),
      rng_(((uint64_t)std::random_device{}() << 32) ^ std::random_device{}()) {}

void ReplyParser::content(const std::string& piece) {
    std::string t = space_ + piece, body = trimWS(t, !started_, false), kept = trimWS(body, false, true);
    if (kept.empty()) { space_ = started_ ? t : ""; return; }
    started_ = true;
    space_ = body.substr(kept.size());
    onContent(kept);
}

void ReplyParser::beginCall(const std::string& name) {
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
}

void ReplyParser::beginArg(const std::string& key) {
    const Json* schema = props_ ? props_->find(key) : nullptr;
    kind_ = schema ? typeOf(*schema) : "";
    isString_ = kind_ == "string";
    args((nargs_++ ? ", " : "") + jsonStr(key) + ": " + (isString_ ? "\"" : ""));
}

void ReplyParser::endArg(const std::string& text) { args(isString_ ? jsonEscape(text) + "\"" : decodeValue(text, kind_)); }
