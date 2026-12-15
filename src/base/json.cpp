#include "base/json.h"
#include <charconv>
#include <cstdlib>
#include <cstring>

namespace {

struct JsonParser {
    const char* p;
    const char* end;
    explicit JsonParser(const std::string& s) : p(s.data()), end(s.data() + s.size()) {}

    void ws() { while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    [[noreturn]] void fail(const char* m) { die(std::string("json parse: ") + m + " at " + std::to_string(end - p) + " from the end"); }

    Json parse() { ws(); Json v = value(); ws(); if (p != end) fail("trailing data"); return v; }

    Json value() {
        ws();
        if (p >= end) fail("eof");
        char c = *p;
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '"') { Json j; j.type = Json::Str; j.str = string(); return j; }
        if (c == 't') { expect("true"); Json j; j.type = Json::Bool; j.b = true; return j; }
        if (c == 'f') { expect("false"); Json j; j.type = Json::Bool; j.b = false; return j; }
        if (c == 'n') { expect("null"); return Json{}; }
        return number();
    }
    void expect(const char* s) {
        size_t n = strlen(s);
        if ((size_t)(end - p) < n || strncmp(p, s, n) != 0) fail(s);
        p += n;
    }
    Json object() {
        Json j; j.type = Json::Obj; ++p; ws();
        if (p < end && *p == '}') { ++p; return j; }
        while (true) {
            ws();
            if (p >= end || *p != '"') fail("object key");
            std::string k = string();
            ws();
            if (p >= end || *p != ':') fail("colon");
            ++p;
            Json v = value();
            j.obj.emplace_back(std::move(k), std::move(v));
            ws();
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == '}') { ++p; break; }
            fail("object end");
        }
        return j;
    }
    Json array() {
        Json j; j.type = Json::Arr; ++p; ws();
        if (p < end && *p == ']') { ++p; return j; }
        while (true) {
            j.arr.push_back(value());
            ws();
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == ']') { ++p; break; }
            fail("array end");
        }
        return j;
    }
    std::string string() {
        ++p;
        std::string s;
        while (p < end && *p != '"') {
            char c = *p++;
            if (c == '\\') {
                if (p >= end) fail("escape");
                char e = *p++;
                switch (e) {
                    case 'n': s += '\n'; break;
                    case 't': s += '\t'; break;
                    case 'r': s += '\r'; break;
                    case 'b': s += '\b'; break;
                    case 'f': s += '\f'; break;
                    case 'u': {
                        if (end - p < 4) fail("unicode");
                        unsigned v = 0;
                        for (int i = 0; i < 4; i++) {
                            char h = *p++;
                            v <<= 4;
                            if (h >= '0' && h <= '9') v |= h - '0';
                            else if (h >= 'a' && h <= 'f') v |= h - 'a' + 10;
                            else if (h >= 'A' && h <= 'F') v |= h - 'A' + 10;
                            else fail("hex");
                        }
                        if (v >= 0xD800 && v <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            unsigned lo = 0;
                            bool ok = true;
                            for (int i = 0; i < 4; i++) {
                                char h = p[2 + i];
                                lo <<= 4;
                                if (h >= '0' && h <= '9') lo |= h - '0';
                                else if (h >= 'a' && h <= 'f') lo |= h - 'a' + 10;
                                else if (h >= 'A' && h <= 'F') lo |= h - 'A' + 10;
                                else ok = false;
                            }
                            if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                                v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                                p += 6;
                            }
                        }
                        if (v < 0x80) s += (char)v;
                        else if (v < 0x800) { s += (char)(0xC0 | (v >> 6)); s += (char)(0x80 | (v & 0x3F)); }
                        else if (v < 0x10000) { s += (char)(0xE0 | (v >> 12)); s += (char)(0x80 | ((v >> 6) & 0x3F)); s += (char)(0x80 | (v & 0x3F)); }
                        else { s += (char)(0xF0 | (v >> 18)); s += (char)(0x80 | ((v >> 12) & 0x3F)); s += (char)(0x80 | ((v >> 6) & 0x3F)); s += (char)(0x80 | (v & 0x3F)); }
                        break;
                    }
                    case '"': s += '"'; break;
                    case '\\': s += '\\'; break;
                    case '/': s += '/'; break;
                    default: fail("escape char");
                }
            } else s += c;
        }
        if (p >= end) fail("string end");
        ++p;
        return s;
    }
    Json number() {
        const char* s = p;
        if (p < end && (*p == '-' || *p == '+')) ++p;
        while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '-' || *p == '+')) ++p;
        if (s == p) fail("number");
        Json j; j.type = Json::Num;
        j.str.assign(s, p);   // as written
        j.num = strtod(j.str.c_str(), nullptr);
        return j;
    }
};

}  // namespace

Json parseJson(const std::string& text) { return JsonParser(text).parse(); }

std::string jsonEscape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char ch : s) {
        switch (ch) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if ((uint8_t)ch < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (uint8_t)ch);
                    o += buf;
                } else o += ch;
        }
    }
    return o;
}

std::string jsonStr(const std::string& s) { return "\"" + jsonEscape(s) + "\""; }

/// A number as Python prints it after parsing.
static std::string pyNumber(const std::string& raw, double v) {
    if (raw.find_first_of(".eE") == std::string::npos) return raw == "-0" ? "0" : raw;
    char buf[40];
    auto r = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
    std::string t(buf, r.ptr), digits, out;   // [-]d.ddde[+-]xx, shortest digits
    const size_t e = t.find('e');
    int exp = atoi(t.c_str() + e + 1);
    const bool neg = t[0] == '-';
    for (char c : t.substr(0, e)) if (isdigit((uint8_t)c)) digits += c;
    if (exp >= -4 && exp < 16) {
        if (exp < 0) out = "0." + std::string(-exp - 1, '0') + digits;
        else {
            if ((int)digits.size() < exp + 1) digits.resize(exp + 1, '0');
            out = digits.substr(0, exp + 1) + "." + ((int)digits.size() > exp + 1 ? digits.substr(exp + 1) : "0");
        }
    } else {
        out = digits.substr(0, 1) + (digits.size() > 1 ? "." + digits.substr(1) : "") + "e" + (exp < 0 ? "-" : "+") + (abs(exp) < 10 ? "0" : "") + std::to_string(abs(exp));
    }
    return (neg ? "-" : "") + out;
}

static void dump(const Json& j, std::string& o) {
    switch (j.type) {
        case Json::Null: o += "null"; break;
        case Json::Bool: o += j.b ? "true" : "false"; break;
        case Json::Num: o += pyNumber(j.str, j.num); break;
        case Json::Str: o += jsonStr(j.str); break;
        case Json::Arr:
            o += "[";
            for (size_t i = 0; i < j.arr.size(); i++) { if (i) o += ", "; dump(j.arr[i], o); }
            o += "]";
            break;
        case Json::Obj:
            o += "{";
            for (size_t i = 0; i < j.obj.size(); i++) {
                if (i) o += ", ";
                o += jsonStr(j.obj[i].first) + ": ";
                dump(j.obj[i].second, o);
            }
            o += "}";
            break;
    }
}

std::string jsonDump(const Json& value) {
    std::string o;
    dump(value, o);
    return o;
}
