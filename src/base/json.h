#pragma once
#include "base/common.h"
#include <cmath>
#include <string>
#include <utility>
#include <vector>

/// A JSON value. Objects keep the order of their keys.
struct Json {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0;
    std::string str;   // a string, or a number as it was written
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    const Json* find(const std::string& k) const {
        if (type != Obj) return nullptr;
        for (auto& kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    const Json& operator[](const std::string& k) const {
        const Json* v = find(k);
        if (!v) die("json: missing key " + k);
        return *v;
    }
    bool has(const std::string& k) const { return find(k) != nullptr; }
    size_t size() const { return type == Arr ? arr.size() : obj.size(); }
    const Json& operator[](size_t i) const { return arr.at(i); }

    double asNum(double d = 0) const { return type == Num ? num : (type == Bool ? (b ? 1 : 0) : d); }
    int asInt(int d = 0) const { return (int)llround(asNum(d)); }
    float asFloat(float d = 0) const { return (float)asNum(d); }
    bool asBool(bool d = false) const { return type == Bool ? b : (type == Num ? num != 0 : d); }
    std::string asStr(const std::string& d = "") const { return type == Str ? str : d; }
    std::vector<int> asInts() const { std::vector<int> o; for (auto& v : arr) o.push_back(v.asInt()); return o; }
};

Json parseJson(const std::string& text);

/// Escapes a string for use between JSON quotes / with the quotes.
std::string jsonEscape(const std::string& s);
std::string jsonStr(const std::string& s);

/// Writes a value exactly like Python's json.dumps(ensure_ascii=False). Tool
/// schemas and arguments are part of the prompt, so the spacing and number
/// format have to match what the model was trained on.
std::string jsonDump(const Json& value);
