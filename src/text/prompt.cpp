#include "text/prompt.h"
#include "base/base64.h"
#include "text/unicode.h"
#include <algorithm>

/// The picture of a content part like {"type": "image_url", "image_url": {"url": "data:..."}},
/// where the address may also be the value itself. Null if it is somewhere else.
static std::shared_ptr<const Image> readImage(const Json& part, const ImageStyle& style) {
    const Json *url = part.find("image_url"), *detail = part.find("detail");
    if (!url) url = part.find("image");
    if (url && url->type == Json::Obj) {
        if (const Json* d = url->find("detail")) detail = d;
        url = url->find("url");
    }
    if (!url || url->str.compare(0, 5, "data:") != 0) return nullptr;
    const std::string mark = ";base64,", size = detail ? detail->asStr() : "";
    const size_t start = url->str.find(mark);
    check(start != std::string::npos, "unreadable image: the data: URL is not base64");
    return Image::open(base64Decode(std::string_view(url->str).substr(start + mark.size())),
                       size == "low" ? Image::kLow : size == "high" ? Image::kHigh : Image::kAuto, style);
}

/// An OpenAI message `content`: a string or a list of parts.
static void readContent(const Json& c, ChatMsg& m, const ImageStyle& style) {
    if (c.type == Json::Str) { m.content = c.str; return; }
    if (c.type != Json::Arr) return;
    bool first = true;
    for (auto& part : c.arr) {
        ContentPart p;
        if (part.type == Json::Str) p.text = part.str;
        else {
            const Json *kind = part.find("type"), *text = part.find("text");
            auto is = [&](const char* what) { return kind && kind->str.find(what) != std::string::npos; };
            if (text && (!kind || is("text"))) p.text = text->str;
            else if (is("image")) {
                p.image = readImage(part, style);
                if (!p.image) p.text = "[image omitted: this model server does not download images]";
            } else p.text = "[" + (kind ? kind->str : "attachment") + " omitted: this model server only reads text and images]";
        }
        if (first && !p.image) m.content = p.text;
        else m.more.push_back(p);
        first = false;
    }
}

std::vector<ChatMsg> readMessages(const Json& messages, const ImageStyle& style) {
    check(messages.type == Json::Arr && messages.size(), "messages must be a non-empty array");
    std::vector<ChatMsg> out;
    for (const Json& jm : messages.arr) {
        ChatMsg m;
        if (const Json* r = jm.find("role")) m.role = r->asStr();
        check(m.role == "system" || m.role == "developer" || m.role == "user" || m.role == "assistant" || m.role == "tool",
              "unsupported role: " + m.role);
        if (const Json* c = jm.find("content")) readContent(*c, m, style);
        const Json* think = jm.find("reasoning_content");
        if (!think || think->type == Json::Null) think = jm.find("reasoning");
        if (think) m.reasoning = think->asStr();
        if (const Json* id = jm.find("tool_call_id")) m.callId = id->asStr();
        const Json* calls = jm.find("tool_calls");
        if (calls) for (const Json& jc : calls->arr) {
            ToolCall call;
            if (const Json* id = jc.find("id")) call.id = id->asStr();
            const Json& f = jc.has("function") ? jc["function"] : jc;
            if (const Json* n = f.find("name")) call.name = n->asStr();
            Json args;
            if (const Json* a = f.find("arguments")) {
                args = *a;
                if (a->type == Json::Str) {
                    // Arguments cut off by a token limit still have to replay.
                    args = Json();
                    if (trimWS(a->str).size()) {
                        try { args = parseJson(a->str); }
                        catch (...) { call.args.push_back({"", a->str}); }
                    }
                }
            }
            for (auto& kv : args.obj) call.args.push_back({kv.first, kv.second.type == Json::Str ? kv.second.str : jsonDump(kv.second)});
            m.calls.push_back(std::move(call));
        }
        out.push_back(std::move(m));
    }
    return out;
}
