#include "text/prompt.h"
#include "base/base64.h"
#include "text/unicode.h"
#include <algorithm>

/// The picture of a content part like {"type": "image_url", "image_url": {"url": "data:..."}},
/// where the address may also be the value itself. Null if it is somewhere else.
static std::shared_ptr<const Image> readImage(const Json& part) {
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
                       size == "low" ? Image::kLow : size == "high" ? Image::kHigh : Image::kAuto);
}

/// An OpenAI message `content`: a string or a list of parts.
static void readContent(const Json& c, ChatMsg& m) {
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
                p.image = readImage(part);
                if (!p.image) p.text = "[image omitted: this model server does not download images]";
            } else p.text = "[" + (kind ? kind->str : "attachment") + " omitted: this model server only reads text and images]";
        }
        if (first && !p.image) m.content = p.text;
        else m.more.push_back(p);
        first = false;
    }
}

std::vector<ChatMsg> readMessages(const Json& messages) {
    check(messages.type == Json::Arr && messages.size(), "messages must be a non-empty array");
    std::vector<ChatMsg> out;
    for (const Json& jm : messages.arr) {
        ChatMsg m;
        if (const Json* r = jm.find("role")) m.role = r->asStr();
        check(m.role == "system" || m.role == "developer" || m.role == "user" || m.role == "assistant" || m.role == "tool",
              "unsupported role: " + m.role);
        if (const Json* c = jm.find("content")) readContent(*c, m);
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

Prompt renderPrompt(const Tokenizer& tk, std::vector<ChatMsg> msgs, const std::string& effort, const Json* tools) {
    Prompt p;
    auto text = [&](const std::string& s) { tk.encodePlain(s, p.ids); };
    auto spec = [&](const char* s) { p.ids.push_back(tk.specialId(s)); };
    auto open = [&](const char* role) { spec("<|im_start|>"); text(std::string(role) + "\n"); };
    auto close = [&] { spec("<|im_end|>"); text("\n"); };
    auto show = [&](const ContentPart& part) {
        if (!part.image) return text(part.text);
        spec("<|vision_start|>");
        p.images.push_back({(int)p.ids.size(), part.image});
        p.ids.insert(p.ids.end(), part.image->tokens(), tk.specialId("<|image_pad|>"));
        spec("<|vision_end|>");
    };

    // Results of parallel calls go in the order of the calls.
    for (size_t i = 0; i < msgs.size(); i++) {
        if (msgs[i].role == "developer") msgs[i].role = "system";
        if (msgs[i].role != "assistant" || msgs[i].calls.empty()) continue;
        const auto& calls = msgs[i].calls;
        size_t e = i + 1;
        bool known = true;
        auto index = [&](const ChatMsg& t) {
            size_t k = 0;
            while (k < calls.size() && (t.callId.empty() || calls[k].id != t.callId)) k++;
            return k;
        };
        for (; e < msgs.size() && msgs[e].role == "tool"; e++) known &= index(msgs[e]) < calls.size();
        if (known) std::stable_sort(msgs.begin() + i + 1, msgs.begin() + e, [&](const ChatMsg& a, const ChatMsg& b) { return index(a) < index(b); });
    }

    open("system");
    text("Reasoning effort is set to " + effort + ".");
    if (tools && tools->type == Json::Arr && tools->size()) {
        text("\n\n");
        text("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
             "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (const Json& t : tools->arr) {
            check(t.type == Json::Obj, "unsupported tool spec");
            if (t.has("function") && t.find("type") && t["type"].str == "function") text(jsonDump(t));
            else text("{\"type\": \"function\", \"function\": " + jsonDump(t.has("function") ? t["function"] : t) + "}");
            text("\n");
        }
        text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        spec("<tool_call>");
        text("\n");
        text("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        spec("</tool_call>");
    }
    close();

    size_t lead = 0, lastUser = msgs.size();
    while (lead < msgs.size() && msgs[lead].role == "system") lead++;
    for (size_t i = 0; i < msgs.size(); i++) if (msgs[i].role == "user") lastUser = i;
    for (size_t i = 0; i < msgs.size(); i++) {
        const ChatMsg& m = msgs[i];
        if (i == lead || i == lastUser) p.marks.push_back((int)p.ids.size());
        if (m.role == "system" || m.role == "user" || m.role == "tool") {
            open(m.role.c_str());
            text(m.content);
            for (auto& part : m.more) show(part);
            if (m.role == "tool") text("\n");
            close();
        } else if (m.role == "assistant") {
            open("assistant");
            spec("<think>");
            text(trimWS(m.reasoning));
            spec("</think>");
            // Outer whitespace of the whole content goes, part boundaries stay.
            std::vector<ContentPart> parts = {{m.content}};
            parts.insert(parts.end(), m.more.begin(), m.more.end());
            auto trimmed = [](ContentPart& part, bool left) { return part.image || !(part.text = trimWS(part.text, left, !left)).empty(); };
            for (auto& part : parts) if (trimmed(part, true)) break;
            for (size_t k = parts.size(); k-- > 0;) if (trimmed(parts[k], false)) break;
            for (auto& part : parts) show(part);
            for (auto& c : m.calls) {
                spec("<tool_call>");
                text("\n");
                std::string body = "<function=" + c.name + ">\n";
                for (auto& a : c.args) body += "<parameter=" + a.first + ">\n" + a.second + "\n</parameter>\n";
                text(body + "</function>\n");
                spec("</tool_call>");
            }
            close();
        } else {
            die("unsupported role: " + m.role);
        }
    }
    open("assistant");
    spec("<think>");
    if (effort == "off") spec("</think>");
    return p;
}
