#include "text/chat_format.h"
#include "text/qwen4_reply.h"
#include "text/unicode.h"

namespace {

/// Like the model's own encoding_qwen4.py.
class Qwen4Format final : public ChatFormat {
public:
    explicit Qwen4Format(const Tokenizer& t) : ChatFormat(t), end1(t.specialId("<|im_end|>")), end2(t.specialId("<|endoftext|>")) {}
    Prompt render(std::vector<ChatMsg> msgs, const std::string& effort, const Json* tools) const override;
    std::unique_ptr<ReplyParser> parser(const std::string& effort, const Json* tools) const override {
        return std::make_unique<Qwen4ReplyParser>(Qwen4Tokens(tk), effort != "off", tools);
    }
    bool ends(int token) const override { return token == end1 || token == end2; }
    const ImageStyle& pictures() const override { return kQwen4Images; }
    int placeholder() const override { return tk.specialId("<|image_pad|>"); }

private:
    const int end1, end2;
};

Prompt Qwen4Format::render(std::vector<ChatMsg> msgs, const std::string& asked, const Json* tools) const {
    const std::string effort = asked == "medium" ? "high" : asked;   // it knows no medium
    Prompt p;
    auto text = [&](const std::string& s) { tk.encodePlain(s, p.ids); };
    auto spec = [&](const char* s) { p.ids.push_back(tk.specialId(s)); };
    auto open = [&](const char* role) { spec("<|im_start|>"); text(std::string(role) + "\n"); };
    auto close = [&] { spec("<|im_end|>"); text("\n"); };
    auto show = [&](const ContentPart& part) {
        if (!part.image) return text(part.text);
        spec("<|vision_start|>");
        p.images.push_back({(int)p.ids.size(), part.image});
        p.ids.insert(p.ids.end(), part.image->tokens(), placeholder());
        spec("<|vision_end|>");
    };

    sortResults(msgs);
    for (auto& m : msgs) if (m.role == "developer") m.role = "system";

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

}  // namespace

std::unique_ptr<ChatFormat> qwen4Format(const Tokenizer& tokenizer) { return std::make_unique<Qwen4Format>(tokenizer); }
