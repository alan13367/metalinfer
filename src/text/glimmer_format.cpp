#include "text/chat_format.h"
#include "text/glimmer_reply.h"
#include "text/unicode.h"
#include <algorithm>
#include <cstring>
#include <ctime>

namespace {

/// Like the model's own chat_template.jinja.
class GlimmerFormat final : public ChatFormat {
public:
    explicit GlimmerFormat(const Tokenizer& t) : ChatFormat(t), end1(t.specialId("<|end_of_text|>")), end2(t.specialId("<|eot|>")) {}
    Prompt render(std::vector<ChatMsg> msgs, const std::string& effort, const Json* tools) const override;
    std::unique_ptr<ReplyParser> parser(const std::string& effort, const Json* tools) const override {
        return std::make_unique<GlimmerReplyParser>(GlimmerTokens(tk), answersAtOnce(effort, tools), tools);
    }
    bool ends(int token) const override { return token == end1 || token == end2; }
    const ImageStyle& pictures() const override { return kGlimmerImages; }
    int placeholder() const override { return tk.specialId(kPatch); }

private:
    static constexpr const char* kPatch = "<|patch|>";
    const int end1, end2;
    /// The model always may reason. Without tools, `off` opens a message to the
    /// user for it; with tools it has to choose the recipient itself.
    static bool answersAtOnce(const std::string& effort, const Json* tools) { return effort == "off" && !(tools && tools->size()); }
};

void replaceAll(std::string& s, const std::string& from, const std::string& to) {
    for (size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size()) s.replace(p, from.size(), to);
}

/// The template breaks up control sequences in text. Here they could not become
/// control tokens anyway, but the model was trained on this spelling.
std::string esc(std::string s) {
    replaceAll(s, "<|", "< |");
    replaceAll(s, "<image>", "< image>");
    replaceAll(s, "<video>", "< video>");
    return s;
}

std::string escHeader(std::string s) {
    s = esc(s);
    replaceAll(s, "\r", " ");
    replaceAll(s, "\n", " ");
    return s;
}

std::string escAttribute(std::string s) {
    s = escHeader(s);
    for (auto [from, to] : {std::pair{"&", "&amp;"}, {"\"", "&quot;"}, {"'", "&#39;"}, {"<", "&lt;"}, {">", "&gt;"}}) replaceAll(s, from, to);
    return s;
}

const Json& functionOf(const Json& tool) {
    check(tool.type == Json::Obj && !(tool.has("type") && tool["type"].asStr() == "namespace"), "unsupported tool spec");
    const Json& f = tool.has("function") ? tool["function"] : tool;
    check(f.has("name"), "a tool has no name");
    return f;
}

std::string toolDefinitions(const Json& tools) {
    std::string s =
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
        "...\n</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string "
        "values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n"
        "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
    for (const Json& t : tools.arr) {
        const Json& f = functionOf(t);
        const Json *d = f.find("description"), *p = f.find("parameters");
        std::string schema = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
        if (p && p->type == Json::Obj && p->size()) {
            schema = jsonDump(*p);
            if (!p->has("additionalProperties")) {
                schema.pop_back();
                schema += ", \"additionalProperties\": false}";
            }
        }
        s += "\n{\"name\": " + esc(jsonStr(f["name"].asStr())) + ", \"description\": " + esc(jsonStr(d ? d->asStr() : "")) + ", \"parameters\": " + esc(schema) + "}";
    }
    return s +
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool "
        "call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than "
        "`example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the "
        "same assistant turn, one per message.";
}

std::string recipients(const Json* tools) {
    const std::string name = tools ? escHeader("[func_name] (e.g., " + functionOf((*tools)[0])["name"].asStr() + ")") : "";
    return std::string("Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user "
        "before or between tool calls.\n") +
        (tools ? "- \"tool\" or \"[tool name]\": the name of the tool to call.\n" : "") +
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's "
        "reply; do not use for pre-tool updates or partial responses.\n"
        "\n# Valid recipients: \"self\", \"commentary\"" + (tools ? ", \"" + name + "\"" : "") + ", \"user\".";
}

Prompt GlimmerFormat::render(std::vector<ChatMsg> msgs, const std::string& effort, const Json* tools) const {
    if (tools && (tools->type != Json::Arr || !tools->size())) tools = nullptr;
    Prompt p;
    auto text = [&](const std::string& s) { tk.encodePlain(s, p.ids); };
    auto spec = [&](const char* s) { p.ids.push_back(tk.specialId(s)); };
    // Like the template, contentOf() marks the place of a picture in the text.
    // Nothing else can look like the mark, because esc() breaks it up.
    std::vector<std::shared_ptr<const Image>> pictures;   // those marked so far, in order
    auto show = [&](const std::string& body) {
        size_t from = 0;
        for (size_t at; (at = body.find(kPatch, from)) != std::string::npos; from = at + strlen(kPatch)) {
            text(body.substr(from, at - from));
            spec("<|image_start|>");
            const std::shared_ptr<const Image>& image = pictures.at(p.images.size());
            p.images.push_back({(int)p.ids.size(), image});
            p.ids.insert(p.ids.end(), image->tokens(), placeholder());
            spec("<|image_end|>");
        }
        text(body.substr(from));
    };
    auto message = [&](const std::string& header, const std::string& body, const char* end) {
        spec("<|start|>");
        text(header);
        spec("<|message|>");
        show(body);
        spec(end);
    };
    auto contentOf = [&](const ChatMsg& m) {
        std::string s = esc(m.content);
        for (auto& part : m.more) {
            s += part.image ? kPatch : esc(part.text);
            if (part.image) pictures.push_back(part.image);
        }
        return s;
    };
    sortResults(msgs);

    std::string instructions;
    size_t first = 0;
    if (msgs.size() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
        instructions = contentOf(msgs[0]);
        for (auto [from, to] : {std::pair{"Reasoning effort", "Reasoning strength"}, {"Reasoning Effort", "Reasoning Strength"},
                                {"reasoning effort", "reasoning strength"}, {"REASONING EFFORT", "REASONING STRENGTH"}}) replaceAll(instructions, from, to);
        first = 1;
    }
    char date[16];
    const time_t now = time(nullptr);
    tm local;
    strftime(date, sizeof date, "%Y-%m-%d", localtime_r(&now, &local));
    std::string sys = "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: " +
                      std::string(date) + ".";
    if (instructions.size()) sys += "\n\n" + instructions;
    if (tools) sys += "\n\n" + toolDefinitions(*tools);
    std::string lower = instructions;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    if (lower.find("reasoning strength:") == std::string::npos)
        sys += fmt("\n\nReasoning strength: %d.", effort == "xhigh" ? 512 : effort == "high" ? 256 : effort == "medium" ? 32 : 8);
    spec("<|begin_of_text|>");
    message("system", sys + "\n\n" + recipients(tools), "<|eot|>");

    size_t lastUser = msgs.size();
    for (size_t i = first; i < msgs.size(); i++) if (msgs[i].role == "user") lastUser = i;
    for (size_t i = first; i < msgs.size(); i++) {
        const ChatMsg& m = msgs[i];
        if (i == first || i == lastUser) p.marks.push_back((int)p.ids.size());
        if (m.role == "system" || m.role == "developer" || m.role == "user") message(m.role, contentOf(m), "<|eot|>");
        else if (m.role == "tool") {
            std::string name = m.callId;
            for (auto& a : msgs) for (auto& c : a.calls) if (c.id.size() && c.id == m.callId) name = c.name;
            check(name.size(), "a tool message has no matching tool_call_id");
            message("tool " + escHeader(name), "<tool_output name=\"" + escAttribute(name) + "\">\n" + contentOf(m) + "\n</tool_output>", "<|eot|>");
        } else if (m.role == "assistant") {
            if (m.reasoning.size()) message("assistant to=self", esc(m.reasoning), "<|eom|>");
            const std::string body = contentOf(m);
            if (m.calls.size()) {
                if (body.size()) message("assistant to=commentary", body, "<|eom|>");
                const bool more = i + 1 < msgs.size() && msgs[i + 1].role == "assistant";
                for (size_t k = 0; k < m.calls.size(); k++) {
                    const ToolCall& c = m.calls[k];
                    std::string s = "<atem:function_calls>\n<atem:invoke name=\"" + escAttribute(c.name) + "\">\n";
                    for (auto& a : c.args) s += "<atem:parameter name=\"" + escAttribute(a.first) + "\">" + esc(a.second) + "</atem:parameter>\n";
                    message("assistant to=" + escHeader(c.name), s + "</atem:invoke>\n</atem:function_calls>", k + 1 < m.calls.size() || more ? "<|eom|>" : "<|eot|>");
                }
            } else if (body.size() || m.reasoning.empty()) message("assistant to=user", body, "<|eot|>");
        } else die("unsupported role: " + m.role);
    }
    spec("<|start|>");
    text(answersAtOnce(effort, tools) ? "assistant to=user" : "assistant");
    if (answersAtOnce(effort, tools)) spec("<|message|>");
    return p;
}

}  // namespace

std::unique_ptr<ChatFormat> glimmerFormat(const Tokenizer& tokenizer) { return std::make_unique<GlimmerFormat>(tokenizer); }
