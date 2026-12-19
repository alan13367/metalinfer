#include "text/qwen4_reply.h"
#include "expect.h"

static const Qwen4Tokens kTokens(1, 2, 3);   // </think>, <tool_call>, </tool_call>

/// Runs a reply through the parser. Control tokens are written \1, \2 and \3;
/// all other text arrives in pieces of `piece` bytes.
static std::string parse(const std::string& reply, const Json* tools, size_t piece, bool thinking = false) {
    std::string reasoning, content, calls;
    Qwen4ReplyParser p(kTokens, thinking, tools);
    p.onReasoning = [&](const std::string& s) { reasoning += s; };
    p.onContent = [&](const std::string& s) { content += s; };
    p.onCall = [&](int, const std::string&, const std::string& name) { calls += "|" + name; };
    p.onArgs = [&](int, const std::string& s) { calls += s; };
    for (size_t i = 0; i < reply.size();) {
        if (reply[i] <= 3 && reply[i] > 0) { p.feed(reply[i], "<control>"); i++; continue; }
        const size_t end = std::min(reply.find_first_of("\1\2\3", i), std::min(reply.size(), i + piece));
        p.feed(100, reply.substr(i, end - i));
        i = end;
    }
    p.end();
    return reasoning + "#" + content + "#" + calls;
}

int main() {
    const Json tools = parseJson(R"([{"type":"function","function":{"name":"write","parameters":{"properties":{
        "path":{"type":"string"},"n":{"type":"integer"},"ok":{"type":"boolean"},"maybe":{"type":["integer","null"]},
        "opt":{"anyOf":[{"type":"null"},{"type":"string"}]},"list":{"type":"array"}}}}}])");
    auto call = [](const std::string& params) { return "\2\n<function=write>\n" + params + "</function>\n\3"; };
    auto param = [](const std::string& k, const std::string& v) { return "<parameter=" + k + ">\n" + v + "\n</parameter>\n"; };
    // However the text is cut into pieces, the result is the same.
    for (size_t piece : {1, 2, 3, 7, 1000}) {
        auto run = [&](const std::string& s, bool thinking = false) { return parse(s, &tools, piece, thinking); };
        EXPECT_EQ(run(" hi there \n", false), "#hi there#");
        EXPECT_EQ(run("let me see\1\n\nDone.", true), "let me see#Done.#");
        EXPECT_EQ(run("Sure.\n" + call(param("path", "a\"b\n\nc"))), "#Sure.#|write{\"path\": \"a\\\"b\\n\\nc\"}");
        EXPECT_EQ(run(call(param("path", "") + param("n", "42"))), "##|write{\"path\": \"\", \"n\": 42}");
        EXPECT_EQ(run(call(param("path", "007") + param("opt", "true"))), "##|write{\"path\": \"007\", \"opt\": \"true\"}");
        EXPECT_EQ(run(call(param("ok", "True") + param("maybe", "null"))), "##|write{\"ok\": true, \"maybe\": null}");
        EXPECT_EQ(run(call(param("list", "[1,\"x\"]") + param("n", "many"))), "##|write{\"list\": [1, \"x\"], \"n\": \"many\"}");
        EXPECT_EQ(run(call("") + "\n" + call("")), "##|write{}|write{}");
        EXPECT_EQ(run(call(param("path", "x</parameter> y"))), "##|write{\"path\": \"x</parameter> y\"}");
        // An empty value without its blank line, which models also write.
        EXPECT_EQ(run(call("<parameter=path>\n</parameter>\n")), "##|write{\"path\": \"\"}");
        EXPECT_EQ(run("\2\n<function=write>\n<parameter=path>\ncut o"), "##|write{\"path\": \"cut o\"}");
        EXPECT_EQ(run("\2 not a call\3"), "#<tool_call> not a call#");
        EXPECT_EQ(parse("a\2b", nullptr, piece), "#a<control>b#");
    }
    return finish("reply_parser");
}
