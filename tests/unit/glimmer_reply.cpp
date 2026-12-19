#include "text/glimmer_reply.h"
#include "expect.h"
#include <algorithm>

static const GlimmerTokens kTokens(1, 2, 3);   // <|start|>, <|message|>, <|eom|>

/// Runs a reply through the parser. Control tokens are written \1, \2 and \3;
/// all other text arrives in pieces of `piece` bytes.
static std::string parse(const std::string& reply, const Json* tools, size_t piece, bool answering = false) {
    std::string reasoning, content, calls;
    GlimmerReplyParser p(kTokens, answering, tools);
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
        "path":{"type":"string"},"n":{"type":"integer"},"list":{"type":"array"}}}}}])");
    auto open = [](const std::string& params) {
        return "<atem:function_calls>\n<atem:invoke name=\"write\">\n" + params + "</atem:invoke>\n</atem:function_calls>";
    };
    auto call = [&](const std::string& params) { return " to=write\2" + open(params); };
    auto param = [](const std::string& k, const std::string& v) { return "<atem:parameter name=\"" + k + "\">" + v + "</atem:parameter>\n"; };
    const std::string next = "\3\1assistant";
    // However the text is cut into pieces, the result is the same.
    for (size_t piece : {1, 2, 3, 7, 1000}) {
        auto run = [&](const std::string& s) { return parse(s, &tools, piece); };
        EXPECT_EQ(run(" to=self\2let me see" + next + " to=user\2Done.\n"), "let me see#Done.#");
        EXPECT_EQ(run("\2no recipient"), "#no recipient#");
        EXPECT_EQ(parse("Hello.", nullptr, piece, true), "#Hello.#");
        EXPECT_EQ(run(" to=self\2hm" + next + " to=commentary\2Sure.\n" + next + call(param("path", "a\"b\n\nc"))),
                  "hm#Sure.#|write{\"path\": \"a\\\"b\\n\\nc\"}");
        EXPECT_EQ(run(call(param("path", "") + param("n", "42"))), "##|write{\"path\": \"\", \"n\": 42}");
        EXPECT_EQ(run(call(param("path", " 007\n") + param("list", "[1,\"x\"]"))), "##|write{\"path\": \" 007\\n\", \"list\": [1, \"x\"]}");
        EXPECT_EQ(run(call(param("path", "x</atem:param> y"))), "##|write{\"path\": \"x</atem:param> y\"}");
        EXPECT_EQ(run(call("") + next + call("")), "##|write{}|write{}");
        EXPECT_EQ(run(" to=write\2<atem:function_calls>\n<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">cut o"), "##|write{\"path\": \"cut o\"}");
        EXPECT_EQ(run(" to=write\2not a call"), "#not a call#");
        EXPECT_EQ(run(" to=se"), "##");
        EXPECT_EQ(parse(call(param("n", "1")), nullptr, piece), "#" + open(param("n", "1")) + "#");
    }
    return finish("glimmer_reply");
}
