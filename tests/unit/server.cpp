#include "server/chat_request.h"
#include "server/http.h"
#include "server/stop_filter.h"
#include "server/turn_queue.h"
#include "expect.h"
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

static void stopFilter() {
    StopFilter f({"END", "\n\n"});
    EXPECT_EQ(f.push("abE"), "ab");
    EXPECT_EQ(f.push("x E"), "Ex ");
    EXPECT_EQ(f.push("N"), "");
    EXPECT_EQ(f.push("D tail"), "");
    EXPECT_EQ(f.hit(), true);
    EXPECT_EQ(f.finish(), "");
    StopFilter g({"END", ""});
    EXPECT_EQ(g.push("the E"), "the ");
    EXPECT_EQ(g.finish(), "E");
}

static void requests() {
    GenParams d;
    d.sampling.topK = 7;
    auto r = ChatRequest::parse(R"({"messages":[{"role":"user","content":"hi"}],"temperature":0.5,"max_tokens":9,"stream":true,
        "stream_options":{"include_usage":true},"stop":"x","seed":3,"tools":[{"name":"f"}],"reasoning_effort":"minimal","top_p":null})", d, kQwen4Images);
    EXPECT_EQ(r.params.sampling.temperature, 0.5f);
    EXPECT_EQ(r.params.sampling.topK, 7);
    EXPECT_EQ(r.params.sampling.topP, 0.95f);
    EXPECT_EQ(r.params.maxNew, 9);
    EXPECT_EQ(r.params.seed, 3u);
    EXPECT_EQ(r.stream && r.includeUsage, true);
    EXPECT_EQ(r.stop.size(), 1u);
    EXPECT_EQ(r.tools.size(), 1u);
    EXPECT_EQ(r.effort, "low");
    r = ChatRequest::parse(R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"f"}],"tool_choice":"none","chat_template_kwargs":{"enable_thinking":false}})", d, kQwen4Images);
    EXPECT_EQ(r.tools.size(), 0u);
    EXPECT_EQ(r.effort, "off");
    for (const char* bad : {"{}", "[]", "{", R"({"messages":[]})", R"({"messages":[{"role":"wizard","content":"x"}]})"}) EXPECT_THROWS(ChatRequest::parse(bad, d, kQwen4Images));
}

/// Sends raw bytes in two halves and returns what the server side reads.
static HttpRequest receive(const std::string& raw, bool& ok) {
    int s[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, s);
    std::thread client([&] {
        write(s[0], raw.data(), raw.size() / 2);
        usleep(20000);
        write(s[0], raw.data() + raw.size() / 2, raw.size() - raw.size() / 2);
        shutdown(s[0], SHUT_WR);
    });
    HttpRequest r;
    {
        HttpConnection c(s[1]);
        ok = c.read(r);
    }
    client.join();
    close(s[0]);
    return r;
}

static void http() {
    bool ok;
    auto r = receive("POST /v1/x?y=1 HTTP/1.1\r\nHost: a\r\nContent-LENGTH: 5\r\n\r\nhello", ok);
    EXPECT_EQ(ok, true);
    EXPECT_EQ(r.method + r.path + r.body, "POST/v1/xhello");
    r = receive("POST /z HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\nA;x=1\r\n0123456789\r\n0\r\n\r\n", ok);
    EXPECT_EQ(ok, true);
    EXPECT_EQ(r.body, "abc0123456789");
    receive("POST /z HTTP/1.1\r\nContent-Length: 50\r\n\r\nshort", ok);
    EXPECT_EQ(ok, false);
    EXPECT_EQ(errorJson(400, "a\"b"), "{\"error\":{\"message\":\"a\\\"b\",\"type\":\"invalid_request_error\",\"code\":null}}");
}

static void turns() {
    TurnQueue q;
    std::vector<int> order;
    EXPECT_EQ(q.acquire([] { return true; }), true);
    std::vector<std::thread> t;
    for (int i = 0; i < 3; i++) {
        t.emplace_back([&, i] {
            if (!q.acquire([i] { return i != 1; })) return;   // the second one leaves while waiting
            order.push_back(i);
            q.release();
        });
        usleep(50000);
    }
    usleep(2300000);   // `alive` is asked every two seconds
    q.release();
    for (auto& x : t) x.join();
    EXPECT_EQ(order.size(), 2u);
    EXPECT_EQ(order[0], 0);
    EXPECT_EQ(order[1], 2);
}

int main() {
    stopFilter();
    requests();
    http();
    turns();
    return finish("server");
}
