#include "server/chat_request.h"
#include "server/http.h"
#include "server/stop_filter.h"
#include "server/turn_queue.h"
#include "expect.h"
#include <atomic>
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

typedef TurnQueue::Entry Entry;

/// Requests that wait get their first turn in order, and one can leave.
static void turns() {
    TurnQueue q;
    std::vector<int> order;
    TurnQueue::Place first;
    EXPECT_EQ(q.enterAlone(first), true);
    TurnQueue::Place other;
    EXPECT_EQ(q.enterAlone(other), false);
    std::vector<std::thread> t;
    for (int i = 0; i < 3; i++) {
        t.emplace_back([&, i] {
            TurnQueue::Place p;
            if (!q.enter(p, [i] { return i != 1; })) return;   // the second one leaves while waiting
            order.push_back(i);
            q.leave(p);
        });
        usleep(50000);
    }
    usleep(2300000);   // `alive` is asked every two seconds
    q.leave(first);
    for (auto& x : t) x.join();
    EXPECT_EQ(order.size(), 2u);
    EXPECT_EQ(order[0], 0);
    EXPECT_EQ(order[1], 2);
    EXPECT_EQ(q.enterAlone(first), true);
    q.leave(first);
}

/// A long request lets a short one in between and gets its turn back.
static void sharedTurns() {
    TurnQueue q(0.02);
    const auto yes = [] { return true; };
    TurnQueue::Place longer;
    EXPECT_EQ(q.enter(longer, yes), true);
    usleep(30000);
    EXPECT_EQ(q.due(longer), false);   // nobody else is there
    std::atomic<bool> ended{false};
    std::thread shorter([&] {
        TurnQueue::Place p;
        EXPECT_EQ(q.enter(p, yes), true);
        usleep(5000);
        EXPECT_EQ(q.due(p), false);   // its turn is still short
        ended = true;
        q.leave(p);
    });
    const double t0 = nowSec();
    while (!q.due(longer) && nowSec() - t0 < 5) usleep(1000);
    EXPECT_EQ(ended.load(), false);
    EXPECT_EQ(q.pass(longer, yes), true);
    EXPECT_EQ(ended.load(), true);
    shorter.join();
    q.leave(longer);
}

/// The time that a request had the model alone does not count against it later.
static void newcomer() {
    TurnQueue q(0.02);
    const auto yes = [] { return true; };
    TurnQueue::Place longer;
    q.enter(longer, yes);
    usleep(300000);
    std::atomic<bool> stop{false};
    std::atomic<int> asked{0};
    std::thread other([&] {
        TurnQueue::Place p;
        p.entry = [&] { asked++; return Entry::kNow; };
        q.enter(p, yes);
        for (const double t0 = nowSec(); !stop && nowSec() - t0 < 1; usleep(1000)) if (q.due(p)) q.pass(p, yes);
        q.leave(p);
    });
    const double t0 = nowSec();
    while (!q.due(longer) && nowSec() - t0 < 1) usleep(1000);
    const double t1 = nowSec();
    EXPECT_EQ(asked.load(), 1);   // it goes next, and not one chunk later
    q.pass(longer, yes);
    EXPECT_EQ(nowSec() - t1 < 0.15, true);
    stop = true;
    q.leave(longer);
    other.join();
}

/// kLater lets the ones behind it pass, kFull does not.
static void entries() {
    for (const Entry e : {Entry::kLater, Entry::kFull}) {
        TurnQueue q(0.01);
        const auto yes = [] { return true; };
        std::atomic<int> began{0};
        std::atomic<bool> open{false};
        TurnQueue::Place running;
        EXPECT_EQ(q.enter(running, yes), true);
        std::vector<std::thread> t;
        for (int i = 0; i < 2; i++) {
            t.emplace_back([&, i] {
                TurnQueue::Place p;
                if (i == 0) p.entry = [&] { return open ? Entry::kNow : e; };
                q.enter(p, yes);
                began |= 1 << i;
                q.leave(p);
            });
            usleep(20000);
        }
        for (const double t0 = nowSec(); nowSec() - t0 < 0.1; usleep(1000)) if (q.due(running)) q.pass(running, yes);
        EXPECT_EQ(began.load(), e == Entry::kLater ? 2 : 0);
        open = true;
        q.leave(running);
        for (auto& x : t) x.join();
        EXPECT_EQ(began.load(), 3);
    }
}

int main() {
    stopFilter();
    requests();
    http();
    turns();
    sharedTurns();
    newcomer();
    entries();
    return finish("server");
}
