#include "server/console.h"
#include "expect.h"
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <unistd.h>
#include <util.h>

static int count(const std::string& s, const std::string& what) {
    int n = 0;
    for (size_t p = 0; (p = s.find(what, p)) != std::string::npos; p += what.size()) n++;
    return n;
}

static const RequestStats kStats{.prompt = 4772, .cached = 1000, .fresh = 3772, .completion = 573, .prefillSec = 2, .decodeSec = 3, .reason = "tool_calls"};

/// One request from start to end.
static void serveOne(Console& c, const RequestStats& r) {
    c.reading(r.prompt);
    c.progress(0, r.fresh);
    c.progress(r.fresh / 2, r.fresh);
    usleep(250000);   // a few frames
    for (int i = 0; i < 20; i++) c.token(true);
    const Console::Progress mine = c.pause();   // another request in between, which fails
    c.reading(5);
    c.failed("other");
    c.resume(mine);
    c.calling("evil\033[2J\xC2\x9B" "1m");
    c.token(false);
    usleep(250000);
    c.finished(r);
}

/// Where nobody watches: the lines of the log.
static void plain() {
    FILE* f = tmpfile();
    {
        Console c(f);
        EXPECT_EQ(c.live(), false);
        c.loading();
        c.banner({.url = "http://localhost:1/v1", .model = "M", .context = 4096});
        serveOne(c, kStats);
        c.rejected("bad\nrequest");
        c.failed("broken");
    }
    rewind(f);
    char s[4096];
    const std::string got(s, fread(s, 1, sizeof s, f));
    fclose(f);
    EXPECT_EQ(got, std::string("[serve] http://localhost:1/v1 (model M, context 4096)\n"
                               "[serve] error: other\n"
                               "[serve] prompt 4772 (1000 cached, 3772 new in 2.0s = 1886 tok/s) | 573 tok in 3.0s = 191 tok/s | tool_calls\n"
                               "[serve] rejected: bad request\n"
                               "[serve] error: broken\n"));
}

/// What `use` makes a console write to a terminal.
static std::string inTerminal(bool colour, const std::function<void(Console&)>& use) {
    setenv("TERM", "xterm-256color", 1);
    if (colour) unsetenv("NO_COLOR");
    else setenv("NO_COLOR", "1", 1);
    int master, slave;
    EXPECT_EQ(openpty(&master, &slave, nullptr, nullptr, nullptr), 0);
    std::string got;
    std::thread reader([&] {
        char s[4096];
        for (ssize_t n; (n = read(master, s, sizeof s)) > 0;) got.append(s, (size_t)n);
    });
    FILE* f = fdopen(slave, "w");
    {
        Console c(f);
        EXPECT_EQ(c.live(), true);
        use(c);
    }
    fclose(f);
    reader.join();
    close(master);
    return got;
}

static void twoRequests(Console& c) {
    c.loading();
    c.banner({.url = "http://localhost:1/v1", .model = "M", .context = 262144, .memoryGB = 22.9, .idleSec = 1800});
    serveOne(c, kStats);
    serveOne(c, {.prompt = 100, .cached = 99, .fresh = 1, .completion = 2, .prefillSec = 0.01, .decodeSec = 0.01, .reason = "stop"});
}

static void live() {
    const std::string s = inTerminal(false, twoRequests);
    EXPECT_EQ(s.find("262,144 tokens") != std::string::npos, true);
    EXPECT_EQ(s.find("PP  1,886 tok/s  GEN    191 tok/s    4,772 in,  20% cached     573 out  5.0 s  → evil?[2J?1m") != std::string::npos, true);
    EXPECT_EQ(s.find("50%") != std::string::npos, true);                // the bar
    EXPECT_EQ(s.find("average of 2 requests") != std::string::npos, true);
    EXPECT_EQ(s.find("PP      –        GEN      –      ") != std::string::npos, true);   // too few tokens to tell
    EXPECT_EQ(count(s, "\033[2J") + count(s, "\xC2\x9B"), 0);            // the tool's name cannot control the terminal
    EXPECT_EQ(count(s, "\033[0m"), 0);                                  // NO_COLOR
    EXPECT_EQ(count(s, "\033[?7l"), count(s, "\033[?7h"));                // line wrap is always on again
    EXPECT_EQ(count(inTerminal(true, twoRequests), "\033[0m") > 20, true);
}

/// The live speed while every pass is handed in: 4 tokens in 20 ms of the model's time
/// are 200 tok/s, however long the others had it in between.
static void sharedPasses() {
    std::string s = inTerminal(false, [](Console& c) {
        c.reading(100);
        c.token(true);
        for (int i = 0; i < 25; i++) {
            const Console::Progress mine = c.pause();
            usleep(30000);
            if (i == 12) c.note("in a pass");
            c.resume(mine, 0.02);
            for (int t = 0; t < 4; t++) c.token(true);
        }
    });
    s.erase(std::remove(s.begin(), s.end(), ','), s.end());   // of the thousands
    int most = 0, seen = 0;
    for (size_t p = 0; (p = s.find("GEN", p)) != std::string::npos; p += 3) {
        const int speed = atoi(s.c_str() + p + 3);   // 0 for the dash
        most = std::max(most, speed);
        seen += speed > 0;
    }
    EXPECT_EQ(seen > 2, true);
    EXPECT_EQ(most > 100 && most <= 200, true);
    EXPECT_EQ(count(s, "ready"), 0);   // it is at work during a pass, too
}

int main() {
    EXPECT_EQ(grouped(0), "0");
    EXPECT_EQ(grouped(999), "999");
    EXPECT_EQ(grouped(1000), "1,000");
    EXPECT_EQ(grouped(1234567), "1,234,567");
    EXPECT_EQ(grouped(-1234), "-1,234");
    EXPECT_EQ(grouped(-123), "-123");
    EXPECT_EQ(printable("a\tb\x7F é"), "a b? é");
    EXPECT_EQ(printable("ééé", 3), "éé…");
    EXPECT_EQ(countedNames({}), "");
    EXPECT_EQ(countedNames({"a", "b", "a"}), "a ×2, b");
    plain();
    live();
    sharedPasses();
    return finish("console");
}
