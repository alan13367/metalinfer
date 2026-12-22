#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

/// What the banner says.
struct ServerFacts {
    std::string url, model;
    int context = 0;
    double memoryGB = 0;      // 0: the model is not loaded yet
    double idleSec = 0;       // 0: the model stays loaded
    bool open = false;        // other computers can reach it
};

/// What the line about a finished request says.
struct RequestStats {
    int prompt = 0, cached = 0, fresh = 0, completion = 0;
    double prefillSec = 0, decodeSec = 0;
    std::string reason;       // the finish_reason, or "cancelled"
};

/// The server's side of the terminal: a banner, a line per request, and below
/// them a line that follows the request that has the model, or sums up the ones so
/// far. The speeds come first: PP for reading the prompt, GEN for writing the
/// reply. Where nobody watches, as in the log of the service, it writes plain
/// lines instead. Never shows what is in a conversation. Safe from any thread.
class Console {
    enum Phase { kNone, kLoading, kReading, kThinking, kWriting, kCalling };

public:
    /// How far a request has come.
    struct Progress {
    private:
        friend Console;
        Phase phase = kNone;
        int prompt = 0, done = 0, total = 0, tokens = 0;
        double began = 0, firstToken = 0, paused = 0;
        std::vector<std::string> tools;
    };

    /// Live if `out` is a terminal; in colour unless $NO_COLOR is set.
    explicit Console(FILE* out = stderr);
    ~Console();
    Console(const Console&) = delete;
    Console& operator=(const Console&) = delete;

    bool live() const { return live_; }

    void banner(const ServerFacts& f);
    void note(const std::string& text);
    /// A request that was turned down.
    void rejected(const std::string& why);

    // --- the request that has the turn, in this order
    void loading();                           // the weights are being read; also at the start
    void reading(int prompt);
    void progress(int done, int total);       // of the tokens that were not cached; first with 0
    void token(bool thinking);                // one was generated
    void writing();                           // it belongs to the answer
    void calling(const std::string& tool);    // it belongs to a tool call
    void finished(const RequestStats& r);
    void failed(const std::string& why);
    /// Others may have the turn in between. That time does not count, apart from the
    /// `own` seconds of it that the model worked for this request, too.
    Progress pause();
    void resume(const Progress& p, double own = 0);

    std::atomic<int> waiting{0};              // requests that do not have the turn

private:
    FILE* const out;
    bool live_ = false, colour = false;

    std::mutex mutex;   // of everything below
    std::condition_variable changed;
    Progress at;
    bool drawn = false, stop = false;
    int frame = 0;
    struct Sum { long long tokens = 0; double sec = 0; } read, written;   // of all requests, where measurable
    long long promptTokens = 0, cachedTokens = 0;
    int served = 0;
    std::thread painter;

    void enter(Phase p);
    void animate();
    std::string status();
    std::string summary() const;
    std::string speed(const char* label, const char* style, int tokens, double sec) const;
    /// Writes a line above the live one, and the summary if nothing runs.
    void print(const std::string& line);
    std::string paint(const char* style, const std::string& text) const;
    std::string gradient(const std::vector<std::string>& glyphs) const;
};

/// 262144 as 262,144.
std::string grouped(long long n);
/// Text from outside without control characters, which a terminal would obey.
std::string printable(const std::string& text, size_t most = 200);
/// {"a", "b", "b"} as "a, b ×2".
std::string countedNames(const std::vector<std::string>& names);
