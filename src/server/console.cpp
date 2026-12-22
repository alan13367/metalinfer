#include "server/console.h"
#include "base/common.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <unistd.h>

// The terminal's own colours, which fit light and dark themes.
static const char *kBold = "1", *kDim = "2", *kRed = "31", *kGreen = "32", *kYellow = "33", *kBlue = "34", *kMagenta = "35", *kCyan = "36";
static constexpr int kGradient[] = {135, 99, 63, 69, 33, 39, 38, 37};   // violet to teal, of the 256 colours
static constexpr int kBar = 24;
static constexpr int kMeasurable = 32, kMeasurableOut = 8;   // fewer tokens say nothing about speed

std::string grouped(long long n) {
    std::string s = std::to_string(n);
    for (int i = (int)s.size() - 3; i > (n < 0); i -= 3) s.insert((size_t)i, ",");
    return s;
}

std::string printable(const std::string& text, size_t most) {
    std::string s;
    for (size_t i = 0; i < text.size(); i++) {
        const unsigned char c = (unsigned char)text[i], next = i + 1 < text.size() ? (unsigned char)text[i + 1] : 0;
        if (s.size() >= most && (c & 0xC0) != 0x80) return s + "…";
        if (c == 0xC2 && next >= 0x80 && next < 0xA0) { s += '?'; i++; }   // control characters beyond ASCII
        else s += c < 0x20 || c == 0x7F ? (c == '\n' || c == '\t' ? ' ' : '?') : (char)c;
    }
    return s;
}

std::string countedNames(const std::vector<std::string>& names) {
    std::vector<std::pair<std::string, int>> seen;
    for (auto& n : names) {
        const auto at = std::find_if(seen.begin(), seen.end(), [&](auto& s) { return s.first == n; });
        if (at == seen.end()) seen.push_back({n, 1});
        else at->second++;
    }
    std::string s;
    for (auto& [name, count] : seen) s += (s.empty() ? "" : ", ") + name + (count > 1 ? fmt(" ×%d", count) : "");
    return s;
}

static std::string duration(double sec) {
    return sec < 60 ? fmt("%.1f s", sec) : fmt("%d min %d s", (int)sec / 60, (int)sec % 60);
}

static double rate(int n, double sec) { return n / std::max(1e-9, sec); }

static std::string timeOfDay() {
    char s[16];
    const time_t now = time(nullptr);
    tm local{};
    strftime(s, sizeof s, "%H:%M:%S", localtime_r(&now, &local));
    return s;
}

Console::Console(FILE* to) : out(to) {
    const char *term = getenv("TERM"), *plain = getenv("NO_COLOR");
    live_ = isatty(fileno(out)) && term && std::string(term) != "dumb";
    colour = live_ && !(plain && *plain);
    if (live_) painter = std::thread([this] { animate(); });
}

Console::~Console() {
    if (!live_) return;
    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
        if (drawn) fputs("\r\033[K", out);
        fflush(out);
    }
    changed.notify_all();
    painter.join();
}

std::string Console::paint(const char* style, const std::string& text) const {
    return colour ? std::string("\033[") + style + "m" + text + "\033[0m" : text;
}

std::string Console::gradient(const std::vector<std::string>& glyphs) const {
    std::string s;
    for (size_t i = 0; i < glyphs.size(); i++)
        s += paint(fmt("1;38;5;%d", kGradient[i * std::size(kGradient) / glyphs.size()]).c_str(), glyphs[i]);
    return s;
}

// ---------------------------------------------------------------------------
// The live line
// ---------------------------------------------------------------------------
void Console::animate() {
    std::unique_lock<std::mutex> lock(mutex);
    while (!stop) {
        if (at.phase == kNone) { changed.wait(lock); continue; }
        // One write per frame. Without line wrap, so that a narrow window cuts
        // the line instead of leaving half of every frame behind.
        const std::string s = "\r\033[K\033[?7l" + status() + "\033[?7h";
        fwrite(s.data(), 1, s.size(), out);
        fflush(out);
        drawn = true;
        frame++;
        changed.wait_for(lock, std::chrono::milliseconds(100));
    }
}

std::string Console::status() {
    static const char* kSpinner[] = {"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"};
    const double now = nowSec(), elapsed = now - at.began;
    const char* style = at.phase == kReading ? kBlue : at.phase == kThinking ? kMagenta : at.phase == kWriting ? kGreen : at.phase == kCalling ? kCyan : kYellow;
    const char* name = at.phase == kReading ? "reading" : at.phase == kThinking ? "thinking" : at.phase == kWriting ? "writing" : at.phase == kCalling ? "calling" : "loading";
    std::string s = "  " + paint(style, kSpinner[frame % std::size(kSpinner)]) + " " + paint(style, fmt("%-9s", name));
    if (at.phase == kLoading) s += "the model  " + paint(kDim, duration(elapsed));
    else if (at.phase == kReading) {
        s += speed("PP", kBlue, at.done, elapsed) + "  ";
        if (at.done) {
            const int full = (int)((long long)kBar * at.done / at.total);
            std::string rest;
            for (int i = 0; i < kBar; i++) {   // the gradient belongs to the whole bar, not to its filled part
                if (i < full) s += paint(fmt("38;5;%d", kGradient[i * std::size(kGradient) / kBar]).c_str(), "━");
                else rest += "─";
            }
            s += paint(kDim, rest) + fmt(" %3d%%  ", (int)(100ll * at.done / at.total)) + paint(kDim, duration((at.total - at.done) / rate(at.done, elapsed)) + " left  ");
        }
        s += grouped(at.total ? at.total : at.prompt) + paint(kDim, at.total && at.total < at.prompt ? " new tokens" : " tokens");
    } else {
        s += speed("GEN", kGreen, at.tokens - 1, now - at.firstToken) + "  " + speed("PP", kBlue, at.total, at.firstToken - at.began) + "  " +
             grouped(at.tokens) + paint(kDim, " tokens  " + duration(elapsed));
        if (at.phase == kCalling && at.tools.size()) s += paint(kCyan, "  → " + at.tools.back());
    }
    if (waiting > 0) s += paint(kYellow, fmt("  +%d waiting", (int)waiting));
    return s;
}

/// A label and tokens per second, always equally wide.
std::string Console::speed(const char* label, const char* style, int n, double sec) const {
    const bool known = n >= (style == kBlue ? kMeasurable : kMeasurableOut);
    return paint(kDim, label) + (known ? paint((std::string("1;") + style).c_str(), fmt(" %6s", grouped((long long)rate(n, sec)).c_str())) + paint(style, " tok/s")
                                       : paint(kDim, "      –      "));
}

/// Average speeds since the start, shown while nothing runs.
std::string Console::summary() const {
    const std::string s = "  " + paint(kGreen, "● ready");
    if (!served) return s + paint(kDim, "      waiting for the first request");
    return s + "      " + speed("PP", kBlue, (int)std::min(read.tokens, 1ll << 30), read.sec * std::min(1.0, (double)(1ll << 30) / std::max(1ll, read.tokens))) + "  " +
           speed("GEN", kGreen, (int)std::min(written.tokens, 1ll << 30), written.sec * std::min(1.0, (double)(1ll << 30) / std::max(1ll, written.tokens))) +
           paint(kDim, fmt("  average of %d request%s, %d%% of the prompts cached", served, served == 1 ? "" : "s",
                           (int)(100 * cachedTokens / std::max(1ll, promptTokens))));
}

void Console::enter(Phase p) {
    if (at.phase == p) return;
    const bool asleep = at.phase == kNone;
    at.phase = p;
    if (asleep) changed.notify_all();
}

void Console::loading() {
    std::lock_guard<std::mutex> lock(mutex);
    at.began = nowSec();
    enter(kLoading);
}

void Console::reading(int n) {
    std::lock_guard<std::mutex> lock(mutex);
    at.began = nowSec();
    at.prompt = n;
    at.done = at.total = at.tokens = 0;
    at.tools.clear();
    enter(kReading);
}

void Console::progress(int d, int t) {
    std::lock_guard<std::mutex> lock(mutex);
    at.done = d;
    at.total = t;
}

void Console::token(bool thinking) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!at.tokens++) at.firstToken = nowSec();
    if (thinking) enter(kThinking);
    else if (at.phase != kCalling) enter(kWriting);
}

Console::Progress Console::pause() {
    std::lock_guard<std::mutex> lock(mutex);
    at.paused = nowSec();
    return at;   // it stays on the screen until another request replaces it
}

void Console::resume(const Progress& p, double own) {
    std::lock_guard<std::mutex> lock(mutex);
    const bool asleep = at.phase == kNone;
    at = p;
    const double away = nowSec() - p.paused - own;
    at.began += away;
    at.firstToken += away;
    if (asleep) changed.notify_all();
}

void Console::writing() {
    std::lock_guard<std::mutex> lock(mutex);
    enter(kWriting);
}

void Console::calling(const std::string& tool) {
    std::lock_guard<std::mutex> lock(mutex);
    at.tools.push_back(printable(tool, 40));
    enter(kCalling);
}

// ---------------------------------------------------------------------------
// Lines that stay
// ---------------------------------------------------------------------------
void Console::print(const std::string& line) {
    std::string s = (drawn ? "\r\033[K" : "") + line + "\n";
    drawn = live_ && at.phase == kNone;
    if (drawn) s += "\033[?7l" + summary() + "\033[?7h";
    fwrite(s.data(), 1, s.size(), out);
    fflush(out);
}

void Console::banner(const ServerFacts& f) {
    std::lock_guard<std::mutex> lock(mutex);
    const double loaded = nowSec() - at.began;
    at.phase = kNone;
    if (!live_) {
        print(fmt("[serve] %s (model %s, context %d)", f.url.c_str(), f.model.c_str(), f.context));
        return;
    }
    std::vector<std::string> rows = {
        gradient({"q", "w", "e", "n", "-", "m", "l", "x"}) + "  " + paint(kBold, f.model), ""};
    auto row = [&](const char* name, const std::string& value) { rows.push_back(paint(kDim, fmt("%-9s", name)) + value); };
    row("API", paint(kCyan, f.url));
    row("Context", grouped(f.context) + " tokens");
    row("Memory", f.memoryGB > 0 ? fmt("%.1f GB", f.memoryGB) + paint(kDim, ", loaded in " + duration(loaded)) : "loads with the first request");
    row("Idle", f.idleSec > 0 ? fmt("frees the memory after %g min", f.idleSec / 60) : "keeps the model loaded");
    if (f.open) row("Network", paint(kYellow, "open to other computers, without authentication"));
    row("Stop", "Ctrl-C");
    std::string s;
    for (size_t i = 0; i < rows.size(); i++)
        s += "\n  " + paint(fmt("38;5;%d", kGradient[i * std::size(kGradient) / rows.size()]).c_str(), "▍") + " " + rows[i];
    print(s + "\n");
}

void Console::note(const std::string& text) {
    std::lock_guard<std::mutex> lock(mutex);
    print(live_ ? "  " + paint(kDim, timeOfDay() + "  · " + text) : "[serve] " + text);
}

void Console::rejected(const std::string& why) {
    std::lock_guard<std::mutex> lock(mutex);
    print(live_ ? "  " + paint(kDim, timeOfDay()) + "  " + paint(kYellow, "✗ rejected  ") + printable(why) : "[serve] rejected: " + printable(why));
}

void Console::failed(const std::string& why) {
    std::lock_guard<std::mutex> lock(mutex);
    at.phase = kNone;
    print(live_ ? "  " + paint(kDim, timeOfDay()) + "  " + paint(kRed, "✗ error  ") + printable(why, 1000) : "[serve] error: " + why);
}

void Console::finished(const RequestStats& r) {
    std::lock_guard<std::mutex> lock(mutex);
    at.phase = kNone;
    const double in = rate(r.fresh, r.prefillSec), made = rate(r.completion, r.decodeSec);
    if (!live_) {
        print(fmt("[serve] prompt %d (%d cached, %d new in %.1fs = %.0f tok/s) | %d tok in %.1fs = %.0f tok/s | %s", r.prompt, r.cached, r.fresh,
                  r.prefillSec, in, r.completion, r.decodeSec, made, r.reason.c_str()));
        return;
    }
    served++;
    promptTokens += r.prompt;
    cachedTokens += r.cached;
    if (r.fresh >= kMeasurable) read = {read.tokens + r.fresh, read.sec + r.prefillSec};
    if (r.completion >= kMeasurableOut) written = {written.tokens + r.completion, written.sec + r.decodeSec};
    const bool cancelled = r.reason == "cancelled", cut = r.reason == "length";
    print("  " + paint(kDim, timeOfDay()) + "  " + (cancelled ? paint(kYellow, "✗") : cut ? paint(kYellow, "!") : paint(kGreen, "✓")) + "  " +
          speed("PP", kBlue, r.fresh, r.prefillSec) + "  " + speed("GEN", kGreen, r.completion, r.decodeSec) +
          fmt("  %7s", grouped(r.prompt).c_str()) + paint(kDim, fmt(" in, %3d%% cached", r.prompt ? (int)(100ll * r.cached / r.prompt) : 0)) +
          fmt("  %6s", grouped(r.completion).c_str()) + paint(kDim, " out  " + duration(r.prefillSec + r.decodeSec)) +
          (cancelled ? paint(kYellow, "  cancelled") : cut ? paint(kYellow, "  token limit") : at.tools.size() ? paint(kCyan, "  → " + countedNames(at.tools)) : ""));
}
