// Generating in the terminal: one prompt, or a conversation.
#include "cli/commands.h"
#include "cli/session.h"
#include "engine/generate.h"
#include "base/file.h"
#include "text/unicode.h"
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <sys/stat.h>
#include <unistd.h>

static void printStats(const GenResult& g) {
    const int n = (int)g.ids.size();
    fprintf(stderr, "\n[gen] prompt %d tok (%d cached) %.2fs (%.0f tok/s) | %d tok %.2fs (%.1f tok/s) | %.2f tok/pass, drafts accepted %d/%d (%d repeated)%s\n",
            g.prompt, g.cached, g.prefillSec, g.fresh / std::max(1e-9, g.prefillSec), n, g.decodeSec,
            n / std::max(1e-9, g.decodeSec), n / std::max(1.0, (double)g.passes), g.accepted, g.drafted, g.copied, g.eos ? ", eos" : "");
}

/// Streams to the terminal, reasoning dimmed.
static GenResult printReply(Model& m, SessionCache& cache, const TextSide& ts, const Prompt& p, const GenParams& gp, const std::string& effort, ChatMsg* out = nullptr) {
    const bool tty = isatty(1);
    const std::unique_ptr<ReplyParser> parser = ts.format->parser(effort);
    bool dim = false;
    auto show = [&](const std::string& t, bool faint) {
        if (tty && faint != dim) fputs(faint ? "\033[2m" : "\033[0m\n\n", stdout);
        else if (faint != dim) fputs(faint ? "<think>" : "</think>\n\n", stdout);
        dim = faint;
        fwrite(t.data(), 1, t.size(), stdout);
        fflush(stdout);
    };
    parser->onReasoning = [&](const std::string& t) { show(t, true); if (out) out->reasoning += t; };
    parser->onContent = [&](const std::string& t) { show(t, false); if (out) out->content += t; };
    GenHooks on;
    on.token = [&](int tok, const std::string& t) { parser->feed(tok, t); return true; };
    GenResult g = generate(m, cache, ts.tokenizer, *ts.format, p, gp, on);
    if (dim && tty) fputs("\033[0m", stdout);
    return g;
}

/// A message with pictures before its text.
static ChatMsg userMessage(const std::string& text, const std::vector<std::shared_ptr<const Image>>& images) {
    ChatMsg m{"user", images.empty() ? text : "", ""};
    for (auto& image : images) m.more.push_back({"", image});
    if (images.size()) m.more.push_back({text});
    return m;
}

int runGen(const Options& o) {
    check(o.args.size() == 1, "gen takes one prompt or file");
    std::string text = o.args[0];
    struct stat st {};
    if (stat(text.c_str(), &st) == 0 && S_ISREG(st.st_mode)) text = readFile(text);
    GenParams gp = genParams(o);
    if (!gp.maxNew) gp.maxNew = 512;
    const TextSide ts(o);
    std::vector<std::shared_ptr<const Image>> images;
    for (auto& path : o.images) images.push_back(Image::open(readFile(path), Image::kAuto, ts.format->pictures()));
    const std::unique_ptr<Model> model = loadModel(o, gp.draft != 0, o.ane);
    Model& m = *model;
    SessionCache cache(m);
    check(images.empty() || m.sees(), "this model cannot see images");
    if (o.chat || images.size()) {   // the prompt as one user turn of the chat template
        printStats(printReply(m, cache, ts, ts.format->render({userMessage(text, images)}, o.effort), gp, o.effort));
        return 0;
    }
    GenHooks on;
    on.token = [](int, const std::string& t) {
        fwrite(t.data(), 1, t.size(), stdout);
        fflush(stdout);
        return true;
    };
    printStats(generate(m, cache, ts.tokenizer, *ts.format, {ts.tokenizer.encode(text, false), {}}, gp, on));
    return 0;
}

/// A path as Terminal inserts it when a file is dropped on the window.
static std::string droppedPath(const std::string& typed) {
    std::string path;
    for (size_t i = 0; i < typed.size(); i++) {
        if (typed[i] == '\\' && i + 1 < typed.size()) i++;
        path += typed[i];
    }
    return path.compare(0, 2, "~/") == 0 && getenv("HOME") ? getenv("HOME") + path.substr(1) : path;
}

int runChat(const Options& o) {
    const TextSide ts(o);
    const GenParams gp = genParams(o);
    const std::unique_ptr<Model> model = loadModel(o, gp.draft != 0, o.ane);
    Model& m = *model;
    SessionCache cache(m);
    std::vector<ChatMsg> hist;
    std::vector<std::shared_ptr<const Image>> images;   // for the next message
    printf("metalinfer chat, %d tokens of context. /image FILE shows a picture, /reset clears the history, /quit exits.\n", m.maxContext());
    std::string line;
    while (printf("\n> "), fflush(stdout), std::getline(std::cin, line)) {
        const std::string t = trimWS(line);
        if (t == "/quit" || t == "/exit") break;
        if (t == "/reset") { hist.clear(); images.clear(); printf("(history cleared)\n"); continue; }
        if (t.empty()) continue;
        if (t.compare(0, 7, "/image ") == 0) {
            try {
                check(m.sees(), "this model cannot see images");
                images.push_back(Image::open(readFile(droppedPath(trimWS(t.substr(7)))), Image::kAuto, ts.format->pictures()));
                printf("(%d tokens, sent with your next message)\n", images.back()->tokens());
            } catch (const std::exception& e) { printf("(%s)\n", e.what()); }
            continue;
        }
        hist.push_back(userMessage(line, images));
        images.clear();
        const Prompt p = ts.format->render(hist, o.effort);
        if ((int)p.ids.size() >= m.maxContext()) {
            printf("(the context is full, /reset to start over)\n");
            hist.pop_back();
            continue;
        }
        ChatMsg reply{"assistant", "", ""};
        printStats(printReply(m, cache, ts, p, gp, o.effort, &reply));
        hist.push_back(reply);
    }
    return 0;
}
