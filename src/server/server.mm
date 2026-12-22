#include "server/server.h"
#include "base/json.h"
#include "server/chat_reply.h"
#include "server/stop_filter.h"
#include "text/reply_parser.h"
#include <Foundation/Foundation.h>
#include <cstdio>
#include <thread>
#include <unistd.h>

Server::Server(Model& m, const Tokenizer& t, const ChatFormat& f, std::string name, const GenParams& d, double idle, Console& con)
    : model(m), tokenizer(t), format(f), modelName(std::move(name)), defaults(d), idleSec(idle), console(con), cache(m) {}

void Server::run(const std::string& host, int port) {
    lastUse = nowSec();
    std::thread([this] { holdMemory(); }).detach();
    serveHttp(host, port, [&] {
        console.banner({.url = fmt("http://%s:%d/v1", host.c_str(), port), .model = modelName, .context = model.maxContext(),
                        .memoryGB = model.awake() ? (double)[Metal::get().dev currentAllocatedSize] / 1e9 : 0, .idleSec = idleSec,
                        .open = host != "localhost" && host != "::1" && host.compare(0, 4, "127.") != 0});
    }, [this](HttpConnection& c) { @autoreleasepool { handle(c); } });
}

void Server::holdMemory() {
    for (;; usleep(500000)) @autoreleasepool {
        auto idle = [&] { return idleSec > 0 && nowSec() - lastUse > idleSec; };
        if (!model.awake()) continue;
        if (!idle()) { model.keepResident(); continue; }
        TurnQueue::Place place;
        if (!turns.enterAlone(place)) continue;
        if (idle()) {   // no request came first
            model.sleep();
            console.note("idle, weights freed");
        }
        turns.leave(place);
    }
}

void Server::handle(HttpConnection& c) {
    HttpRequest r;
    if (!c.read(r)) return;
    const std::string route = r.method + " " + (r.path.compare(0, 3, "/v1") == 0 ? r.path.substr(3) : r.path);
    if (route == "POST /chat/completions") chat(c, r.body);
    else if (route == "GET /health") c.respond(200, fmt("{\"status\":\"ok\",\"loaded\":%s}", model.awake() ? "true" : "false"));
    else if (route == "GET /models")
        c.respond(200, "{\"object\":\"list\",\"data\":[{\"id\":" + jsonStr(modelName) +
                           fmt(",\"object\":\"model\",\"created\":0,\"owned_by\":\"metalinfer\",\"context_length\":%d,\"max_model_len\":%d,\"input_modalities\":[\"text\"%s]}]}",
                               model.maxContext(), model.maxContext(), model.sees() ? ",\"image\"" : ""));
    else c.respond(404, errorJson(404, "not found: " + r.method + " " + r.path));
}

void Server::chat(HttpConnection& c, const std::string& body) {
    ChatRequest request;
    Prompt prompt;
    try {
        request = ChatRequest::parse(body, defaults, format.pictures());
        prompt = format.render(request.messages, request.effort, &request.tools);
        check(prompt.images.empty() || model.sees(), "this model cannot see images");
    } catch (const std::exception& e) {
        console.rejected(e.what());
        c.respond(400, errorJson(400, e.what()));
        return;
    }
    if ((int)prompt.ids.size() >= model.maxContext()) {
        console.rejected("the prompt has " + grouped((long long)prompt.ids.size()) + " tokens, the context " + grouped(model.maxContext()));
        // Agents look for this wording to decide that they have to shorten the conversation.
        c.respond(400, errorJson(400, fmt("This model's maximum context length is %d tokens. However, your messages resulted in %zu tokens. "
                                          "Please reduce the length of the messages.", model.maxContext(), prompt.ids.size()), "context_length_exceeded"));
        return;
    }

    const std::unique_ptr<ChatReply> reply = ChatReply::create(c, modelName, request.stream, request.includeUsage);
    StopFilter stop(request.stop);
    ChatUsage usage;
    auto content = [&](const std::string& text) {
        if (text.empty()) return;
        console.writing();
        reply->content(text);
    };
    const std::unique_ptr<ReplyParser> parser = format.parser(request.effort, &request.tools);
    parser->onReasoning = [&](const std::string& text) { reply->reasoning(text); };
    parser->onContent = [&](const std::string& text) { content(stop.push(text)); };
    parser->onCall = [&](int index, const std::string& id, const std::string& name) {
        console.calling(name);
        reply->call(index, id, name);
    };
    parser->onArgs = [&](int index, const std::string& json) { if (json.size()) reply->arguments(index, json); };
    GenHooks on;
    double checked = nowSec();
    on.token = [&](int token, const std::string& text) {
        usage.reasoning += parser->thinking();
        parser->feed(token, text);
        if (token >= 0) console.token(parser->thinking());
        if (nowSec() - checked > 1) {
            checked = nowSec();
            reply->alive();
        }
        return !reply->gone() && !stop.hit();
    };
    on.progress = [&, first = true](int done, int total) mutable {
        console.progress(done, total);
        return std::exchange(first, false) || reply->alive();
    };

    TurnQueue::Place place;
    place.entry = [&] {
        const SessionCache::Entry e = cache.entry(prompt.ids, prompt.images);
        return e == SessionCache::Entry::kNow ? TurnQueue::Entry::kNow : e == SessionCache::Entry::kLater ? TurnQueue::Entry::kLater : TurnQueue::Entry::kFull;
    };
    const auto alive = [&] { return reply->alive(); };
    on.relay.due = [&] { return turns.due(place); };
    on.relay.pass = [&] {
        const Console::Progress mine = console.pause();
        console.waiting++;
        const bool wanted = turns.pass(place, alive);
        console.waiting--;
        console.resume(mine);
        return wanted;
    };
    on.relay.writers = [&] {
        const TurnQueue::Writers w = turns.writers(place);
        return std::pair(w.count, w.index);
    };
    on.relay.share = [&](SharedStep& step, const auto& run) {
        const Console::Progress mine = console.pause();
        const bool wanted = turns.share(place, step, run, alive);
        console.resume(mine, step.sec);
        return wanted;
    };
    console.waiting++;
    const bool turn = turns.enter(place, alive);
    console.waiting--;
    if (!turn) return;
    GenResult g;
    std::string error;
    const char* reason = "cancelled";
    id<NSObject> awake = [[NSProcessInfo processInfo] beginActivityWithOptions:NSActivityUserInitiated reason:@"generating"];
    try {
        if (!model.awake()) {
            const double t0 = nowSec();
            console.loading();
            model.wake();
            console.note(fmt("weights loaded in %.1fs", nowSec() - t0));
        }
        console.reading((int)prompt.ids.size());
        g = generate(model, cache, tokenizer, format, prompt, request.params, on);
        if (!reply->gone()) {
            parser->end();
            content(stop.finish());
            reason = stop.hit() ? "stop" : !g.eos ? "length" : parser->calls() ? "tool_calls" : "stop";
        }
    } catch (const std::exception& e) {
        error = e.what();
    }
    [[NSProcessInfo processInfo] endActivity:awake];
    lastUse = nowSec();
    // Before the next request has its turn, and the console with it.
    if (error.size()) console.failed(error);
    else console.finished({.prompt = g.prompt, .cached = g.cached, .fresh = g.fresh, .completion = (int)g.ids.size(),
                           .prefillSec = g.prefillSec, .decodeSec = g.decodeSec, .reason = reason});
    turns.leave(place);

    if (error.size()) { reply->fail(error); return; }
    usage.prompt = g.prompt;
    usage.cached = g.cached;
    usage.completion = (int)g.ids.size();
    if (!reply->gone()) reply->finish(reason, usage);
}
