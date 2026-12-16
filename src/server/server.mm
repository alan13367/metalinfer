#include "server/server.h"
#include "base/json.h"
#include "server/chat_reply.h"
#include "server/stop_filter.h"
#include "text/reply_parser.h"
#include <Foundation/Foundation.h>
#include <cstdio>
#include <thread>
#include <unistd.h>

Server::Server(Model& m, const Tokenizer& t, std::string name, const GenParams& d, double idle)
    : model(m), tokenizer(t), modelName(std::move(name)), defaults(d), idleSec(idle), cache(m) {}

void Server::run(const std::string& host, int port) {
    lastUse = nowSec();
    std::thread([this] { holdMemory(); }).detach();
    serveHttp(host, port, [&] {
        printf("[serve] http://%s:%d/v1 (model %s, context %d)\n", host.c_str(), port, modelName.c_str(), model.maxContext());
        fflush(stdout);
    }, [this](HttpConnection& c) { @autoreleasepool { handle(c); } });
}

void Server::holdMemory() {
    for (;; usleep(500000)) @autoreleasepool {
        auto idle = [&] { return idleSec > 0 && nowSec() - lastUse > idleSec; };
        if (!model.awake()) continue;
        if (!idle()) { model.keepResident(); continue; }
        turns.acquire([] { return true; });
        if (idle()) {   // no request came first
            model.sleep();
            fprintf(stderr, "[serve] idle, weights freed\n");
        }
        turns.release();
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
                           fmt(",\"object\":\"model\",\"created\":0,\"owned_by\":\"qwen-mlx\",\"context_length\":%d,\"max_model_len\":%d}]}",
                               model.maxContext(), model.maxContext()));
    else c.respond(404, errorJson(404, "not found: " + r.method + " " + r.path));
}

void Server::chat(HttpConnection& c, const std::string& body) {
    ChatRequest request;
    Prompt prompt;
    try {
        request = ChatRequest::parse(body, defaults);
        prompt = renderPrompt(tokenizer, request.messages, request.effort, &request.tools);
    } catch (const std::exception& e) {
        c.respond(400, errorJson(400, e.what()));
        return;
    }
    if ((int)prompt.ids.size() >= model.maxContext()) {
        // Agents look for this wording to decide that they have to shorten the conversation.
        c.respond(400, errorJson(400, fmt("This model's maximum context length is %d tokens. However, your messages resulted in %zu tokens. "
                                          "Please reduce the length of the messages.", model.maxContext(), prompt.ids.size()), "context_length_exceeded"));
        return;
    }

    const std::unique_ptr<ChatReply> reply = ChatReply::create(c, modelName, request.stream, request.includeUsage);
    StopFilter stop(request.stop);
    ChatUsage usage;
    auto content = [&](const std::string& text) { if (text.size()) reply->content(text); };
    ReplyParser parser(ReplyTokens(tokenizer), request.effort != "off", &request.tools);
    parser.onReasoning = [&](const std::string& text) { reply->reasoning(text); };
    parser.onContent = [&](const std::string& text) { content(stop.push(text)); };
    parser.onCall = [&](int index, const std::string& id, const std::string& name) { reply->call(index, id, name); };
    parser.onArgs = [&](int index, const std::string& json) { if (json.size()) reply->arguments(index, json); };
    GenHooks on;
    double checked = nowSec();
    on.token = [&](int token, const std::string& text) {
        usage.reasoning += parser.thinking();
        parser.feed(token, text);
        if (nowSec() - checked > 1) {
            checked = nowSec();
            reply->alive();
        }
        return !reply->gone() && !stop.hit();
    };
    on.progress = [&](int, int) { return reply->alive(); };

    if (!turns.acquire([&] { return reply->alive(); })) return;
    GenResult g;
    std::string error;
    id<NSObject> awake = [[NSProcessInfo processInfo] beginActivityWithOptions:NSActivityUserInitiated reason:@"generating"];
    try {
        if (!model.awake()) {
            const double t0 = nowSec();
            model.wake();
            fprintf(stderr, "[serve] weights loaded in %.1fs\n", nowSec() - t0);
        }
        g = generate(model, cache, tokenizer, prompt, request.params, on);
    } catch (const std::exception& e) {
        error = e.what();
        cache.dropLive();
    }
    [[NSProcessInfo processInfo] endActivity:awake];
    lastUse = nowSec();
    turns.release();

    if (error.size()) {
        fprintf(stderr, "[serve] error: %s\n", error.c_str());
        reply->fail(error);
        return;
    }
    const char* reason = "cancelled";
    if (!reply->gone()) {
        parser.end();
        content(stop.finish());
        reason = stop.hit() ? "stop" : !g.eos ? "length" : parser.calls() ? "tool_calls" : "stop";
    }
    usage.prompt = g.prompt;
    usage.cached = g.cached;
    usage.completion = (int)g.ids.size();
    if (!reply->gone()) reply->finish(reason, usage);
    fprintf(stderr, "[serve] prompt %d (%d cached, %d new in %.1fs = %.0f tok/s) | %d tok in %.1fs = %.0f tok/s | %s\n", g.prompt, g.cached, g.fresh,
            g.prefillSec, g.fresh / std::max(1e-9, g.prefillSec), usage.completion, g.decodeSec, usage.completion / std::max(1e-9, g.decodeSec), reason);
}
