#include "server/chat_reply.h"
#include "base/common.h"
#include "base/json.h"
#include <ctime>
#include <random>

static std::string completionId() {
    std::random_device rd;
    return fmt("chatcmpl-%08x%08x", (unsigned)rd(), (unsigned)rd());
}

static std::string usageJson(const ChatUsage& u) {
    return fmt("\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d},"
               "\"completion_tokens_details\":{\"reasoning_tokens\":%d}}",
               u.prompt, u.completion, u.prompt + u.completion, u.cached, u.reasoning);
}

ChatReply::ChatReply(HttpConnection& c, const std::string& model, const char* object) : connection(c) {
    head = "{\"id\":\"" + completionId() + "\",\"object\":\"" + object + "\",\"created\":" + std::to_string((long long)time(nullptr)) +
           ",\"model\":" + jsonStr(model);
}

namespace {

class StreamedReply final : public ChatReply {
public:
    StreamedReply(HttpConnection& c, const std::string& model, bool includeUsage) : ChatReply(c, model, "chat.completion.chunk"), withUsage(includeUsage) {
        connection.startEvents();
        delta("\"role\":\"assistant\",\"content\":\"\"");
    }
    void reasoning(const std::string& text) override { delta("\"reasoning_content\":" + jsonStr(text)); }
    void content(const std::string& text) override { delta("\"content\":" + jsonStr(text)); }
    void call(int index, const std::string& id, const std::string& name) override {
        delta(fmt("\"tool_calls\":[{\"index\":%d,\"id\":", index) + jsonStr(id) + ",\"type\":\"function\",\"function\":{\"name\":" + jsonStr(name) + ",\"arguments\":\"\"}}]");
    }
    void arguments(int index, const std::string& json) override {
        delta(fmt("\"tool_calls\":[{\"index\":%d,\"function\":{\"arguments\":", index) + jsonStr(json) + "}}]");
    }
    void finish(const std::string& reason, const ChatUsage& usage) override {
        delta("", jsonStr(reason));
        if (withUsage) send("data: " + head + ",\"choices\":[]," + usageJson(usage) + "}\n\n");
        send("data: [DONE]\n\n");
    }
    void fail(const std::string& message) override { send("data: " + errorJson(500, message) + "\n\n"); }
    bool alive() override {
        if (!connection.connected()) gone_ = true;
        send(": keep-alive\n\n");
        return !gone_;
    }

private:
    const bool withUsage;
    void send(const std::string& s) {
        if (!gone_ && !connection.write(s)) gone_ = true;
    }
    void delta(const std::string& fields, const std::string& finish = "null") {
        send("data: " + head + ",\"choices\":[{\"index\":0,\"delta\":{" + fields + "},\"finish_reason\":" + finish + "}]}\n\n");
    }
};

class WholeReply final : public ChatReply {
public:
    WholeReply(HttpConnection& c, const std::string& model) : ChatReply(c, model, "chat.completion") {}
    void reasoning(const std::string& text) override { thoughts += text; }
    void content(const std::string& text) override { answer += text; }
    void call(int, const std::string& id, const std::string& name) override { calls.push_back({id, name, ""}); }
    void arguments(int index, const std::string& json) override { calls[index].arguments += json; }
    void finish(const std::string& reason, const ChatUsage& usage) override {
        std::string message = "{\"role\":\"assistant\",\"content\":" + (answer.empty() && calls.size() ? "null" : jsonStr(answer));
        if (usage.reasoning) message += ",\"reasoning_content\":" + jsonStr(thoughts);
        if (calls.size()) {
            message += ",\"tool_calls\":[";
            for (size_t i = 0; i < calls.size(); i++)
                message += std::string(i ? "," : "") + "{\"id\":" + jsonStr(calls[i].id) + ",\"type\":\"function\",\"function\":{\"name\":" +
                           jsonStr(calls[i].name) + ",\"arguments\":" + jsonStr(calls[i].arguments) + "}}";
            message += "]";
        }
        connection.respond(200, head + ",\"choices\":[{\"index\":0,\"message\":" + message + "},\"finish_reason\":" + jsonStr(reason) + "}]," + usageJson(usage) + "}");
    }
    void fail(const std::string& message) override { connection.respond(500, errorJson(500, message)); }
    bool alive() override {
        if (!connection.connected()) gone_ = true;
        return !gone_;
    }

private:
    struct Call { std::string id, name, arguments; };
    std::string thoughts, answer;
    std::vector<Call> calls;
};

}  // namespace

std::unique_ptr<ChatReply> ChatReply::create(HttpConnection& c, const std::string& model, bool stream, bool includeUsage) {
    if (stream) return std::make_unique<StreamedReply>(c, model, includeUsage);
    return std::make_unique<WholeReply>(c, model);
}
