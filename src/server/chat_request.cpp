#include "server/chat_request.h"
#include <random>

/// Maps the ways clients ask for a reasoning effort to the levels of the model.
static std::string effortOf(const Json& root) {
    std::string e;
    const Json* v = root.find("reasoning_effort");
    if (!v) if (const Json* r = root.find("reasoning")) v = r->find("effort");
    if (v) e = v->asStr();
    const Json* on = root.find("enable_thinking");
    if (const Json* k = root.find("chat_template_kwargs")) {
        if (k->has("enable_thinking")) on = k->find("enable_thinking");
        if (k->has("reasoning_effort")) e = (*k)["reasoning_effort"].asStr();
    }
    if (on && on->type == Json::Bool && !on->b) return "off";
    if (e == "off" || e == "none") return "off";
    if (e == "low" || e == "minimal") return "low";
    if (e == "medium") return "medium";
    if (e == "xhigh" || e == "max") return "xhigh";
    return "high";
}

ChatRequest ChatRequest::parse(const std::string& body, const GenParams& defaults, const ImageStyle& pictures) {
    const Json root = parseJson(body);
    check(root.has("messages"), "messages array required");
    ChatRequest r;
    r.messages = readMessages(root["messages"], pictures);
    r.effort = effortOf(root);
    r.params = defaults;
    r.params.seed = ((uint64_t)std::random_device{}() << 32) ^ std::random_device{}();
    for (auto& [key, v] : root.obj) {
        if (key == "stream") r.stream = v.asBool();
        else if (key == "stream_options") { if (v.has("include_usage")) r.includeUsage = v["include_usage"].asBool(); }
        else if (key == "tools") r.tools = v;
        else if (key == "stop") {
            if (v.type == Json::Str) r.stop = {v.str};
            for (auto& s : v.arr) r.stop.push_back(s.asStr());
        }
        if (v.type != Json::Num) continue;
        if (key == "temperature") r.params.sampling.temperature = v.asFloat();
        else if (key == "top_p") r.params.sampling.topP = v.asFloat();
        else if (key == "top_k") r.params.sampling.topK = v.asInt();
        else if (key == "max_tokens" || key == "max_completion_tokens") r.params.maxNew = v.asInt();
        else if (key == "seed") r.params.seed = (uint64_t)(int64_t)v.num;
    }
    if (const Json* c = root.find("tool_choice"); c && c->asStr() == "none") r.tools = Json();
    return r;
}
