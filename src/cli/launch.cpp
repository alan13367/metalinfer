// Runs a coding agent on the server that is already running. Everything the agent
// has to know is passed through its arguments, its environment or a file of ours;
// its own settings stay untouched.
#include "base/json.h"
#include "cli/commands.h"
#include "cli/service.h"
#include "cli/settings.h"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unistd.h>

static constexpr int kMaxOutput = 32768;

typedef std::vector<std::string> Args;

/// Writes a file that an agent reads, next to our settings; returns its path.
static std::string writeConfig(const std::string& name, const std::string& text) {
    std::filesystem::create_directories(settingsDir());
    const std::string path = settingsDir() + "/" + name;
    std::ofstream f(path);
    f << text;
    f.close();
    check(!f.fail(), "cannot write " + path);
    return path;
}

static Args opencode(const std::string& url, const ServerInfo& server) {
    const std::string id = jsonStr("metalinfer/" + server.model), name = jsonStr(server.model);
    // Without a list it offers the first three. It takes `low` for the titles.
    std::string efforts;
    for (const char* e : {"low", "medium", "high", "xhigh"})
        efforts += fmt("%s\"%s\":{\"reasoningEffort\":\"%s\"}", efforts.empty() ? "" : ",", e, e);
    const std::string config =
        "{\"model\":" + id + ",\"small_model\":" + id + ",\"provider\":{\"metalinfer\":{"
        "\"npm\":\"@ai-sdk/openai-compatible\",\"name\":\"metalinfer\",\"options\":{\"baseURL\":" + jsonStr(url) + ",\"apiKey\":\"none\"},"
        "\"models\":{" + name + ":{\"name\":" + name + ",\"reasoning\":true,\"variants\":{" + efforts + "},\"tool_call\":true," +
        (server.images ? "\"attachment\":true,\"modalities\":{\"input\":[\"text\",\"image\"],\"output\":[\"text\"]}," : "") +
        fmt("\"limit\":{\"context\":%d,\"output\":%d}}}}}}", server.context, kMaxOutput);
    setenv("OPENCODE_CONFIG_CONTENT", config.c_str(), 1);
    return {"opencode"};
}

static Args qwenCode(const std::string& url, const ServerInfo& server) {
    // It guesses from the name what a model can do, unless its settings say so.
    // This file has the lowest rank of them and does not hide the user's own.
    const std::string path = writeConfig("qwen-code.json",
        fmt("{\"model\":{\"generationConfig\":{\"contextWindowSize\":%d,\"modalities\":{\"image\":%s}}}}\n",
            server.context, server.images ? "true" : "false"));
    setenv("QWEN_CODE_SYSTEM_DEFAULTS_PATH", path.c_str(), 1);
    // As arguments, because a model chosen in the user's settings, with its
    // address, goes before the OPENAI_ variables.
    return {"qwen", "--auth-type", "openai", "--model", server.model, "--openai-base-url", url, "--openai-api-key", "none"};
}

static Args pi(const std::string& url, const ServerInfo& server) {
    const std::string name = jsonStr(server.model);
    // It only offers `xhigh` if the map has it, and without `off` it would say
    // nothing about the effort, which the server takes for `high`.
    const std::string path = writeConfig("pi-provider.ts",
        "// Written by `metalinfer launch pi`.\n"
        "export default function (pi) {\n"
        "  pi.registerProvider(\"metalinfer\", {\n"
        "    name: \"metalinfer\", baseUrl: " + jsonStr(url) + ", apiKey: \"none\", api: \"openai-completions\",\n"
        "    models: [{\n"
        "      type: \"chat\", id: " + name + ", name: " + name + ", reasoning: true, input: [\"text\"" + (server.images ? ", \"image\"" : "") + "],\n"
        "      thinkingLevelMap: { off: \"off\", xhigh: \"xhigh\" },\n"
        "      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },\n" +
        fmt("      contextWindow: %d, maxTokens: %d,\n", server.context, kMaxOutput) +
        "    }],\n"
        "  });\n"
        "}\n");
    return {"pi", "--extension", path, "--model", "metalinfer/" + server.model};
}

int runLaunch(const Options& o) {
    const std::string agent = o.args.empty() ? "" : o.args[0];
    auto setup = agent == "opencode" ? opencode : agent == "qwen" ? qwenCode : agent == "pi" ? pi : nullptr;
    check(setup != nullptr, "usage: metalinfer launch opencode|qwen|pi [arguments for it]");

    check(o.model.empty() && o.given.empty(), "launch uses the server as it runs and only takes --port; give other options to `metalinfer serve`");

    const int port = o.port ? o.port : Settings::load().port;
    const ServerInfo server = probeServer(port);
    check(server.running, fmt("no metalinfer server is running on port %d; start one with `metalinfer serve`, or give its port with --port", port));
    Args args = setup(fmt("http://localhost:%d/v1", port), server);
    args.insert(args.end(), o.args.begin() + 1, o.args.end());
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    execvp(argv[0], argv.data());
    die("cannot run " + args[0] + ": " + (errno == ENOENT ? "it is not installed" : strerror(errno)));
}
