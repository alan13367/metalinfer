// Runs a coding agent on the local server. Everything the agent has to know is
// passed through its environment or arguments; its own settings stay untouched.
#include "base/json.h"
#include "cli/commands.h"
#include "cli/models.h"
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

static Args opencode(const std::string& url, const ServerInfo& server) {
    const std::string config =
        "{\"model\":\"qwen-mlx/qwen\",\"small_model\":\"qwen-mlx/qwen\",\"provider\":{\"qwen-mlx\":{"
        "\"npm\":\"@ai-sdk/openai-compatible\",\"name\":\"qwen-mlx\",\"options\":{\"baseURL\":" + jsonStr(url) + ",\"apiKey\":\"none\"},"
        "\"models\":{\"qwen\":{\"name\":\"Qwen\",\"reasoning\":true,\"tool_call\":true," +
        (server.images ? "\"attachment\":true,\"modalities\":{\"input\":[\"text\",\"image\"],\"output\":[\"text\"]}," : "") +
        fmt("\"limit\":{\"context\":%d,\"output\":%d}}}}}}", server.context, kMaxOutput);
    setenv("OPENCODE_CONFIG_CONTENT", config.c_str(), 1);
    return {"opencode"};
}

static Args qwenCode(const std::string& url, const ServerInfo& server) {
    setenv("OPENAI_BASE_URL", url.c_str(), 1);
    setenv("OPENAI_API_KEY", "none", 1);
    // It goes by the name to tell what a model can do, and only sends pictures to
    // some. The limits it assumes are the same for both of these.
    setenv("OPENAI_MODEL", server.images ? "qwen-vl-local" : "qwen", 1);
    return {"qwen", "--auth-type", "openai"};
}

static Args pi(const std::string& url, const ServerInfo& server) {
    std::filesystem::create_directories(settingsDir());
    const std::string path = settingsDir() + "/pi-provider.ts";
    std::ofstream f(path);
    f << "// Written by `qwen-mlx launch pi`.\n"
         "export default function (pi) {\n"
         "  pi.registerProvider(\"qwen-mlx\", {\n"
         "    name: \"qwen-mlx\", baseUrl: " << jsonStr(url) << ", apiKey: \"none\", api: \"openai-completions\",\n"
         "    models: [{\n"
         "      type: \"chat\", id: \"qwen\", name: \"Qwen\", reasoning: true, input: [\"text\"" << (server.images ? ", \"image\"" : "") << "],\n"
         "      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },\n"
         "      contextWindow: " << server.context << ", maxTokens: " << kMaxOutput << ",\n"
         "    }],\n"
         "  });\n"
         "}\n";
    f.close();
    check(!f.fail(), "cannot write " + path);
    return {"pi", "--extension", path, "--model", "qwen-mlx/qwen"};
}

int runLaunch(const Options& o) {
    const std::string agent = o.args.empty() ? "" : o.args[0];
    auto setup = agent == "opencode" ? opencode : agent == "qwen" ? qwenCode : agent == "pi" ? pi : nullptr;
    check(setup != nullptr, "usage: qwen-mlx launch opencode|qwen|pi [arguments for it]");

    const int port = o.port ? o.port : Settings::load().port;
    ServerInfo server = probeServer(port);
    const bool otherModel = server.running && o.model.size() && std::filesystem::path(resolveModel(o.model)).filename() != server.model;
    if (!server.running || otherModel) {
        startService(o, port);
        server = probeServer(port);
        fprintf(stderr, "started the qwen-mlx service with %s; end it with: qwen-mlx service stop\n", server.model.c_str());
    }
    Args args = setup(fmt("http://localhost:%d/v1", port), server);
    args.insert(args.end(), o.args.begin() + 1, o.args.end());
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    execvp(argv[0], argv.data());
    die("cannot run " + args[0] + ": " + (errno == ENOENT ? "it is not installed" : strerror(errno)));
}
