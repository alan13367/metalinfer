#include "cli/models.h"
#include "cli/options.h"
#include "cli/settings.h"
#include "expect.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace fs = std::filesystem;

static void fakeModel(const fs::path& dir, const std::string& config) {
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << config;
    std::ofstream(dir / "model.safetensors") << "x";
}

static std::string failure(auto f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return "";
}

static Options parse(std::vector<std::string> args) {
    std::vector<char*> argv = {(char*)"qwen-mlx"};
    for (auto& a : args) argv.push_back(a.data());
    return Options::parse((int)argv.size(), argv.data());
}

int main() {
    char tmp[] = "/tmp/qwen-mlx-test.XXXXXX";
    const fs::path home = mkdtemp(tmp);
    setenv("HOME", home.c_str(), 1);
    unsetenv("QWEN_MLX_MODEL");
    EXPECT_EQ(failure([] { resolveModel(""); }).find("hf download") != std::string::npos, true);

    const std::string good = R"({"model_type":"qwen4_moe","quantization":{"bits":4,"language_model.lm_head":{"bits":6}}})";
    fakeModel(home / "Models/a/Swift-Qwen4-oQ4e", good);
    fakeModel(home / "Models/a/Qwen4-35B-A3B-oQ4e-mtp", good);
    fakeModel(home / "Models/Qwen4-Eight", R"({"model_type":"qwen4_moe","quantization":{"bits":8,"language_model.lm_head":{"bits":8}}})");
    fakeModel(home / "Models/b/Other", R"({"model_type":"llama"})");
    fakeModel(home / "Models/b/Broken", "{");
    fakeModel(home / ".cache/huggingface/hub/models--me--Tuned-Qwen4/snapshots/abc", good);
    fs::create_directories(home / "Models/b/Empty");

    const auto models = findModels();
    EXPECT_EQ((int)models.size(), 3);
    EXPECT_EQ(models[0].name, "Qwen4-35B-A3B-oQ4e-mtp");   // the original comes first
    EXPECT_EQ(models[2].name, "Tuned-Qwen4");
    EXPECT_EQ(pickModel(models, "swift").name, "Swift-Qwen4-oQ4e");
    EXPECT_EQ(pickModel(models, "qwen4-35b-a3b-oq4e-mtp").name, "Qwen4-35B-A3B-oQ4e-mtp");
    EXPECT_EQ(failure([&] { pickModel(models, "qwen4"); }).find("several") != std::string::npos, true);
    EXPECT_EQ(failure([&] { pickModel(models, "nope"); }).find("no model called") != std::string::npos, true);

    // Which default wins: the command line, the environment, `use`, the first.
    EXPECT_EQ(resolveModel(""), models[0].path);
    Settings s = Settings::load();
    EXPECT_EQ(s.port, 8080);
    s.model = models[1].path;
    s.port = 9000;
    s.save();
    EXPECT_EQ(Settings::load().port, 9000);
    EXPECT_EQ(resolveModel(""), models[1].path);
    setenv("QWEN_MLX_MODEL", "tuned", 1);
    EXPECT_EQ(resolveModel(""), models[2].path);
    EXPECT_EQ(resolveModel(models[0].path), models[0].path);

    // Options before the agent's name are ours, those after it are the agent's.
    Options o = parse({"launch", "--ctx", "8192", "pi", "--model", "x", "--bogus"});
    EXPECT_EQ(o.context, 8192);
    EXPECT_EQ(o.model, "");
    EXPECT_EQ((int)o.args.size(), 4);
    o = parse({"service", "start", "--model", "swift", "--idle", "5", "9001"});
    EXPECT_EQ(o.model, "swift");
    EXPECT_EQ((int)o.given.size(), 2);   // passed on to the server
    EXPECT_EQ(o.intArg(1, 0), 9001);
    EXPECT_EQ(o.portArg(1, 0), 9001);
    o = parse({"service", "start", "--port", "9002", "--idle", "5"});
    EXPECT_EQ(o.portArg(1, 0), 9002);
    EXPECT_EQ((int)o.given.size(), 2);   // the service passes the port itself
    o = parse({"launch", "--port", "9003", "pi", "--port", "1"});
    EXPECT_EQ(o.port, 9003);
    EXPECT_EQ((int)o.args.size(), 3);
    EXPECT_EQ(parse({"serve"}).portArg(0, 8080), 8080);
    EXPECT_EQ(failure([] { parse({"serve", "--port", "0"}); }).empty(), false);
    EXPECT_EQ(failure([] { parse({"serve", "--port", "65536"}); }).empty(), false);
    EXPECT_EQ(failure([] { parse({"serve", "--draft", "9"}); }).empty(), false);

    fs::remove_all(home);
    return finish("models");
}
