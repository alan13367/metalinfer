#include "cli/models.h"
#include "cli/options.h"
#include "cli/settings.h"
#include "expect.h"
#include "text/family.h"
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
    std::vector<char*> argv = {(char*)"metalinfer"};
    for (auto& a : args) argv.push_back(a.data());
    return Options::parse((int)argv.size(), argv.data());
}

int main() {
    char tmp[] = "/tmp/metalinfer-test.XXXXXX";
    const fs::path home = mkdtemp(tmp);
    setenv("HOME", home.c_str(), 1);
    unsetenv("METALINFER_MODEL");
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

    // Muse Glimmer, its draft model, and some that only look like them.
    const std::string shape = R"("text_config":{"hidden_size":6656,"intermediate_size":19968,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,)"
                              R"("num_hidden_layers":52,"vocab_size":202048})";
    auto glimmer = [&](const std::string& quantization, std::string text) {
        return R"({"model_type":"muse_glimmer","quantization":)" + quantization + "," + text + "}";
    };
    const std::string mixed = R"({"bits":4,"group_size":64,"mode":"affine","language_model.lm_head":{"bits":6,"group_size":64}})";
    auto family = [](const std::string& config) { return (int)familyOf(parseJson(config)); };
    EXPECT_EQ(family(glimmer(mixed, shape)), (int)Family::Glimmer);
    EXPECT_EQ(family(glimmer(R"({"bits":8,"group_size":64})", shape)), (int)Family::None);
    EXPECT_EQ(family(glimmer(R"({"bits":4,"group_size":64,"x":{"bits":3,"group_size":64}})", shape)), (int)Family::None);
    EXPECT_EQ(family(glimmer(R"({"bits":4,"group_size":32})", shape)), (int)Family::None);
    EXPECT_EQ(family(glimmer(mixed, R"("text_config":{"hidden_size":4096})")), (int)Family::None);
    EXPECT_EQ(family(good), (int)Family::Qwen4);
    auto draft = [](int layers) {
        return R"({"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":6656,"vocab_size":202048,"intermediate_size":19968,)"
               R"("num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"num_target_layers":)" + std::to_string(layers) +
               R"(,"dflash_config":{"block_size":16,"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16},)"
               R"("quantization":{"bits":4,"group_size":64}})";
    };
    const std::string large = (home / "Models/c/Glimmer").string();
    fakeModel(large, glimmer(mixed, shape));
    EXPECT_EQ(findDraft(large), "");
    fakeModel(home / "Models/c/A-Draft", draft(48));   // for another model
    EXPECT_EQ(findDraft(large), "");
    fakeModel(home / "Models/c/B-Draft", draft(52));
    EXPECT_EQ(findDraft(large), (home / "Models/c/B-Draft").string());
    EXPECT_EQ(findDraft(models[0].path), "");
    EXPECT_EQ((int)findModels().size(), 4);   // draft models do not run by themselves

    // The one for Qwen4 is plain bf16 and does not say how many layers its model has.
    const std::string moe = (home / "Models/a/Whole-Qwen4").string();
    fakeModel(moe, R"({"model_type":"qwen4_moe","quantization":{"bits":4,"language_model.lm_head":{"bits":6}},)"
                   R"("text_config":{"hidden_size":2048,"vocab_size":248320,"num_hidden_layers":40}})");
    auto small = [](const std::string& causal, int last) {
        return R"({"architectures":["DFlash2DraftModel"],"hidden_size":2048,"vocab_size":248320,"intermediate_size":6144,"is_causal":)" + causal +
               R"(,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"num_target_layers":null,"dflash_config":{"block_size":8,)"
               R"("conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16,"target_layer_ids":[19,)" + std::to_string(last) + "]}}";
    };
    EXPECT_EQ(findDraft(moe), "");
    fakeModel(home / "Models/c/C-Draft", small("false", 35));
    fakeModel(home / "Models/c/D-Draft", small("true", 39));   // for a deeper model
    EXPECT_EQ(findDraft(moe), "");
    fakeModel(home / "Models/c/E-Draft", small("true", 35));
    EXPECT_EQ(findDraft(moe), (home / "Models/c/E-Draft").string());
    EXPECT_EQ(findDraft(large), (home / "Models/c/B-Draft").string());
    fs::remove_all(home / "Models/c");

    // Settings saved under the engine's old name still count, until new ones are saved.
    fs::create_directories(home / ".config/qwen-mlx");
    std::ofstream(home / ".config/qwen-mlx/settings.json") << R"({"port":8123})";
    EXPECT_EQ(Settings::load().port, 8123);
    fs::remove_all(home / ".config/qwen-mlx");

    // Which default wins: the command line, the environment, `use`, the first.
    EXPECT_EQ(resolveModel(""), models[0].path);
    Settings s = Settings::load();
    EXPECT_EQ(s.port, 8080);
    s.model = models[1].path;
    s.port = 9000;
    s.save();
    EXPECT_EQ(Settings::load().port, 9000);
    EXPECT_EQ(resolveModel(""), models[1].path);
    setenv("METALINFER_MODEL", "tuned", 1);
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
