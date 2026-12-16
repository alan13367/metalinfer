#include "cli/models.h"
#include "base/file.h"
#include "base/json.h"
#include "cli/commands.h"
#include "cli/settings.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

namespace fs = std::filesystem;

static const char* kOriginal = "Qwen4-35B-A3B-oQ4e-mtp";

static std::string lower(std::string s) {
    for (char& c : s) c = (char)tolower((unsigned char)c);
    return s;
}

static bool hasWeights(const fs::path& dir) {
    std::error_code e;
    for (auto& f : fs::directory_iterator(dir, e))
        if (f.path().extension() == ".safetensors" && fs::exists(f.path(), e)) return true;
    return false;
}

bool isSupported(const std::string& dir) {
    std::error_code e;
    const std::string config = dir + "/config.json";
    if (!fs::exists(config, e) || !hasWeights(dir)) return false;
    try {
        const Json j = parseJson(readFile(config));
        const Json *type = j.find("model_type"), *q = j.find("quantization");
        if (!type || type->asStr() != "qwen4_moe" || !q || !q->has("bits") || (*q)["bits"].asInt() != 4) return false;
        const Json* head = q->find("language_model.lm_head");   // 6 bits sets the oQ4e recipe apart
        return head && head->has("bits") && (*head)["bits"].asInt() == 6;
    } catch (const std::exception&) {
        return false;
    }
}

std::vector<LocalModel> findModels() {
    std::vector<LocalModel> found;
    auto entries = [](const fs::path& dir) {
        std::vector<fs::path> out;
        std::error_code e;
        for (auto& d : fs::directory_iterator(dir, e))
            if (d.is_directory(e)) out.push_back(d.path());
        return out;
    };
    auto add = [&](const fs::path& dir, const std::string& name) {
        if (!isSupported(dir.string())) return;
        for (auto& m : found) if (m.name == name) return;
        found.push_back({name, dir.string()});
    };
    const fs::path home = homeDir();
    for (const fs::path& root : {home / "Models", home / ".lmstudio/models"})
        for (auto& a : entries(root)) {   // <model> or <owner>/<model>
            add(a, a.filename().string());
            for (auto& b : entries(a)) add(b, b.filename().string());
        }
    for (auto& repo : entries(home / ".cache/huggingface/hub")) {   // models--<owner>--<model>/snapshots/<commit>
        const std::string n = repo.filename().string();
        if (n.compare(0, 8, "models--") == 0)
            for (auto& commit : entries(repo / "snapshots")) add(commit, n.substr(n.rfind("--") + 2));
    }
    std::sort(found.begin(), found.end(), [](auto& a, auto& b) {
        const bool x = a.name == kOriginal, y = b.name == kOriginal;
        return x != y ? x : a.name < b.name;
    });
    return found;
}

LocalModel pickModel(const std::vector<LocalModel>& models, const std::string& name) {
    const std::string want = lower(name);
    std::vector<LocalModel> fits;
    for (auto& m : models) {
        if (lower(m.name) == want) return m;
        if (lower(m.name).find(want) != std::string::npos) fits.push_back(m);
    }
    if (fits.size() == 1) return fits[0];
    std::string list;
    for (auto& m : fits.empty() ? models : fits) list += "\n  " + m.name;
    if (fits.empty()) die("no model called " + name + (list.empty() ? ", nor any other that can run" : "; there are:" + list));
    die(name + " fits several models:" + list);
}

static std::string fallbackModel() {
    const Settings s = Settings::load();
    if (s.model.size()) {
        check(isSupported(s.model), "the chosen model is gone: " + s.model + "\nchoose another with: qwen-mlx use <name>");
        return s.model;
    }
    const auto models = findModels();
    check(!models.empty(), fmt("no model found. Download it (33 GB) with:\n"
                               "  hf download mlx-community/%s --local-dir ~/Models/mlx-community/%s", kOriginal, kOriginal));
    return models[0].path;
}

std::string resolveModel(const std::string& asked) {
    const char* env = getenv("QWEN_MLX_MODEL");
    const std::string want = asked.size() ? asked : env ? env : "";
    if (want.empty()) return fallbackModel();
    std::error_code e;
    if (fs::is_directory(want, e)) return fs::absolute(want).lexically_normal().string();
    check(want.find('/') == std::string::npos, "no such directory: " + want);
    return pickModel(findModels(), want).path;
}

int runModels(const Options&) {
    const std::string chosen = resolveModel("");
    for (auto& m : findModels()) printf("%s %s\n    %s\n", m.path == chosen ? "*" : " ", m.name.c_str(), m.path.c_str());
    printf("* is the default; change it with: qwen-mlx use <name>\n");
    return 0;
}

int runUse(const Options& o) {
    check(o.args.size() == 1, "usage: qwen-mlx use <name or directory>");
    Settings s = Settings::load();
    s.model = resolveModel(o.args[0]);
    check(isSupported(s.model), "the engine cannot run " + s.model);
    s.save();
    printf("default model: %s\n", s.model.c_str());
    return 0;
}
