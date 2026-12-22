#include "cli/models.h"
#include "base/file.h"
#include "base/json.h"
#include "cli/commands.h"
#include "cli/settings.h"
#include "text/family.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

namespace fs = std::filesystem;

static const char* kFirst = "Qwen4-35B-A3B-oQ4e-mtp";   // the default if there are several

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

bool isSupported(const std::string& dir) { return familyOfDir(dir) != Family::None && hasWeights(dir); }

/// Calls f(directory, name) for every directory where models may be.
template <class Fn> static void eachDirectory(Fn f) {
    auto entries = [](const fs::path& dir) {
        std::vector<fs::path> out;
        std::error_code e;
        for (auto& d : fs::directory_iterator(dir, e))
            if (d.is_directory(e)) out.push_back(d.path());
        std::sort(out.begin(), out.end());
        return out;
    };
    const fs::path home = homeDir();
    for (const fs::path& root : {home / "Models", home / ".lmstudio/models"})
        for (auto& a : entries(root)) {   // <model> or <owner>/<model>
            f(a, a.filename().string());
            for (auto& b : entries(a)) f(b, b.filename().string());
        }
    for (auto& repo : entries(home / ".cache/huggingface/hub")) {   // models--<owner>--<model>/snapshots/<commit>
        const std::string n = repo.filename().string();
        if (n.compare(0, 8, "models--") == 0)
            for (auto& commit : entries(repo / "snapshots")) f(commit, n.substr(n.rfind("--") + 2));
    }
}

std::string findDraft(const std::string& model) {
    const Json target = parseJson(readFile(model + "/config.json"));
    std::string found;
    eachDirectory([&](const fs::path& dir, const std::string&) {
        std::error_code e;
        if (found.size() || !fs::exists(dir / "config.json", e) || !hasWeights(dir)) return;
        try {
            if (isDraftOf(parseJson(readFile(dir / "config.json")), target)) found = dir.string();
        } catch (const std::exception&) {}   // not for us
    });
    return found;
}

std::vector<LocalModel> findModels() {
    std::vector<LocalModel> found;
    eachDirectory([&](const fs::path& dir, const std::string& name) {
        if (!isSupported(dir.string())) return;
        for (auto& m : found) if (m.name == name) return;
        found.push_back({name, dir.string()});
    });
    std::sort(found.begin(), found.end(), [](auto& a, auto& b) {
        const bool x = a.name == kFirst, y = b.name == kFirst;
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
        check(isSupported(s.model), "the chosen model is gone: " + s.model + "\nchoose another with: metalinfer use <name>");
        return s.model;
    }
    const auto models = findModels();
    check(!models.empty(), "no model found. Download one, for example with:\n"
                           "  hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp      (33 GB)\n"
                           "  hf download mlx-community/Muse-Glimmer-1.5-30B-oQ4e --local-dir ~/Models/mlx-community/Muse-Glimmer-1.5-30B-oQ4e  (21 GB)");
    return models[0].path;
}

std::string resolveModel(const std::string& asked) {
    const char* env = getenv("METALINFER_MODEL");
    const std::string want = asked.size() ? asked : env ? env : "";
    if (want.empty()) return fallbackModel();
    std::error_code e;
    if (fs::is_directory(want, e)) return fs::absolute(want).lexically_normal().string();
    check(want.find('/') == std::string::npos, "no such directory: " + want);
    return pickModel(findModels(), want).path;
}

int runModels(const Options&) {
    const std::string chosen = resolveModel("");
    for (auto& m : findModels()) {
        printf("%s %s\n    %s\n", m.path == chosen ? "*" : " ", m.name.c_str(), m.path.c_str());
        const std::string draft = findDraft(m.path);
        const char* without = familyOfDir(m.path) == Family::Glimmer ? "none, see the README; generation would be about three times as fast"
                                                                     : "none, see the README; drafts come from the model's own head, which is slower";
        printf("    draft model: %s\n", draft.empty() ? without : draft.c_str());
    }
    printf("* is the default; change it with: metalinfer use <name>\n");
    return 0;
}

int runUse(const Options& o) {
    check(o.args.size() == 1, "usage: metalinfer use <name or directory>");
    Settings s = Settings::load();
    s.model = resolveModel(o.args[0]);
    check(isSupported(s.model), "the engine cannot run " + s.model);
    s.save();
    printf("default model: %s\n", s.model.c_str());
    return 0;
}
