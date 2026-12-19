#include "cli/settings.h"
#include "base/file.h"
#include "base/json.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>

std::string homeDir() {
    const char* home = getenv("HOME");
    check(home && *home, "HOME is not set");
    return home;
}

std::string settingsDir() {
    return homeDir() + "/.config/metalinfer";
}

Settings Settings::load() {
    Settings s;
    std::string path = settingsDir() + "/settings.json";
    if (!std::filesystem::exists(path)) path = homeDir() + "/.config/qwen-mlx/settings.json";   // the engine's old name
    if (!std::filesystem::exists(path)) return s;
    const Json j = parseJson(readFile(path));
    if (j.has("model")) s.model = j["model"].asStr();
    if (j.has("port")) s.port = j["port"].asInt(s.port);
    return s;
}

void Settings::save() const {
    std::filesystem::create_directories(settingsDir());
    const std::string path = settingsDir() + "/settings.json";
    std::ofstream f(path);
    f << "{\n  \"model\": " << jsonStr(model) << ",\n  \"port\": " << port << "\n}\n";
    f.close();
    check(!f.fail(), "cannot write " + path);
}
