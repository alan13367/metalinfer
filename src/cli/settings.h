#pragma once
#include <string>

/// What the user chose once, kept in ~/.config/qwen-mlx/settings.json.
struct Settings {
    std::string model;   // directory of the default model; empty: none chosen
    int port = 8080;

    static Settings load();
    void save() const;
};

/// ~/.config/qwen-mlx; it may not exist yet.
std::string settingsDir();
std::string homeDir();
