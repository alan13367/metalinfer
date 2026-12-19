#pragma once
#include <string>

/// What the user chose once, kept in ~/.config/metalinfer/settings.json.
struct Settings {
    std::string model;   // directory of the default model; empty: none chosen
    int port = 8080;

    static Settings load();
    void save() const;
};

/// ~/.config/metalinfer; it may not exist yet.
std::string settingsDir();
std::string homeDir();
