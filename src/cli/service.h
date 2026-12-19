#pragma once
#include "cli/options.h"
#include <string>

/// What answers on a local port.
struct ServerInfo {
    bool images = false;     // the model can see
    bool running = false;   // a metalinfer server, not something else
    bool loaded = false;    // its weights are in memory
    std::string model;
    int context = 0;
};
ServerInfo probeServer(int port);

/// Starts the background service on this port with the model and options of o,
/// replacing one that runs, and waits until it answers.
void startService(const Options& o, int port);
