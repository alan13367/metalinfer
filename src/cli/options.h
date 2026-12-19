#pragma once
#include "engine/params.h"
#include <string>
#include <vector>

/// The command line, parsed.
struct Options {
    std::string command;
    std::string model;               // as given; main() makes it a directory for the commands that load it
    std::vector<std::string> args;   // whatever is not an option
    std::vector<std::string> given;  // the options as typed, without --model and --port
    GenParams gen;
    bool setTemperature = false, setTopK = false, setTopP = false;   // given, so the model's own do not apply
    std::string draftModel;          // directory; empty: look for one
    std::string effort = "high", host = "localhost";
    std::vector<std::string> images; // files that go with the prompt
    bool chat = false, lazy = false, ane = true;
    double idleMinutes = 30;
    int context = 262144;
    int port = 0;                    // 0: not given

    /// Throws on unknown options and bad values.
    static Options parse(int argc, char** argv);
    int intArg(size_t index, int fallback) const;
    /// --port, or else the port in args[index].
    int portArg(size_t index, int fallback) const { return port ? port : intArg(index, fallback); }
};

void printUsage();
