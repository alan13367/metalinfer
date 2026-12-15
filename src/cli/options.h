#pragma once
#include "engine/params.h"
#include <string>
#include <vector>

/// The command line, parsed.
struct Options {
    std::string command;
    std::string modelDir;
    std::vector<std::string> args;   // whatever is not an option
    GenParams gen;
    std::string effort = "high", host = "localhost";
    bool chat = false;
    int context = 262144;

    /// Throws on unknown options and bad values.
    static Options parse(int argc, char** argv);
    int intArg(size_t index, int fallback) const;
};

void printUsage();
