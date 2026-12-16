#pragma once
#include "cli/options.h"

// One function per command; each returns the exit code.

// --- for users (chat.mm, serve.mm, service.mm, launch.cpp, models.cpp)
int runChat(const Options& o);
int runGen(const Options& o);
int runServe(const Options& o);
int runService(const Options& o);
int runLaunch(const Options& o);
int runModels(const Options& o);
int runUse(const Options& o);

// --- for working on the engine (devtools.mm)
int runBench(const Options& o);
int runBenchGen(const Options& o);
int runProf(const Options& o);
int runCheck(const Options& o);
int runLogits(const Options& o);
int runForce(const Options& o);
int runTokFile(const Options& o);
