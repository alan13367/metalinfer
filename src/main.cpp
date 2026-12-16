#include "cli/commands.h"
#include "cli/models.h"
#include <cstdio>
#include <exception>
#include <map>

int main(int argc, char** argv) {
    typedef std::map<std::string, int (*)(const Options&)> Commands;
    static const Commands plain = {{"service", runService}, {"launch", runLaunch}, {"models", runModels}, {"use", runUse}};
    static const Commands withModel = {
        {"chat", runChat}, {"serve", runServe}, {"gen", runGen},
        {"bench", runBench}, {"benchgen", runBenchGen}, {"prof", runProf},
        {"check", runCheck}, {"logits", runLogits}, {"force", runForce}, {"tokfile", runTokFile}};
    try {
        Options o = Options::parse(argc, argv);
        if (const auto it = plain.find(o.command); it != plain.end()) return it->second(o);
        if (const auto it = withModel.find(o.command); it != withModel.end()) {
            o.model = resolveModel(o.model);
            return it->second(o);
        }
        printUsage();
        return o.command == "help" ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
