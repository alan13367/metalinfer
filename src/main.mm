#include "cli/commands.h"
#include <cstdio>
#include <exception>
#include <map>

int main(int argc, char** argv) {
    static const std::map<std::string, int (*)(const Options&)> commands = {
        {"chat", runChat}, {"serve", runServe}, {"gen", runGen},
        {"bench", runBench}, {"benchgen", runBenchGen}, {"prof", runProf},
        {"check", runCheck}, {"logits", runLogits}, {"force", runForce}, {"tokfile", runTokFile}};
    try {
        const Options o = Options::parse(argc, argv);
        const auto it = commands.find(o.command);
        if (it != commands.end()) return it->second(o);
        printUsage();
        return o.command == "help" ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
