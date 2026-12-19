#include "cli/options.h"
#include "base/common.h"
#include <cstdio>
#include <cstdlib>

Options Options::parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const int first = i;
        auto value = [&]() -> const char* {
            check(i + 1 < argc, "missing value for " + a);
            return argv[++i];
        };
        if (o.command == "launch" && !o.args.empty()) o.args.push_back(a);   // meant for the agent
        else if (a == "--help" || a == "-h") o.command = "help";
        else if (a == "--model") o.model = value();
        else if (a == "--ctx") o.context = atoi(value());
        else if (a == "--chat") o.chat = true;
        else if (a == "--image") o.images.push_back(value());
        else if (a == "--no-think") o.effort = "off";
        else if (a == "--effort") o.effort = value();
        else if (a == "--greedy") o.gen.sampling.greedy = true;
        else if (a == "--temp") o.gen.sampling.temperature = (float)atof(value()), o.setTemperature = true;
        else if (a == "--topk") o.gen.sampling.topK = atoi(value()), o.setTopK = true;
        else if (a == "--topp") o.gen.sampling.topP = (float)atof(value()), o.setTopP = true;
        else if (a == "--max") o.gen.maxNew = atoi(value());
        else if (a == "--draft-model") o.draftModel = value();
        else if (a == "--draft") o.gen.draft = atoi(value());
        else if (a == "--seed") o.gen.seed = strtoull(value(), nullptr, 10);
        else if (a == "--idle") o.idleMinutes = atof(value());
        else if (a == "--lazy") o.lazy = true;
        else if (a == "--no-ane") o.ane = false;
        else if (a == "--host") o.host = value();
        else if (a == "--port") {
            o.port = atoi(value());
            check(o.port > 0 && o.port < 65536, "--port takes 1 to 65535");
        }
        else if (a.compare(0, 2, "--") == 0) die("unknown option " + a);
        else if (o.command.empty()) o.command = a;
        else o.args.push_back(a);
        if (a.compare(0, 2, "--") == 0 && a != "--model" && a != "--port" && !(o.command == "launch" && !o.args.empty()))
            o.given.insert(o.given.end(), argv + first, argv + i + 1);
    }
    if (o.command.empty()) o.command = "help";
    check(o.effort == "xhigh" || o.effort == "high" || o.effort == "medium" || o.effort == "low" || o.effort == "off", "--effort takes xhigh, high, medium, low or off");
    check(o.context >= 4096 && o.context <= 1 << 20, "--ctx takes 4096 to 1048576 tokens");
    check(o.gen.draft >= -1 && o.gen.draft <= 7, "--draft takes 0 to 7");
    check(o.idleMinutes >= 0, "--idle takes minutes, or 0 for never");
    return o;
}

int Options::intArg(size_t index, int fallback) const { return index < args.size() ? atoi(args[index].c_str()) : fallback; }

void printUsage() {
    printf("usage: metalinfer <command> [options]\n"
           "\n"
           "  chat                          talk to the model in the terminal\n"
           "  launch opencode|qwen|pi ...   run a coding agent on the server that is running\n"
           "  serve [port]                  OpenAI-compatible HTTP server in this terminal\n"
           "  service start [port]          the same in the background, also after login\n"
           "  service stop | status\n"
           "  models                        the models on this Mac that can run\n"
           "  use <name>                    make one of them the default\n"
           "  gen <prompt|file> [--chat]    one completion, 512 tokens unless --max says otherwise;\n"
           "                                --image FILE shows it a picture, and may be repeated\n"
           "\n"
           "  --model M     a name from `models`, part of one, or a directory; also $METALINFER_MODEL\n"
           "  --ctx N       context length (default 262144)\n"
           "  --effort E    reasoning effort: xhigh, high, medium, low, off (--no-think)\n"
           "  --max N  --temp T  --topk K  --topp P  --seed S  --greedy   sampling\n"
           "  --draft K     most tokens drafted per pass, 1 to 7; 0: no drafts\n"
           "  --draft-model DIR   for Muse Glimmer; without it, one that fits is looked for\n"
           "  --no-ane      read prompts with the GPU alone: 2 GB less memory, but slower\n"
           "  --idle MIN    server: free the model's memory after MIN idle minutes (default 30), 0: never\n"
           "  --lazy        server: load the model with the first request\n"
           "  --port N      server, service, launch: the port (default 8080, or the last one of the service)\n"
           "  --host H      server: listen on this address, not only locally; there is no authentication\n"
           "\n"
           "For work on the engine:\n"
           "  bench [passes] [T]            raw pass speed, T tokens per pass\n"
           "  benchgen [tokens] [depth...]  real generations per draft depth\n"
           "  prof [T] [ctx]                GPU time per kernel\n"
           "  check | logits <ids> | force <ids-file> <out> [T] | tokfile <file>   accuracy tools\n");
}
