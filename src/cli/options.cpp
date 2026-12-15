#include "cli/options.h"
#include "base/common.h"
#include <cstdio>
#include <cstdlib>

Options Options::parse(int argc, char** argv) {
    Options o;
    const char *env = getenv("QWEN_MLX_MODEL"), *home = getenv("HOME");
    o.modelDir = env ? env : std::string(home ? home : "") + "/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp";
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto value = [&]() -> const char* {
            check(i + 1 < argc, "missing value for " + a);
            return argv[++i];
        };
        if (a == "--help" || a == "-h") o.command = "help";
        else if (a == "--model") o.modelDir = value();
        else if (a == "--ctx") o.context = atoi(value());
        else if (a == "--chat") o.chat = true;
        else if (a == "--no-think") o.effort = "off";
        else if (a == "--effort") o.effort = value();
        else if (a == "--greedy") o.gen.sampling.greedy = true;
        else if (a == "--temp") o.gen.sampling.temperature = (float)atof(value());
        else if (a == "--topk") o.gen.sampling.topK = atoi(value());
        else if (a == "--topp") o.gen.sampling.topP = (float)atof(value());
        else if (a == "--max") o.gen.maxNew = atoi(value());
        else if (a == "--draft") o.gen.draft = atoi(value());
        else if (a == "--seed") o.gen.seed = strtoull(value(), nullptr, 10);
        else if (a == "--host") o.host = value();
        else if (a.compare(0, 2, "--") == 0) die("unknown option " + a);
        else if (o.command.empty()) o.command = a;
        else o.args.push_back(a);
    }
    if (o.command.empty()) o.command = "help";
    check(o.effort == "xhigh" || o.effort == "high" || o.effort == "low" || o.effort == "off", "--effort takes xhigh, high, low or off");
    check(o.context >= 4096 && o.context <= 1 << 20, "--ctx takes 4096 to 1048576 tokens");
    check(o.gen.draft >= 0 && o.gen.draft <= 3, "--draft takes 0 to 3");
    return o;
}

int Options::intArg(size_t index, int fallback) const { return index < args.size() ? atoi(args[index].c_str()) : fallback; }

void printUsage() {
    printf("usage: qwen-mlx <command>\n"
           "  chat [options]                talk to the model in the terminal\n"
           "  serve [port] [options]        OpenAI-compatible HTTP server (default port 8080)\n"
           "  gen <prompt|file> [--chat] [options]   one completion, 512 tokens unless --max says otherwise\n"
           "    --ctx N       context length (default 262144)\n"
           "    --effort E    reasoning effort: xhigh, high, low, off (--no-think)\n"
           "    --max N  --temp T  --topk K  --topp P  --seed S  --greedy   sampling\n"
           "    --draft K     tokens drafted per pass, 0 to 3 (default 2)\n"
           "    --host H      serve on this address instead of localhost only; there is no authentication\n"
           "  bench [passes] [T]            raw pass speed, T tokens per pass\n"
           "  benchgen [tokens] [depth...]  real generations per draft depth\n"
           "  prof [T] [ctx]                GPU time per kernel\n"
           "  check | logits <ids> | force <ids-file> <out> [T] | tokfile <file>   accuracy tools\n"
           "--model DIR works with every command. Without it the model comes from $QWEN_MLX_MODEL,\n"
           "or ~/Models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp.\n");
}
