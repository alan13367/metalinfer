#include "cli/commands.h"
#include "cli/session.h"
#include "cli/settings.h"
#include "server/server.h"

int runServe(const Options& o) {
    Console console;
    console.loading();
    const TextSide text(o);
    const std::unique_ptr<Model> m = loadModel(o, o.gen.draft != 0, o.ane, console.live());
    Server server(*m, text.tokenizer, *text.format, modelName(o), genParams(o), o.idleMinutes * 60, console);
    server.run(o.host, o.portArg(0, Settings::load().port));
    return 0;
}
