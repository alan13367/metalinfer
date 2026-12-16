#include "cli/commands.h"
#include "cli/session.h"
#include "cli/settings.h"
#include "server/server.h"

int runServe(const Options& o) {
    Console console;
    console.loading();
    Tokenizer tk;
    tk.load(o.model);
    Model m;
    loadModel(m, o, o.gen.draft > 0, o.ane, console.live());
    Server server(m, tk, modelName(o), o.gen, o.idleMinutes * 60, console);
    server.run(o.host, o.portArg(0, Settings::load().port));
    return 0;
}
