#include "cli/commands.h"
#include "cli/session.h"
#include "server/server.h"

int runServe(const Options& o) {
    Tokenizer tk;
    tk.load(o.modelDir);
    Model m;
    loadModel(m, o, o.gen.draft > 0);
    Server server(m, tk, modelName(o), o.gen);
    server.run(o.host, o.intArg(0, 8080));
    return 0;
}
