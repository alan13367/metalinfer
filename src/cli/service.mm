// The server as a launchd agent: it starts at login, without the weights, and
// has them in memory only while it is being used.
#include "cli/service.h"
#include "base/file.h"
#include "base/json.h"
#include "cli/commands.h"
#include "cli/models.h"
#include "cli/settings.h"
#include <Foundation/Foundation.h>
#include <cstdio>
#include <filesystem>
#include <mach-o/dyld.h>
#include <unistd.h>

static const char* kLabel = "metalinfer.server";
static const char* kOldLabel = "qwen-mlx.server";   // the engine's old name

static std::string plistPath(const char* label = kLabel) { return homeDir() + "/Library/LaunchAgents/" + label + ".plist"; }
static std::string logPath() { return homeDir() + "/Library/Logs/metalinfer.log"; }
static std::string domain() { return fmt("gui/%d", getuid()); }
static NSString* ns(const std::string& s) { return [NSString stringWithUTF8String:s.c_str()]; }

static std::string executable() {
    char raw[4096];
    uint32_t size = sizeof raw;
    check(_NSGetExecutablePath(raw, &size) == 0, "cannot find my own path");
    return std::filesystem::canonical(raw).string();
}

/// Runs launchctl quietly; returns its exit code.
static int launchctl(const std::vector<std::string>& args) {
    NSTask* t = [NSTask new];
    t.executableURL = [NSURL fileURLWithPath:@"/bin/launchctl"];
    NSMutableArray* a = [NSMutableArray array];
    for (auto& s : args) [a addObject:ns(s)];
    t.arguments = a;
    t.standardOutput = t.standardError = [NSFileHandle fileHandleWithNullDevice];
    check([t launchAndReturnError:nil], "cannot run launchctl");
    [t waitUntilExit];
    return t.terminationStatus;
}

static bool isRegistered(const char* label = kLabel) { return launchctl({"print", domain() + "/" + label}) == 0; }

static void unregister() {
    for (const char* label : {kLabel, kOldLabel}) {
        if (!isRegistered(label)) continue;
        launchctl({"bootout", domain() + "/" + label});
        for (int i = 0; i < 100 && isRegistered(label); i++) usleep(100000);
        check(!isRegistered(label), "the service does not stop");
    }
    std::filesystem::remove(plistPath(kOldLabel));
}

ServerInfo probeServer(int port) {
    ServerInfo s;
    auto get = [&](const char* path) -> std::string {
        NSURLRequest* r = [NSURLRequest requestWithURL:[NSURL URLWithString:ns(fmt("http://localhost:%d%s", port, path))]
                                           cachePolicy:NSURLRequestReloadIgnoringLocalCacheData timeoutInterval:3];
        __block NSData* body = nil;
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [[NSURLSession.sharedSession dataTaskWithRequest:r completionHandler:^(NSData* d, NSURLResponse*, NSError*) {
            body = d;
            dispatch_semaphore_signal(done);
        }] resume];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        return body ? std::string((const char*)body.bytes, body.length) : "";
    };
    try {
        const Json models = parseJson(get("/v1/models"));
        const Json& m = models["data"][0];
        if (m["owned_by"].asStr() != "metalinfer") return s;
        s.model = m["id"].asStr();
        s.context = m["context_length"].asInt();
        if (const Json* in = m.find("input_modalities")) for (const Json& kind : in->arr) s.images |= kind.str == "image";
        const Json health = parseJson(get("/health"));
        s.loaded = !health.has("loaded") || health["loaded"].asBool();
        s.running = true;
    } catch (const std::exception&) {}   // nobody there, or something else
    return s;
}

void startService(const Options& o, int port) {
    const std::string model = resolveModel(o.model);   // before anything stops
    NSMutableArray* command = [NSMutableArray arrayWithArray:@[ns(executable()), @"serve", ns(std::to_string(port)), @"--model", ns(model), @"--lazy"]];
    for (auto& a : o.given) [command addObject:ns(a)];
    unregister();
    check(!probeServer(port).running, fmt("a metalinfer server started by hand is already using port %d", port));
    NSDictionary* plist = @{
        @"Label": ns(kLabel),
        @"ProgramArguments": command,
        @"RunAtLoad": @YES,
        @"KeepAlive": @{@"SuccessfulExit": @NO},   // after a crash
        @"ThrottleInterval": @30,
        @"ProcessType": @"Interactive",            // full speed, not background priority
        @"StandardOutPath": ns(logPath()),
        @"StandardErrorPath": ns(logPath()),
    };
    std::filesystem::create_directories(homeDir() + "/Library/LaunchAgents");
    check([plist writeToURL:[NSURL fileURLWithPath:ns(plistPath())] error:nil], "cannot write " + plistPath());
    check(launchctl({"bootstrap", domain(), plistPath()}) == 0, "launchd does not accept the service");
    for (int i = 0; i < 100; i++, usleep(100000))
        if (probeServer(port).running) {
            Settings s = Settings::load();
            s.port = port;
            s.save();
            return;
        }
    unregister();
    std::filesystem::remove(plistPath());
    std::string log = readFile(logPath()), last;   // its last line says why
    while (log.size() && log.back() == '\n') log.pop_back();
    last = log.substr(log.rfind('\n') + 1);
    die(fmt("the server does not start on port %d; its log (", port) + logPath() + ") ends with:\n  " + last);
}

int runService(const Options& o) {
    const std::string what = o.args.empty() ? "status" : o.args[0];
    const int port = o.portArg(1, Settings::load().port);
    if (what == "start") {
        startService(o, port);
        printf("running at http://localhost:%d/v1, now and after every login\n", port);
        printf("the model loads with the first request");
        if (o.idleMinutes > 0) printf(" and leaves memory after %g minutes without one", o.idleMinutes);
        printf("\n");
    } else if (what == "stop") {
        const bool was = isRegistered() || std::filesystem::exists(plistPath());
        unregister();
        std::filesystem::remove(plistPath());
        printf(was ? "stopped, and no longer started at login\n" : "it was not running\n");
    } else if (what == "status") {
        const ServerInfo s = probeServer(port);
        if (s.running) printf("running at http://localhost:%d/v1 (%s)\nmodel   %s, %s\ncontext %d tokens\n", port,
                              isRegistered() ? "service" : "started by hand", s.model.c_str(), s.loaded ? "in memory" : "not in memory until the next request", s.context);
        else printf("not running%s\n", isRegistered() ? ", although launchd has the service; see the log" : "");
        if (isRegistered()) printf("log     %s\n", logPath().c_str());
        return s.running ? 0 : 1;
    } else die("usage: metalinfer service start [port] | stop | status");
    return 0;
}
