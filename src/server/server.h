#pragma once
#include "engine/generate.h"
#include "server/chat_request.h"
#include "server/console.h"
#include "server/http.h"
#include "server/turn_queue.h"
#include "text/chat_format.h"
#include <atomic>
#include <string>

/// OpenAI-compatible API. Every connection has its own thread. Several requests
/// can be under way; they take turns with the model.
class Server {
public:
    /// `defaults` applies to what a request leaves open.
    /// After `idleSec` without a request the weights leave memory until the next
    /// one; 0 keeps them.
    Server(Model& model, const Tokenizer& tokenizer, const ChatFormat& format, std::string modelName, const GenParams& defaults, double idleSec, Console& console);

    /// Serves until the process ends.
    void run(const std::string& host, int port);

private:
    Model& model;
    const Tokenizer& tokenizer;
    const ChatFormat& format;
    const std::string modelName;
    const GenParams defaults;
    const double idleSec;
    Console& console;
    SessionCache cache;
    TurnQueue turns;
    std::atomic<double> lastUse{0};

    void handle(HttpConnection& c);
    void chat(HttpConnection& c, const std::string& body);
    void holdMemory();
};
