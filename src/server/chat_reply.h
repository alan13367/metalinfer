#pragma once
#include "server/http.h"
#include <memory>
#include <string>
#include <vector>

struct ChatUsage { int prompt = 0, cached = 0, completion = 0, reasoning = 0; };

/// Sends one chat completion to a client while it is being generated.
class ChatReply {
public:
    /// Either an event stream or a single JSON document at the end.
    static std::unique_ptr<ChatReply> create(HttpConnection& c, const std::string& model, bool stream, bool includeUsage);
    virtual ~ChatReply() = default;

    virtual void reasoning(const std::string& text) = 0;
    virtual void content(const std::string& text) = 0;
    /// A tool call begins; its arguments follow as pieces of JSON.
    virtual void call(int index, const std::string& id, const std::string& name) = 0;
    virtual void arguments(int index, const std::string& json) = 0;

    virtual void finish(const std::string& reason, const ChatUsage& usage) = 0;
    virtual void fail(const std::string& message) = 0;

    /// Checks on the client, to be called every few seconds. Keeps it from
    /// timing out where the format allows. False once it is gone.
    virtual bool alive() = 0;
    bool gone() const { return gone_; }

protected:
    ChatReply(HttpConnection& c, const std::string& model, const char* object);
    HttpConnection& connection;
    std::string head;       // the fields every document starts with
    bool gone_ = false;
};
