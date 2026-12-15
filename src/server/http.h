#pragma once
#include <functional>
#include <string>
#include <vector>

struct HttpRequest {
    std::string method, path, body;   // path without the query
};

/// One HTTP/1.1 exchange on a connected socket, which it closes at the end.
class HttpConnection {
public:
    explicit HttpConnection(int socket) : fd(socket) {}
    ~HttpConnection();
    HttpConnection(const HttpConnection&) = delete;
    HttpConnection& operator=(const HttpConnection&) = delete;

    /// Reads the request. False if there is nothing to answer: the client left,
    /// or it sent something unusable and was told so.
    bool read(HttpRequest& out);

    /// Sends a complete response.
    void respond(int status, const std::string& json);
    /// Starts a server-sent event stream; write() adds to it.
    void startEvents();
    /// False once the client is gone.
    bool write(const std::string& data);
    /// Whether the client still waits for an answer.
    bool connected() const;

private:
    int fd;
    std::string buf;   // received, not consumed yet
    bool receive();
};

/// JSON body of an OpenAI-style error.
std::string errorJson(int status, const std::string& message, const std::string& code = "");

/// Accepts connections forever and runs `handle` for each on its own thread.
/// "localhost" listens on both IPv4 and IPv6. `ready` runs once it listens.
void serveHttp(const std::string& host, int port, const std::function<void()>& ready, const std::function<void(HttpConnection&)>& handle);
