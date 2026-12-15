#include "server/http.h"
#include "base/common.h"
#include "base/json.h"
#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>

static constexpr size_t kMaxHeader = 1 << 20, kMaxBody = 256 << 20;

std::string errorJson(int status, const std::string& message, const std::string& code) {
    return "{\"error\":{\"message\":" + jsonStr(message) + ",\"type\":\"" + (status < 500 ? "invalid_request_error" : "server_error") +
           "\",\"code\":" + (code.empty() ? "null" : jsonStr(code)) + "}}";
}

// ---------------------------------------------------------------------------
// Connection
// ---------------------------------------------------------------------------
HttpConnection::~HttpConnection() { close(fd); }

bool HttpConnection::receive() {
    char tmp[65536];
    const ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
    if (n > 0) buf.append(tmp, (size_t)n);
    return n > 0;
}

bool HttpConnection::write(const std::string& data) {
    for (size_t off = 0; off < data.size();) {
        const ssize_t n = send(fd, data.data() + off, data.size() - off, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        off += (size_t)n;
    }
    return true;
}

bool HttpConnection::connected() const {
    char c;
    const ssize_t n = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return n > 0 || (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR));
}

void HttpConnection::respond(int status, const std::string& json) {
    const char* reason = status == 200 ? "OK" : status == 400 ? "Bad Request" : status == 404 ? "Not Found"
                       : status == 413 ? "Payload Too Large" : "Internal Server Error";
    write(fmt("HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", status, reason, json.size()) + json);
}

void HttpConnection::startEvents() {
    write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
}

bool HttpConnection::read(HttpRequest& out) {
    auto reject = [&](int status, const char* why) {
        respond(status, errorJson(status, why));
        return false;
    };
    size_t end;
    while ((end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > kMaxHeader) return reject(400, "bad request");
        if (!receive()) return false;
    }
    std::string head = buf.substr(0, end + 2);
    buf.erase(0, end + 4);
    std::istringstream(head) >> out.method >> out.path;
    out.path = out.path.substr(0, out.path.find('?'));
    out.body.clear();
    std::transform(head.begin(), head.end(), head.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    auto header = [&](const std::string& name) -> std::string {
        const size_t at = head.find("\r\n" + name + ":");
        if (at == std::string::npos) return "";
        const size_t from = at + name.size() + 3;
        return head.substr(from, head.find("\r\n", from) - from);
    };

    if (header("expect").find("100-continue") != std::string::npos) write("HTTP/1.1 100 Continue\r\n\r\n");
    if (header("transfer-encoding").find("chunked") != std::string::npos) {
        for (;;) {
            size_t nl;
            while ((nl = buf.find("\r\n")) == std::string::npos) if (!receive()) return false;
            const size_t n = strtoull(buf.c_str(), nullptr, 16);
            if (n > kMaxBody || out.body.size() + n > kMaxBody) return reject(413, "request too large");
            while (buf.size() < nl + 2 + n + 2) if (!receive()) return false;
            out.body.append(buf, nl + 2, n);
            buf.erase(0, nl + 2 + n + 2);
            if (!n) return true;
        }
    }
    const size_t n = strtoull(header("content-length").c_str(), nullptr, 10);
    if (n > kMaxBody) return reject(413, "request too large");
    while (buf.size() < n) if (!receive()) return false;
    out.body = buf.substr(0, n);
    buf.erase(0, n);
    return true;
}

// ---------------------------------------------------------------------------
// Listener
// ---------------------------------------------------------------------------
static int listenOn(const std::string& host, int port) {
    const bool v6 = host.find(':') != std::string::npos;
    const int fd = socket(v6 ? AF_INET6 : AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1, r = -1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (v6) {
        sockaddr_in6 a{};
        a.sin6_family = AF_INET6;
        a.sin6_port = htons((uint16_t)port);
        if (inet_pton(AF_INET6, host.c_str(), &a.sin6_addr) == 1) r = bind(fd, (sockaddr*)&a, sizeof(a));
    } else {
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons((uint16_t)port);
        if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) == 1) r = bind(fd, (sockaddr*)&a, sizeof(a));
    }
    if (r == 0 && listen(fd, 64) == 0) return fd;
    const int error = errno;
    close(fd);
    errno = error;
    return -1;
}

void serveHttp(const std::string& host, int port, const std::function<void()>& ready, const std::function<void(HttpConnection&)>& handle) {
    signal(SIGPIPE, SIG_IGN);
    const bool local = host == "localhost";
    std::vector<pollfd> sockets;
    const int v4 = listenOn(local ? "127.0.0.1" : host, port);
    check(v4 >= 0, "cannot listen on " + host + ":" + std::to_string(port) + ": " + strerror(errno));
    sockets.push_back({v4, POLLIN, 0});
    if (local) if (const int v6 = listenOn("::1", port); v6 >= 0) sockets.push_back({v6, POLLIN, 0});
    ready();
    for (;;) {
        if (poll(sockets.data(), (nfds_t)sockets.size(), -1) < 0) continue;
        for (auto& s : sockets) {
            if (!(s.revents & POLLIN)) continue;
            const int fd = accept(s.fd, nullptr, nullptr);
            if (fd < 0) continue;
            const timeval patience{60, 0};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &patience, sizeof(patience));
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &patience, sizeof(patience));
            std::thread([fd, &handle] {
                HttpConnection c(fd);
                try { handle(c); }
                catch (const std::exception& e) {
                    fprintf(stderr, "[serve] error: %s\n", e.what());
                    c.respond(500, errorJson(500, e.what()));
                }
            }).detach();
        }
    }
}
