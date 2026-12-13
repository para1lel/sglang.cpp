#include "sglang/serving_http/http_transport.h"
#include "sglang/serving_http/detail/http_write.h"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <initializer_list>
#include <iterator>
#include <poll.h>
#include <sys/socket.h>

namespace sglang::serving_http {
namespace {

using Sv = std::string_view;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr auto kStopPoll = 50ms;
constexpr unsigned kTerminal = static_cast<unsigned>(POLLERR | POLLHUP | POLLNVAL);
constexpr auto kSendFlags = static_cast<unsigned>(MSG_DONTWAIT | MSG_NOSIGNAL);
constexpr Sv kChunked = "Transfer-Encoding: chunked\r\n";
constexpr Sv kTrailer = "Trailer: X-Sglang-Stream-Status\r\n";
constexpr Sv kComplete = "0\r\nX-Sglang-Stream-Status: complete\r\n\r\n";
constexpr Sv kEnd = "0\r\n\r\n";

bool wait_writable(int fd, Clock::time_point deadline) {
    const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
    if (left <= 0ms)
        return false;
    pollfd p{fd, POLLOUT, 0};
    const auto rc = poll(&p, 1, static_cast<int>(std::min(left, kStopPoll).count()));
    if (rc < 0)
        return errno == EINTR;
    return (static_cast<unsigned>(p.revents) & kTerminal) == 0U;
}

bool send_part(int fd, Sv data, unsigned flags, const std::atomic<bool>* stop,
               Clock::time_point deadline) {
    while (!data.empty()) {
        if ((stop != nullptr && stop->load()) || Clock::now() >= deadline)
            return false;
        const auto n = send(fd, data.data(), data.size(), static_cast<int>(flags));
        if (n > 0) {
            data.remove_prefix(static_cast<std::size_t>(n));
            continue;
        }
        if (n == 0)
            return false;
        if (errno == EINTR)
            continue;
        if ((errno != EAGAIN && errno != EWOULDBLOCK) || !wait_writable(fd, deadline))
            return false;
    }
    return true;
}

bool send_parts(int fd, std::initializer_list<Sv> parts, const std::atomic<bool>* stop) {
    const auto deadline = Clock::now() + detail::kWriteTimeout;
    const auto* end = parts.end();
    while (end != parts.begin() && (end - 1)->empty())
        --end;
    for (const auto* it = parts.begin(); it != end; ++it) {
        const auto flags = kSendFlags | (it + 1 == end ? 0U : static_cast<unsigned>(MSG_MORE));
        if (!send_part(fd, *it, flags, stop, deadline))
            return false;
    }
    return true;
}

struct ChunkSize {
    char bytes[(2 * sizeof(std::size_t)) + 2];

    Sv encode(std::size_t n) {
        auto* end = std::to_chars(std::begin(bytes), std::end(bytes) - 2, n, 16).ptr;
        *end++ = '\r';
        *end++ = '\n';
        return {bytes, end};
    }
};

std::string response_headers(Sv status, Sv ctype, Sv extra, bool close_conn,
                             std::optional<std::size_t> length, bool chunked, bool trailers) {
    std::string out;
    out.reserve(192 + ctype.size() + extra.size());
    out.append("HTTP/1.1 ").append(status).append("\r\n");
    out.append("Content-Type: ").append(ctype).append("\r\n");
    if (length)
        out.append("Content-Length: ").append(std::to_string(*length)).append("\r\n");
    if (chunked) {
        out.append(kChunked);
        if (trailers)
            out.append(kTrailer);
    }
    out.append(close_conn ? "Connection: close\r\n" : "Connection: keep-alive\r\n");
    out.append(extra).append("\r\n");
    return out;
}

}

bool send_all(int fd, Sv data, const std::atomic<bool>* stop) {
    return send_parts(fd, {data}, stop);
}

bool start_stream(int fd, Sv ctype, bool trailers, const std::atomic<bool>* stop) {
    const auto head = response_headers("200 OK", ctype, "Cache-Control: no-cache\r\n", true,
                                       std::nullopt, true, trailers);
    return send_all(fd, head, stop);
}

bool send_chunk(int fd, Sv data, const std::atomic<bool>* stop) {
    ChunkSize size{};
    return data.empty() || send_parts(fd, {size.encode(data.size()), data, "\r\n"}, stop);
}

bool finish_chunks(int fd, bool trailers, const std::atomic<bool>* stop) {
    return send_all(fd, trailers ? kComplete : kEnd, stop);
}

namespace {

template <class Emit>
auto emit_http(const Emit& emit, Sv status, HttpPayload payload, Sv extra, bool close_conn,
               bool head, bool trailers) {
    const auto body = payload.body;
    const auto code = status.substr(0, 3);
    const bool no_length = code.starts_with('1') || code == "204" || code == "304";
    const bool no_body = no_length || code == "205" || head;
    const bool chunked = trailers && !no_body;
    std::optional<std::size_t> length;
    if (!no_length && !chunked)
        length = code == "205" ? 0 : body.size();
    const auto headers =
        response_headers(status, payload.ctype, extra, close_conn, length, chunked, trailers);
    if (!chunked)
        return emit({headers, no_body ? Sv{} : body});
    if (body.empty())
        return emit({headers, kComplete});
    ChunkSize size{};
    return emit({headers, size.encode(body.size()), body, "\r\n", kComplete});
}

}

bool write_http(int fd, Sv status, HttpPayload payload, Sv extra, bool close_conn, bool head,
                const std::atomic<bool>* stop, bool trailers) {
    const auto send = [fd, stop](std::initializer_list<Sv> parts) {
        return send_parts(fd, parts, stop);
    };
    return emit_http(send, status, payload, extra, close_conn, head, trailers);
}

std::string detail::busy_response(bool head, bool trailers) {
    const auto collect = [](std::initializer_list<Sv> parts) {
        std::string response;
        response.reserve(256);
        for (const auto part : parts)
            response.append(part);
        return response;
    };
    constexpr HttpPayload kBusy{"application/json", R"({"error":"Too many connections"})"};
    return emit_http(collect, "503 Service Unavailable", kBusy, {}, true, head, trailers);
}
}
