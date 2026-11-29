#include "sglang/server/http.h"

#include "sglang/json.h"
#include "sglang/server/completions.h"
#include "sglang/server/ollama_discovery.h"
#include "sglang/server/prefix_controls.h"
#include "sglang/utf8.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <optional>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <utility>

namespace sglang::server {
namespace {

using Clock = std::chrono::steady_clock;

constexpr auto io_timeout = std::chrono::seconds(5);
constexpr auto shutdown_poll = std::chrono::milliseconds(250);
constexpr short terminal_events = POLLHUP | POLLERR | POLLNVAL;

bool wait_ready(const Socket& socket, short events, Clock::time_point deadline) {
    while (!socket.stopped()) {
        const auto remaining = deadline - Clock::now();
        const auto time_left = std::chrono::ceil<std::chrono::milliseconds>(remaining);
        if (time_left.count() <= 0) {
            break;
        }
        pollfd ready{socket.get(), events, 0};
        const auto interval = std::min(time_left, shutdown_poll);
        const int count = poll(&ready, 1, static_cast<int>(interval.count()));
        if (count > 0) {
            return (static_cast<unsigned>(ready.revents) & static_cast<unsigned>(events)) != 0U &&
                   (static_cast<unsigned>(ready.revents) &
                    static_cast<unsigned>(terminal_events)) == 0U;
        }
        if (count < 0 && errno != EINTR) {
            break;
        }
    }
    return false;
}

bool send_all(const Socket& socket, std::string_view bytes, bool during_shutdown = false) {
    const auto deadline = Clock::now() + io_timeout;
    while (!bytes.empty() && (!socket.stopped() || during_shutdown)) {
        const auto count = send(socket.get(), bytes.data(), bytes.size(), MSG_NOSIGNAL);
        if (count > 0) {
            bytes.remove_prefix(static_cast<std::size_t>(count));
        } else if (count == 0 || (errno != EINTR &&
                                  (errno != EAGAIN || !wait_ready(socket, POLLOUT, deadline)))) {
            return false;
        }
    }
    return bytes.empty();
}

std::string_view trim(std::string_view text) {
    const auto begin = text.find_first_not_of(" \t");
    return begin == std::string_view::npos
               ? std::string_view{}
               : text.substr(begin, text.find_last_not_of(" \t") - begin + 1);
}

bool ascii_alphanumeric(unsigned char character) {
    return (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
           (character >= '0' && character <= '9');
}

bool ascii_case_equal(std::string_view left, std::string_view right) {
    const auto lower = [](char character) {
        return character >= 'A' && character <= 'Z' ? character + ('a' - 'A') : character;
    };
    return std::equal(left.begin(), left.end(), right.begin(), right.end(),
                      [&](char first, char second) { return lower(first) == lower(second); });
}

bool json_media_type(std::string_view value) {
    const auto media = trim(value.substr(0, value.find(';')));
    const auto slash = media.find('/');
    if (slash == std::string_view::npos ||
        !ascii_case_equal(media.substr(0, slash), "application")) {
        return false;
    }
    const auto subtype = media.substr(slash + 1);
    return ascii_case_equal(subtype, "json") ||
           (subtype.size() >= 5 && ascii_case_equal(subtype.substr(subtype.size() - 5), "+json"));
}

void classify_content_type(HttpRequest& request, std::optional<std::string_view> content_type) {
    if (content_type) {
        request.body_is_json = json_media_type(*content_type);
        request.body_is_application_json =
            ascii_case_equal(content_type->substr(0, content_type->find(';')), "application/json");
    }
}

void validate_request_headers(std::string_view method, std::string_view path,
                              std::optional<std::size_t> length,
                              std::optional<std::string_view> content_type,
                              TokenizationRoute tokenization) {
    if ((method == "POST" && path == "/v1/completions") ||
        generate_route({method, path}) == GenerateRoute::allowed) {
        if (!length) {
            throw HttpError("411 Length Required", "Expected Content-Length");
        }
        if (!content_type || !ascii_case_equal(*content_type, "application/json")) {
            throw HttpError("415 Unsupported Media Type", "Expected application/json");
        }
    }
    if ((tokenization != TokenizationRoute::none || (method == "POST" && path == score_route)) &&
        (!content_type ||
         !ascii_case_equal(content_type->substr(0, content_type->find(';')), "application/json"))) {
        if (tokenization == TokenizationRoute::anthropic_count) {
            throw HttpError(
                "400 Bad Request",
                "header.content-type: Unsupported Media Type: Only 'application/json' is allowed");
        }
        throw HttpError("400 Bad Request",
                        "Unsupported Media Type: Only 'application/json' is allowed");
    }
    if (method == "POST" &&
        (path == separate_reasoning_route || path == parse_function_call_route) &&
        length.value_or(0) != 0 && (!content_type || !json_media_type(*content_type))) {
        throw HttpError("400 Bad Request", "Input should be a valid dictionary");
    }
}

std::optional<std::string_view> content_type(const SglangHttpRequestV1& request) {
    if (request.content_type_present != 0)
        return view(request.content_type);
    return std::nullopt;
}

struct FramingRoute {
    FramingRoute(const SglangHttpRequestV1& request, const OllamaDiscovery* discovery);

    std::string_view method;
    std::string_view path;
    TokenizationRoute tokenization;
    bool count_overridden;
};

FramingRoute::FramingRoute(const SglangHttpRequestV1& request, const OllamaDiscovery* discovery)
    : method(view(request.method)), path(matchable_route_path(view(request.path))),
      tokenization(tokenization_route({method, path})),
      count_overridden(tokenization == TokenizationRoute::anthropic_count &&
                       (discovery != nullptr) && discovery->overrides_count(view(request.path))) {
    if (count_overridden)
        tokenization = TokenizationRoute::none;
}

void write_framing_error(const Socket& connection, const FramingRoute& route,
                         std::string_view status, const char* message) {
    if (route.path == anthropic_count_route && !route.count_overridden) {
        write_anthropic_error(connection, status, "invalid_request_error", message);
    } else if (route.tokenization != TokenizationRoute::none ||
               route.path == separate_reasoning_route || route.path == parse_function_call_route ||
               route.path == score_route) {
        write_tokenization_error(connection, {status, status.substr(4), message});
    } else {
        write_error(connection, status, message);
    }
}
}

int validate_http_headers(const ServingConnections& connections, const OllamaDiscovery* discovery,
                          const SglangHttpRequestV1& input) noexcept {
    try {
        const FramingRoute route(input, discovery);
        const auto length = (input.content_length_present != 0)
                                ? std::optional{input.content_length}
                                : std::nullopt;
        try {
            validate_request_headers(route.method, route.path, length, content_type(input),
                                     route.tokenization);
            return 1;
        } catch (const HttpError& error) {
            const Socket socket(input.socket_fd, input.receipt, connections.cancelled());
            write_framing_error(socket, route, error.status, error.what());
        }
    } catch (...) {
        input.receipt.record_response(input.receipt.context, 500, 1);
    }
    return 0;
}

void write_http_framing_error(const ServingConnections& connections,
                              const OllamaDiscovery* discovery, const SglangHttpRequestV1& input,
                              const char* status, const char* message) noexcept {
    const Socket socket(input.socket_fd, input.receipt, connections.cancelled());
    try {
        write_framing_error(socket, FramingRoute(input, discovery), status, message);
    } catch (...) {
        socket.record_response(500, true);
    }
}

void dispatch_http_request(ServingConnections& connections,
                           const SglangHttpRequestV1& input) noexcept {
    Socket socket(input.socket_fd, input.receipt, connections.cancelled());
    try {
        HttpRequest request{
            std::string(view(input.method)), std::string(view(input.path)),
            std::string(view(input.body)),   std::string(view(input.host)),
            std::string(view(input.query)),
        };
        classify_content_type(request, content_type(input));
        connections.dispatch(socket, std::move(request));
    } catch (...) {
        socket.record_response(500, true);
    }
}

Socket::Socket(int descriptor) : descriptor_(descriptor) {
}

Socket::Socket(int descriptor, SglangHttpReceiptV1 receipt, const std::atomic<bool>& cancelled)
    : descriptor_(descriptor), receipt_(receipt), cancelled_(&cancelled) {
    receipt_.retain(receipt_.context);
}

Socket::~Socket() {
    if (receipt_.release != nullptr) {
        if ((status_ != 0) || failed_)
            receipt_.record_response(receipt_.context, status_, static_cast<int>(failed_));
        receipt_.release(receipt_.context);
    } else if (descriptor_ >= 0) {
        close(descriptor_);
    }
}

Socket::Socket(Socket&& other) noexcept
    : descriptor_(std::exchange(other.descriptor_, -1)),
      receipt_(std::exchange(other.receipt_, {})), cancelled_(other.cancelled_),
      status_(other.status_), failed_(other.failed_) {
}

int Socket::get() const {
    return descriptor_;
}

bool Socket::stopped() const {
    return (cancelled_ != nullptr) && cancelled_->load();
}

void Socket::record_response(int status, bool failed) const {
    if (status_ == 0)
        status_ = status;
    failed_ = failed_ || failed;
}

HttpError::HttpError(std::string_view status, const char* message)
    : std::runtime_error(message), status(status) {
}

std::string random_request_id(std::string_view prefix, std::random_device& random) {
    constexpr std::string_view hex = "0123456789abcdef";
    std::string id;
    id.reserve(prefix.size() + 32);
    id += prefix;
    for (int part = 0; part < 4; ++part) {
        auto value = static_cast<std::uint32_t>(random());
        for (int digit = 0; digit < 8; ++digit) {
            id += hex[value & 15];
            value >>= 4;
        }
    }
    id[prefix.size() + 12] = '4';
    const auto variant = prefix.size() + 16;
    id[variant] = hex[8 + (hex.find(id[variant]) & 3)];
    return id;
}

std::string random_request_id(std::string_view prefix) {
    std::random_device random;
    return random_request_id(prefix, random);
}

std::string decode_url(std::string_view text, bool form) {
    std::string decoded;
    decoded.reserve(text.size());
    while (!text.empty()) {
        if (text.front() == '%' && text.size() >= 3) {
            unsigned byte = 0;
            const auto* const end = text.data() + 3;
            const auto parsed = std::from_chars(text.data() + 1, end, byte, 16);
            if (parsed.ec == std::errc{} && parsed.ptr == end) {
                decoded += static_cast<char>(byte);
                text.remove_prefix(3);
                continue;
            }
        }
        decoded += form && text.front() == '+' ? ' ' : text.front();
        text.remove_prefix(1);
    }
    if (valid_utf8(decoded)) {
        return decoded;
    }
    Utf8Stream utf8;
    auto repaired = utf8.push(decoded);
    repaired += utf8.finish();
    return repaired;
}

std::string_view matchable_route_path(std::string_view path) {
    if (!path.empty() && path.back() == '\n') {
        path.remove_suffix(1);
    }
    return path;
}

std::string_view HttpRequest::route_path() const {
    return matchable_route_path(path);
}

GenerateRoute generate_route(RouteTarget target) {
    const auto [method, route] = target;
    if (route != "/generate") {
        return GenerateRoute::none;
    }
    return method == "POST" || method == "PUT" ? GenerateRoute::allowed
                                               : GenerateRoute::method_not_allowed;
}

TokenizationRoute tokenization_route(RouteTarget target) {
    const auto [method, path] = target;
    if (method == "POST") {
        if (path == anthropic_count_route) {
            return TokenizationRoute::anthropic_count;
        }
        if (path == "/tokenize" || path == "/v1/tokenize") {
            return TokenizationRoute::tokenize;
        }
        if (path == "/detokenize" || path == "/v1/detokenize") {
            return TokenizationRoute::detokenize;
        }
    }
    return TokenizationRoute::none;
}

bool disconnected(const Socket& connection) {
    if (connection.stopped()) {
        return true;
    }
    pollfd ready{connection.get(), 0, 0};
    const int count = poll(&ready, 1, 0);
    return (count < 0 && errno != EINTR) ||
           ((static_cast<unsigned>(ready.revents) & static_cast<unsigned>(terminal_events)) != 0U);
}

static bool write_response(const Socket& connection, std::string_view status,
                           std::string_view content_type, std::string_view body,
                           std::string_view header = std::string_view{}, bool head_only = false) {
    std::string response = "HTTP/1.1 ";
    response += status;
    response += "\r\nConnection: close";
    if (!content_type.empty()) {
        response += "\r\nContent-Type: ";
        response += content_type;
    }
    response += header;
    response += "\r\nContent-Length: ";
    response += std::to_string(body.size());
    response += "\r\n\r\n";
    if (!head_only) {
        response += body;
    }
    int code = 0;
    std::from_chars(status.data(), status.data() + status.size(), code);
    const bool sent = send_all(connection, response);
    connection.record_response(code, !sent);
    return sent;
}

bool write_json(const Socket& connection, std::string_view status, std::string_view json,
                bool head_only) {
    return write_response(connection, status, "application/json", json, {}, head_only);
}

void write_raw_response(const Socket& connection, std::string_view status, std::string_view body,
                        std::string_view content_type) {
    write_response(connection, status, content_type, body);
}

void write_method_not_allowed(const Socket& connection, std::string_view methods, bool head_only) {
    std::string header = "\r\nAllow: ";
    header += methods;
    write_response(connection, "405 Method Not Allowed", "application/json",
                   R"({"detail":"Method Not Allowed"})", header, head_only);
}

static bool valid_redirect_host(std::string_view authority) {
    const auto end = authority.find(':', authority.front() == '[' ? authority.find(']') : 0);
    const auto host = authority.substr(0, end);
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
        in6_addr address{};
        const std::string literal(host.substr(1, host.size() - 2));
        if (inet_pton(AF_INET6, literal.c_str(), &address) != 1) {
            return false;
        }
    } else if (host.empty() || std::any_of(host.begin(), host.end(), [](unsigned char character) {
                   return !ascii_alphanumeric(character) &&
                          std::string_view("._~%!$&'()*+,;=-").find(static_cast<char>(character)) ==
                              std::string_view::npos;
               })) {
        return false;
    }
    if (end == std::string_view::npos) {
        return true;
    }
    unsigned port = 0;
    const auto* const last = authority.data() + authority.size();
    const auto parsed = std::from_chars(authority.data() + end + 1, last, port);
    return parsed.ec == std::errc{} && parsed.ptr == last && port <= 65535;
}

static std::string redirect_host(const Socket& connection, std::string_view host) {
    if (!host.empty() && valid_redirect_host(host)) {
        return std::string(host);
    }
    sockaddr_in address{};
    socklen_t length = sizeof(address);
    if (getsockname(connection.get(), reinterpret_cast<sockaddr*>(&address), &length) == 0 &&
        address.sin_family == AF_INET) {
        const auto port = ntohs(address.sin_port);
        if (port != 80) {
            return "127.0.0.1:" + std::to_string(port);
        }
    }
    return "127.0.0.1";
}

static void append_redirect_url(std::string& header, std::string_view text) {
    constexpr std::string_view safe = "-._~:/%#?=@[]!$&'()*+,;";
    constexpr std::string_view hex = "0123456789ABCDEF";
    for (const unsigned char byte : text) {
        if (ascii_alphanumeric(byte) ||
            safe.find(static_cast<char>(byte)) != std::string_view::npos) {
            header += static_cast<char>(byte);
        } else {
            header += '%';
            header += hex[byte >> 4];
            header += hex[byte & 0xf];
        }
    }
}

void write_redirect(const Socket& connection, const HttpRequest& request, std::string_view path) {
    std::string header = "\r\nLocation: http://" + redirect_host(connection, request.host);
    append_redirect_url(header, path);
    if (!request.query.empty()) {
        header += '?';
        append_redirect_url(header, request.query);
    }
    write_response(connection, "307 Temporary Redirect", {}, {}, header);
}

void write_get_only(const Socket& connection, bool head_only) {
    write_method_not_allowed(connection, "GET", head_only);
}

void write_tokenization_error(const Socket& connection, ProtocolError error) {
    const auto [status, type, message] = error;
    std::string body = R"({"object":"error","message":)";
    json::append_quoted(body, message);
    body += R"(,"type":)";
    json::append_quoted(body, type);
    body += R"(,"param":null,"code":)";
    body += status.substr(0, 3);
    body += '}';
    write_json(connection, status, body);
}

std::string anthropic_error_body(AnthropicError error) {
    const auto [type, message] = error;
    std::string body = R"({"type":"error","error":{"type":)";
    json::append_quoted(body, type);
    body += R"(,"message":)";
    json::append_quoted(body, message);
    body += "}}";
    return body;
}

void write_anthropic_error(const Socket& connection, std::string_view status, std::string_view type,
                           std::string_view message) {
    write_json(connection, status, anthropic_error_body({type, message}));
}

void write_internal_server_error(const Socket& connection) {
    write_response(connection, "500 Internal Server Error", "text/plain; charset=utf-8",
                   "Internal Server Error");
}

void write_readiness(const Socket& connection, bool ready) {
    if (ready) {
        write_json(connection, "200 OK", R"({"ready":true})");
    } else {
        write_json(connection, "503 Service Unavailable",
                   R"({"ready":false,"reason":"worker_failed"})");
    }
}

void write_generation_health(const Socket& connection, bool healthy) {
    const bool ready = healthy && !connection.stopped();
    const bool sent = send_all(
        connection,
        ready
            ? "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            : "HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
        true);
    connection.record_response(ready ? 200 : 503, !sent);
}

bool write_metrics(const Socket& connection, std::string_view body) {
    return write_response(connection, "200 OK", "text/plain; version=0.0.4", body);
}

EventStream::EventStream(const Socket& connection, Format format)
    : connection_(&connection), format_(format) {
}

EventStream::~EventStream() {
    if (started() && !ended_)
        fail();
}

void EventStream::fail() {
    connection_->record_response(200, true);
}

bool EventStream::started() const {
    return last_write_.has_value();
}

bool EventStream::send(std::string_view bytes) {
    if (!send_all(*connection_, bytes)) {
        fail();
        return false;
    }
    last_write_ = std::chrono::steady_clock::now();
    return true;
}

bool EventStream::start() {
    if (started())
        return true;
    const bool sent =
        format_ == Format::ndjson
            ? send("HTTP/1.1 200 OK\r\nConnection: close\r\n"
                   "Content-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\n\r\n")
            : send("HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: text/event-stream\r\n"
                   "Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n");
    connection_->record_response(200, !sent);
    return sent;
}

bool EventStream::poll() {
    return format_ == Format::ndjson || !last_write_ ||
           std::chrono::steady_clock::now() - *last_write_ < std::chrono::seconds(15) ||
           send("3\r\n:\n\n\r\n");
}

bool EventStream::write(std::string_view data, std::string_view event) {
    const bool sse = format_ == Format::sse;
    const auto event_size = event.empty() ? 0 : event.size() + 8;
    char size[2 * sizeof(std::size_t)];
    const auto length = data.size() + (sse ? 8 + event_size : 1);
    const auto encoded = std::to_chars(size, size + sizeof(size), length, 16);
    std::string chunk(size, encoded.ptr);
    chunk += "\r\n";
    if (sse && !event.empty()) {
        chunk += "event: ";
        chunk += event;
        chunk += '\n';
    }
    if (sse)
        chunk += "data: ";
    chunk += data;
    chunk += sse ? "\n\n\r\n" : "\n\r\n";
    return send(chunk);
}

bool EventStream::end() {
    ended_ = send("0\r\n\r\n");
    return ended_;
}

}
