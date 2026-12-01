#include "sglang/http_transport/detail/http.h"

#include "sglang/json.h"
#include "sglang/utf8.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <list>
#include <memory>
#include <netinet/tcp.h>
#include <optional>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace sglang::http_transport {
namespace {

constexpr std::size_t max_header_bytes = 8192;
constexpr auto io_timeout = std::chrono::seconds(5);
constexpr auto reader_idle_grace = std::chrono::milliseconds(250);
constexpr unsigned terminal_events = POLLHUP | POLLERR | POLLNVAL;
constexpr std::size_t poll_controls = 2;

struct ErrorResponse {
    const char* status;
    const char* message;
};

class FramingError : public std::exception {
  public:
    explicit FramingError(ErrorResponse response) : response(response) {
    }

    ErrorResponse response;
};

struct Request {
    std::string_view method;
    std::string path;
    std::string_view host;
    std::string_view query;
    std::string body;
    std::optional<std::string_view> content_type;
    std::optional<std::size_t> content_length;
};

class Receipt {
  public:
    Receipt(FileDescriptor&& fd, Admission&& admission);
    ~Receipt();
    Receipt(const Receipt&) = delete;
    Receipt& operator=(const Receipt&) = delete;
    Receipt(Receipt&&) = delete;
    Receipt& operator=(Receipt&&) = delete;

    static void retain(void* context);
    static void release(void* context);
    static void record_response(void* context, int status, int failed);

    int fd() const;

  private:
    Admission admission_;
    FileDescriptor fd_;
    std::atomic<unsigned> references_{1};
    std::atomic<int> status_{0};
    std::atomic<bool> failed_{false};
};

Receipt::Receipt(FileDescriptor&& fd, Admission&& admission)
    : admission_(std::move(admission)), fd_(std::move(fd)) {
}

Receipt::~Receipt() {
    const int status = status_.load(std::memory_order_relaxed);
    admission_.finish(failed_.load(std::memory_order_relaxed) || status < 200 || status >= 400);
}

void Receipt::retain(void* context) {
    auto* receipt = static_cast<Receipt*>(context);
    receipt->references_.fetch_add(1, std::memory_order_relaxed);
}

void Receipt::release(void* context) {
    auto* receipt = static_cast<Receipt*>(context);
    if (receipt->references_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        delete receipt;
    }
}

void Receipt::record_response(void* context, int status, int failed) {
    auto* receipt = static_cast<Receipt*>(context);
    if (status >= 200) {
        int expected = 0;
        receipt->status_.compare_exchange_strong(expected, status, std::memory_order_relaxed);
    }
    if (failed != 0 || status >= 400) {
        receipt->failed_.store(true, std::memory_order_relaxed);
    }
}

int Receipt::fd() const {
    return fd_.get();
}

[[noreturn]] void socket_error(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

bool has_event(short returned_events, unsigned mask) {
    return (static_cast<unsigned short>(returned_events) & mask) != 0;
}

int poll_timeout(HttpClock::time_point deadline) {
    if (deadline == HttpClock::time_point::max()) {
        return -1;
    }
    const auto remaining =
        std::chrono::ceil<std::chrono::milliseconds>(deadline - HttpClock::now());
    return static_cast<int>(std::max<std::int64_t>(0, remaining.count()));
}

bool send_all(int fd, std::string_view bytes) {
    const auto deadline = HttpClock::now() + io_timeout;
    while (!bytes.empty()) {
        const auto count = send(fd, bytes.data(), bytes.size(), MSG_NOSIGNAL);
        if (count > 0) {
            bytes.remove_prefix(static_cast<std::size_t>(count));
        } else if (count == 0 || (errno != EINTR && errno != EAGAIN)) {
            return false;
        } else if (errno == EAGAIN) {
            pollfd ready{fd, POLLOUT, 0};
            const int result = poll(&ready, 1, poll_timeout(deadline));
            if (result == 0 || (result < 0 && errno != EINTR) ||
                has_event(ready.revents, terminal_events)) {
                return false;
            }
        }
        if (!bytes.empty() && HttpClock::now() >= deadline) {
            return false;
        }
    }
    return true;
}

void write_error(int fd, ErrorResponse error, bool head_only) {
    std::string body = R"({"error":{"message":)";
    json::append_quoted(body, error.message);
    body += "}}";
    write_http_json(fd, error.status, body, head_only);
}

std::string_view take_line(std::string_view& headers) {
    const auto end = headers.find("\r\n");
    if (end == std::string_view::npos) {
        throw FramingError({"400 Bad Request", "Expected CRLF in HTTP headers"});
    }
    const auto line = headers.substr(0, end);
    headers.remove_prefix(end + 2);
    return line;
}

std::string_view trim(std::string_view text) {
    const auto begin = text.find_first_not_of(" \t");
    return begin == std::string_view::npos
               ? std::string_view{}
               : text.substr(begin, text.find_last_not_of(" \t") - begin + 1);
}

bool token_character(char character) {
    return (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
           (character >= '0' && character <= '9') ||
           std::string_view("!#$%&'*+-.^_`|~").find(character) != std::string_view::npos;
}

bool ascii_case_equal(std::string_view left, std::string_view right) {
    const auto lower = [](char character) {
        return character >= 'A' && character <= 'Z' ? character + ('a' - 'A') : character;
    };
    return std::equal(left.begin(), left.end(), right.begin(), right.end(),
                      [&](char first, char second) { return lower(first) == lower(second); });
}

std::string decode_path(std::string_view text) {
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
        decoded += text.front();
        text.remove_prefix(1);
    }
    if (valid_utf8(decoded)) {
        return decoded;
    }
    return repair_utf8(decoded);
}

std::string_view route_path(std::string_view path) {
    if (!path.empty() && path.back() == '\n') {
        path.remove_suffix(1);
    }
    return path;
}

Request parse_request_line(std::string_view line) {
    const auto first = line.find(' ');
    const auto last = line.rfind(' ');
    const auto method = line.substr(0, first);
    if (first == last || method.empty() || line.substr(last + 1) != "HTTP/1.1" ||
        !std::all_of(method.begin(), method.end(), token_character)) {
        throw FramingError({"400 Bad Request", "Expected an HTTP/1.1 request line"});
    }
    const auto target = line.substr(first + 1, last - first - 1);
    if (target.empty() || target.front() != '/' ||
        std::any_of(target.begin(), target.end(),
                    [](unsigned char character) { return character <= 32 || character >= 127; })) {
        throw FramingError({"400 Bad Request", "Expected an HTTP origin-form request target"});
    }
    const auto separator = target.find('?');
    const auto query =
        separator == std::string_view::npos ? std::string_view{} : target.substr(separator + 1);
    return {method, decode_path(target.substr(0, separator)), {}, query, {}, {}, {}};
}

struct Header {
    std::string_view name;
    std::string_view value;
};

void set_header(Request& request, Header header) {
    const auto [name, value] = header;
    if (ascii_case_equal(name, "Host")) {
        if (!request.host.empty() || value.empty()) {
            throw FramingError({"400 Bad Request", "Expected one nonempty Host header"});
        }
        request.host = value;
    } else if (ascii_case_equal(name, "Content-Length")) {
        if (request.content_length || value.empty()) {
            throw FramingError({"400 Bad Request", "Invalid Content-Length"});
        }
        std::size_t size = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), size);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
            throw FramingError({"400 Bad Request", "Invalid Content-Length"});
        }
        request.content_length = size;
    } else if (ascii_case_equal(name, "Content-Type")) {
        if (request.content_type) {
            throw FramingError({"400 Bad Request", "Expected one Content-Type header"});
        }
        request.content_type = value;
    } else if (ascii_case_equal(name, "Transfer-Encoding") ||
               ascii_case_equal(name, "Content-Encoding") || ascii_case_equal(name, "Expect")) {
        throw FramingError({"400 Bad Request", "Unsupported HTTP request encoding or expectation"});
    }
}

void parse_headers(std::string_view headers, Request& request) {
    while (!headers.empty()) {
        const auto line = take_line(headers);
        const auto colon = line.find(':');
        const auto name = line.substr(0, colon);
        if (colon == std::string_view::npos || name.empty() ||
            !std::all_of(name.begin(), name.end(), token_character)) {
            throw FramingError({"400 Bad Request", "Invalid HTTP header"});
        }
        const auto value = trim(line.substr(colon + 1));
        if (std::any_of(value.begin(), value.end(), [](unsigned char character) {
                return (character < 32 && character != '\t') || character == 127;
            })) {
            throw FramingError({"400 Bad Request", "Invalid HTTP header value"});
        }
        set_header(request, {name, value});
    }
    if (request.host.empty()) {
        throw FramingError({"400 Bad Request", "Missing Host header"});
    }
}

class IncomingRequest {
  public:
    IncomingRequest(FileDescriptor connection, bool control_only, Transport& transport);
    int fd() const;
    HttpClock::time_point deadline() const;
    HttpClock::time_point replace_after(bool update_pending) const;
    bool read(short events, Transport& transport);

  private:
    bool read_headers(Transport& transport);
    void framing_error(const FramingError& error);
    void prepare_receipt();
    SglangHttpRequestV1 view(const Request& request) const;

    Admission admission_;
    FileDescriptor connection_;
    bool control_only_;
    std::unique_ptr<Receipt, decltype(&Receipt::release)> receipt_{nullptr, Receipt::release};
    HttpClock::time_point last_read_ = HttpClock::now();
    HttpClock::time_point deadline_ = last_read_ + io_timeout;
    std::string headers_;
    std::optional<Request> request_;
    const SglangHttpV1* api_ = nullptr;
    void* context_ = nullptr;
};

IncomingRequest::IncomingRequest(FileDescriptor connection, bool control_only, Transport& transport)
    : admission_(control_only ? Admission() : Admission(transport)),
      connection_(std::move(connection)), control_only_(control_only) {
}

int IncomingRequest::fd() const {
    return receipt_ ? receipt_->fd() : connection_.get();
}

HttpClock::time_point IncomingRequest::deadline() const {
    return deadline_;
}

HttpClock::time_point IncomingRequest::replace_after(bool update_pending) const {
    if (update_pending && (admission_ || receipt_)) {
        return HttpClock::time_point::max();
    }
    return last_read_ + reader_idle_grace;
}

SglangStringV1 view_string(std::string_view value) {
    return {value.empty() ? "" : value.data(), value.size()};
}

SglangHttpRequestV1 IncomingRequest::view(const Request& request) const {
    return {
        view_string(request.method),
        view_string(request.path),
        view_string(request.body),
        view_string(request.host),
        view_string(request.query),
        view_string(request.content_type.value_or(std::string_view{})),
        request.content_length.value_or(0),
        static_cast<int>(request.content_type.has_value()),
        static_cast<int>(request.content_length.has_value()),
        fd(),
        {receipt_.get(), Receipt::retain, Receipt::release, Receipt::record_response},
    };
}

void IncomingRequest::prepare_receipt() {
    api_ = &admission_.api();
    context_ = admission_.context();
    receipt_.reset(new Receipt(std::move(connection_), std::move(admission_)));
}

void IncomingRequest::framing_error(const FramingError& error) {
    if (!request_) {
        write_error(fd(), error.response, false);
        return;
    }
    const auto& request = *request_;
    if (is_probe(request.method, request.content_length.value_or(0), route_path(request.path))) {
        admission_.discard();
    } else if (admission_) {
        prepare_receipt();
        if (api_->write_framing_error != nullptr) {
            const auto framed = view(request);
            api_->write_framing_error(context_, &framed, error.response.status,
                                      error.response.message);
            return;
        }
    }
    write_error(fd(), error.response, request.method == "HEAD");
}

bool IncomingRequest::read_headers(Transport& transport) {
    const auto end = headers_.find("\r\n\r\n");
    if (end == std::string::npos) {
        if (headers_.size() == max_header_bytes) {
            throw FramingError(
                {"431 Request Header Fields Too Large", "HTTP headers exceed 8 KiB"});
        }
        return true;
    }
    std::string_view fields(headers_.data(), end + 2);
    request_.emplace(parse_request_line(take_line(fields)));
    auto& request = *request_;
    parse_headers(fields, request);
    const auto length = request.content_length.value_or(0);
    if (length > transport.max_body_bytes()) {
        const auto maximum = transport.max_body_bytes();
        const auto reason = maximum == 2 * std::size_t{1024} * 1024
                                ? std::string("Request body exceeds 2 MiB")
                                : "Request body exceeds " + std::to_string(maximum) + " bytes";
        framing_error(FramingError({"413 Content Too Large", reason.c_str()}));
        return false;
    }
    if (is_probe(request.method, length, route_path(request.path))) {
        admission_.discard();
    } else {
        if (!admission_) {
            transport.reject();
            const char* const message =
                control_only_ ? "HTTP readers are occupied" : "No HTTP package is ready";
            write_error(fd(), {"503 Service Unavailable", message}, request.method == "HEAD");
            return false;
        }
        prepare_receipt();
        if (api_->validate_headers != nullptr) {
            const auto request_headers = view(request);
            if (api_->validate_headers(context_, &request_headers) == 0) {
                return false;
            }
        }
    }
    request.body.assign(std::string_view(headers_).substr(end + 4, length));
    return true;
}

bool IncomingRequest::read(short events, Transport& transport) {
    if (deadline_ <= HttpClock::now() || has_event(events, terminal_events)) {
        return false;
    }
    if (!has_event(events, POLLIN)) {
        return true;
    }
    char buffer[16 * 1024];
    auto& bytes = request_ ? request_->body : headers_;
    const auto limit = request_ ? request_->content_length.value_or(0) : max_header_bytes;
    const auto count = recv(fd(), buffer, std::min(sizeof(buffer), limit - bytes.size()), 0);
    if (count <= 0) {
        return count < 0 && (errno == EAGAIN || errno == EINTR);
    }
    last_read_ = HttpClock::now();
    bytes.append(buffer, static_cast<std::size_t>(count));
    try {
        if (!request_ && !read_headers(transport)) {
            return false;
        }
    } catch (const FramingError& error) {
        framing_error(error);
        return false;
    }
    if (!request_ || request_->body.size() != request_->content_length.value_or(0)) {
        return true;
    }
    if (receipt_) {
        const auto request = view(*request_);
        api_->dispatch(context_, &request);
    } else {
        transport.respond(fd(), request_->method, request_->body.size(),
                          route_path(request_->path));
    }
    return false;
}

FileDescriptor accept_connection(int listener) {
    FileDescriptor client(accept4(listener, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK));
    if (client.get() < 0) {
        if (errno != EINTR && errno != EAGAIN && errno != ECONNABORTED) {
            socket_error("Accept connection");
        }
        return client;
    }
    const int enable = 1;
    if (setsockopt(client.get(), IPPROTO_TCP, TCP_NODELAY, &enable, sizeof(enable)) < 0) {
        return FileDescriptor(-1);
    }
    return client;
}

void accept_next(int listener, std::list<IncomingRequest>& incoming, std::size_t capacity,
                 Transport& transport) {
    const bool draining = transport.draining();
    const auto limit = capacity + static_cast<std::size_t>(draining);
    if (incoming.size() > limit) {
        return;
    }
    auto replace = incoming.end();
    if (incoming.size() == limit) {
        const auto now = HttpClock::now();
        replace = std::find_if(incoming.begin(), incoming.end(), [&](const auto& request) {
            if (request.replace_after(draining) > now) {
                return false;
            }
            pollfd ready{request.fd(), POLLIN, 0};
            return poll(&ready, 1, 0) == 0;
        });
        if (replace == incoming.end()) {
            return;
        }
    }
    auto connection = accept_connection(listener);
    if (connection.get() >= 0) {
        if (replace != incoming.end()) {
            incoming.erase(replace);
        }
        incoming.emplace_back(std::move(connection), incoming.size() >= capacity, transport);
    }
}

HttpClock::time_point prepare_readers(std::vector<pollfd>& sockets,
                                      const std::list<IncomingRequest>& incoming,
                                      const Transport& transport) {
    const auto capacity = static_cast<std::size_t>(transport.reader_capacity());
    const bool draining = transport.draining();
    const auto limit = capacity + static_cast<std::size_t>(draining);
    const auto now = HttpClock::now();
    auto deadline = HttpClock::time_point::max();
    short accept_events = incoming.size() < limit ? POLLIN : 0;
    for (const auto& request : incoming) {
        sockets.push_back({request.fd(), POLLIN, 0});
        deadline = std::min(deadline, request.deadline());
        if (incoming.size() == limit) {
            const auto replace = request.replace_after(draining);
            if (replace <= now) {
                accept_events = POLLIN;
            } else {
                deadline = std::min(deadline, replace);
            }
        }
    }
    sockets.front().events = accept_events;
    return deadline;
}

}

FileDescriptor::FileDescriptor(int fd) : fd_(fd) {
}

FileDescriptor::~FileDescriptor() {
    if (fd_ >= 0) {
        close(fd_);
    }
}

FileDescriptor::FileDescriptor(FileDescriptor&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)) {
}

int FileDescriptor::get() const {
    return fd_;
}

const SglangHttpV1* http_api(const SglangCapabilityV1& capability) {
    const auto* api = static_cast<const SglangHttpV1*>(capability.api);
    return api != nullptr && api->struct_size >= sizeof(SglangHttpV1) && api->dispatch != nullptr
               ? api
               : nullptr;
}

void write_http_json(int fd, std::string_view status, std::string_view body, bool head_only,
                     std::string_view extra_headers) {
    std::string response = "HTTP/1.1 ";
    response += status;
    response += "\r\nConnection: close\r\nContent-Type: application/json";
    response += extra_headers;
    response += "\r\nContent-Length: ";
    response += std::to_string(body.size());
    response += "\r\n\r\n";
    if (!head_only) {
        response += body;
    }
    send_all(fd, response);
}

FileDescriptor listen_http(int port) {
    FileDescriptor listener(socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
    const int enable = 1;
    if (listener.get() < 0 ||
        setsockopt(listener.get(), SOL_SOCKET, SO_REUSEADDR, &enable, sizeof(enable)) < 0) {
        socket_error("Create loopback listener");
    }
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<std::uint16_t>(port));
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(listener.get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0 ||
        listen(listener.get(), minimum_listen_backlog) < 0) {
        socket_error("Listen on 127.0.0.1");
    }
    return listener;
}

void serve_http(const FileDescriptor& listener, const FileDescriptor& notification,
                Transport& transport) {
    std::list<IncomingRequest> incoming;
    std::vector<pollfd> sockets;
    while (!transport.stopping()) {
        sockets.clear();
        sockets.push_back({listener.get(), 0, 0});
        sockets.push_back({notification.get(), POLLIN, 0});
        const auto deadline = prepare_readers(sockets, incoming, transport);
        if (poll(sockets.data(), sockets.size(), poll_timeout(deadline)) < 0) {
            if (errno == EINTR) {
                continue;
            }
            socket_error("Poll HTTP connections");
        }
        if (has_event(sockets[0].revents, terminal_events) ||
            has_event(sockets[1].revents, terminal_events)) {
            throw std::runtime_error("HTTP listener or control descriptor closed unexpectedly");
        }
        if (has_event(sockets[1].revents, POLLIN)) {
            transport.consume_notification();
            continue;
        }
        std::size_t index = poll_controls;
        for (auto it = incoming.begin(); it != incoming.end();) {
            if (it->read(sockets[index++].revents, transport)) {
                ++it;
            } else {
                it = incoming.erase(it);
            }
        }
        if (has_event(sockets.front().revents, POLLIN)) {
            accept_next(listener.get(), incoming,
                        static_cast<std::size_t>(transport.reader_capacity()), transport);
        }
    }
}

}
