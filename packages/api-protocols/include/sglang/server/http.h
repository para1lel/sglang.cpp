#pragma once

#include "sglang/http_transport.h"

#include <atomic>
#include <chrono>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sglang::server {

class Socket {
  public:
    explicit Socket(int descriptor);
    Socket(int descriptor, SglangHttpReceiptV1 receipt, const std::atomic<bool>& cancelled);
    ~Socket();
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    Socket(Socket&& other) noexcept;
    Socket& operator=(Socket&&) = delete;

    int get() const;
    bool stopped() const;
    void record_response(int status, bool failed) const;

  private:
    int descriptor_;
    SglangHttpReceiptV1 receipt_{};
    const std::atomic<bool>* cancelled_ = nullptr;
    mutable int status_ = 0;
    mutable bool failed_ = false;
};

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    std::string host;
    std::string query;
    std::optional<bool> body_is_json = std::nullopt;
    bool body_is_application_json = false;

    std::string_view route_path() const;
};

std::string_view matchable_route_path(std::string_view path);
inline constexpr std::string_view separate_reasoning_route = "/separate_reasoning";
inline constexpr std::string_view parse_function_call_route = "/parse_function_call";
inline constexpr std::string_view anthropic_count_route = "/v1/messages/count_tokens";
inline constexpr std::string_view anthropic_messages_route = "/v1/messages";
inline constexpr std::string_view responses_route = "/v1/responses";
inline constexpr std::string_view score_route = "/v1/score";
inline constexpr std::string_view decisions_route = "/v1/decisions";
inline constexpr std::string_view systemone_route = "/v1/systemone";

enum class GenerateRoute { none, allowed, method_not_allowed };
enum class TokenizationRoute { none, tokenize, detokenize, anthropic_count };

struct HttpError : std::runtime_error {
    HttpError(std::string_view status, const char* message);

    std::string_view status;
};

class OllamaDiscovery;
class ServingConnections;

bool disconnected(const Socket& connection);
std::string decode_url(std::string_view text, bool form = false);
std::string random_request_id(std::string_view prefix, std::random_device& random);
std::string random_request_id(std::string_view prefix);
struct RouteTarget {
    std::string_view method;
    std::string_view path;
};

struct ProtocolError {
    std::string_view status;
    std::string_view type;
    std::string_view message;
};

struct AnthropicError {
    std::string_view type;
    std::string_view message;
};

GenerateRoute generate_route(RouteTarget target);
TokenizationRoute tokenization_route(RouteTarget target);
int validate_http_headers(const ServingConnections& connections, const OllamaDiscovery* discovery,
                          const SglangHttpRequestV1& input) noexcept;
void write_http_framing_error(const ServingConnections& connections,
                              const OllamaDiscovery* discovery, const SglangHttpRequestV1& input,
                              const char* status, const char* message) noexcept;
void dispatch_http_request(ServingConnections& connections,
                           const SglangHttpRequestV1& input) noexcept;
bool write_json(const Socket& connection, std::string_view status, std::string_view json,
                bool head_only = false);
void write_raw_response(const Socket& connection, std::string_view status, std::string_view body,
                        std::string_view content_type = std::string_view{});
void write_method_not_allowed(const Socket& connection, std::string_view methods, bool head_only);
void write_redirect(const Socket& connection, const HttpRequest& request, std::string_view path);
void write_get_only(const Socket& connection, bool head_only);
void write_tokenization_error(const Socket& connection, ProtocolError error);
void write_anthropic_error(const Socket& connection, std::string_view status, std::string_view type,
                           std::string_view message);
std::string anthropic_error_body(AnthropicError error);
void write_internal_server_error(const Socket& connection);
void write_readiness(const Socket& connection, bool ready);
void write_generation_health(const Socket& connection, bool healthy);
bool write_metrics(const Socket& connection, std::string_view body);

class EventStream {
  public:
    enum class Format { sse, ndjson };

    explicit EventStream(const Socket& connection, Format format = Format::sse);
    ~EventStream();
    EventStream(const EventStream&) = delete;
    EventStream& operator=(const EventStream&) = delete;
    EventStream(EventStream&&) = delete;
    EventStream& operator=(EventStream&&) = delete;

    bool started() const;
    bool start();
    bool poll();
    bool write(std::string_view data, std::string_view event = std::string_view{});
    void fail();
    bool end();

  private:
    bool send(std::string_view bytes);

    const Socket* connection_;
    Format format_;
    std::optional<std::chrono::steady_clock::time_point> last_write_;
    bool ended_ = false;
};

}
