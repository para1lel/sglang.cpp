#pragma once
#include "sglang/core/plugin_api.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace sglang::serving_http {

class ServiceControl;
class Telemetry;

struct HttpReceipt {
    const std::uint32_t dp_rank;
    int fd = -1;
    ServiceControl* service = nullptr;
    std::uint64_t admitted_ns = 0;
    bool head = false;
    bool trailers = false;
    bool keep_alive = false;
    std::atomic<bool> reusable{false};
    explicit HttpReceipt(std::uint32_t rank) noexcept;
    ~HttpReceipt() noexcept;
    HttpReceipt(const HttpReceipt&) = delete;
    HttpReceipt& operator=(const HttpReceipt&) = delete;
    HttpReceipt(HttpReceipt&&) = delete;
    HttpReceipt& operator=(HttpReceipt&&) = delete;
    void complete(int status, bool failed, bool discard, bool reuse = false) noexcept;
};

struct HttpRequestView {
    int fd = -1;
    std::string_view method;
    std::string_view path;
    std::string_view query;
    std::string_view host;
    std::string_view body;
    std::string_view header_error;
    std::optional<std::string_view> content_type;
    std::optional<std::size_t> content_length;
    bool header_too_large = false;
    bool bad_header = false;
    bool body_too_large = false;
    std::shared_ptr<HttpReceipt> receipt;
};

class HttpApp {
  public:
    HttpApp();
    virtual ~HttpApp();
    HttpApp(const HttpApp&) = delete;
    HttpApp& operator=(const HttpApp&) = delete;
    HttpApp(HttpApp&&) = delete;
    HttpApp& operator=(HttpApp&&) = delete;
    virtual bool ready() const noexcept = 0;
    virtual std::string_view health_json() const noexcept = 0;
    virtual void handle(const HttpRequestView& request) = 0;
};

struct HttpPayload {
    std::string_view ctype;
    std::string_view body;
};

bool send_all(int fd, std::string_view data, const std::atomic<bool>* stop = nullptr);
bool start_stream(int fd, std::string_view ctype, bool trailers, const std::atomic<bool>* stop);
bool send_chunk(int fd, std::string_view data, const std::atomic<bool>* stop);
bool finish_chunks(int fd, bool trailers, const std::atomic<bool>* stop);
bool write_http(int fd, std::string_view status, HttpPayload payload, std::string_view extra = "",
                bool close = true, bool head = false, const std::atomic<bool>* stop = nullptr,
                bool trailers = false);

class HttpTransport {
  public:
    struct Impl;
    HttpTransport(int port, std::size_t max_body_bytes, const SglangHostV2* host,
                  ServiceControl& svc, Telemetry& tel, HttpApp* app, int dp_size);
    ~HttpTransport();
    HttpTransport(const HttpTransport&) = delete;
    HttpTransport& operator=(const HttpTransport&) = delete;
    HttpTransport(HttpTransport&&) = delete;
    HttpTransport& operator=(HttpTransport&&) = delete;

  private:
    std::unique_ptr<Impl> impl_;
};

}
