#pragma once
#include "sglang/core/plugin_api.h"
#include "sglang/core/plugin_runtime.h"
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
namespace sglang::http {
struct HttpReceipt {
    int fd = -1;
    std::function<void(int, bool, bool)> done;
    bool finished = false;
    HttpReceipt();
    ~HttpReceipt() noexcept;
    HttpReceipt(const HttpReceipt&) = delete;
    HttpReceipt& operator=(const HttpReceipt&) = delete;
    HttpReceipt(HttpReceipt&&) = delete;
    HttpReceipt& operator=(HttpReceipt&&) = delete;
    void complete(int status, bool failed, bool discard) noexcept;
};
struct HttpRequestView {
    int fd = -1;
    std::string_view method, path, query, host, body, header_error;
    std::optional<std::string_view> content_type;
    std::optional<std::size_t> content_length;
    bool header_too_large = false, bad_header = false, body_too_large = false;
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
    virtual void validate_args(int argc, const char* const* argv) const = 0;
    virtual std::string_view usage() const noexcept = 0;
    virtual void start(core::PluginRuntime& runtime, int argc, const char* const* argv) = 0;
    virtual void stop() noexcept = 0;
    virtual void quiesce() = 0;
    virtual bool ready() const noexcept = 0;
    virtual void handle(const HttpRequestView& request) = 0;
};
bool send_all(int fd, std::string_view data, const std::atomic<bool>* stop = nullptr);
bool write_http(int fd, std::string_view status, std::string_view ctype, std::string_view body,
                std::string_view extra = "", bool close = true, bool head = false,
                const std::atomic<bool>* stop = nullptr);
int run_transport_server(int argc, const char* const* argv, HttpApp* app,
                         SglangCapabilityV1 extra_cap = SglangCapabilityV1(),
                         const char* extra_name = nullptr, const char* extra_ver = nullptr);
}
