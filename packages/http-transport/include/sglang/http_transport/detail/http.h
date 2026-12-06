#pragma once

#include "sglang/http_transport.h"
#include "sglang/service_control.h"
#include "sglang/telemetry.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string_view>
#include <thread>

namespace sglang::http_transport {

using HttpClock = std::chrono::steady_clock;
inline constexpr int minimum_listen_backlog = 16;

class FileDescriptor {
  public:
    explicit FileDescriptor(int fd);
    ~FileDescriptor();
    FileDescriptor(const FileDescriptor&) = delete;
    FileDescriptor& operator=(const FileDescriptor&) = delete;
    FileDescriptor(FileDescriptor&& other) noexcept;
    FileDescriptor& operator=(FileDescriptor&&) = delete;
    int get() const;

  private:
    int fd_;
};

class Transport;

class Admission {
  public:
    Admission() noexcept;
    explicit Admission(Transport& transport);
    ~Admission();
    Admission(const Admission&) = delete;
    Admission& operator=(const Admission&) = delete;
    Admission(Admission&& other) noexcept;
    Admission& operator=(Admission&&) = delete;

    explicit operator bool() const;
    const SglangHttpV1& api() const;
    void* context() const;
    void finish(bool failed) const;
    void discard();

  private:
    void release();

    Transport* transport_ = nullptr;
    SglangCapabilityV1 endpoint_{};
    SglangServiceReceiptV1 receipt_{};
};

class Transport {
  public:
    Transport(int port, const SglangHostV1& host, std::size_t max_body_bytes,
              SglangCapabilityV1 service, SglangCapabilityV1 telemetry);
    ~Transport();
    Transport(const Transport&) = delete;
    Transport& operator=(const Transport&) = delete;
    Transport(Transport&&) = delete;
    Transport& operator=(Transport&&) = delete;

    int start(SglangErrorV1* error);
    int stop(SglangErrorV1* error);
    int open(const SglangCompositionV1& composition, SglangErrorV1* error);
    void close(bool shutting_down);
    void quiesce();
    bool ready() const;
    bool claim(SglangCapabilityV1& endpoint, SglangServiceReceiptV1& receipt);
    void release();

    int reader_capacity() const;
    std::size_t max_body_bytes() const noexcept;
    bool draining() const;
    bool stopping() const;
    void reject() const;
    void consume_notification();

    void respond(int fd, std::string_view method, std::size_t body_size,
                 std::string_view path) const;

  private:
    void run() noexcept;
    void notify() const noexcept;
    void write_readiness(int fd) const;
    void write_status(int fd) const;

    FileDescriptor listener_;
    FileDescriptor notification_;
    const int port_;
    const std::size_t max_body_bytes_;
    const decltype(SglangHostV1::report_fatal) report_fatal_;
    void* const host_context_;
    const SglangServiceControlV1& service_;
    void* const service_context_;
    const SglangTelemetryV1& telemetry_;
    void* const telemetry_context_;
    std::uint64_t registration_ = 0;
    bool registered_ = false;
    std::thread reader_;
    mutable std::mutex mutex_;
    std::condition_variable idle_;
    SglangCapabilityV1 endpoint_{};
    std::size_t active_ = 0;
    bool accepting_ = false;
    bool reader_available_ = false;
    bool fence_requested_ = false;
    std::atomic<int> reader_capacity_{9};
    std::atomic<bool> draining_{true};
    std::atomic<bool> stopping_{false};
    std::atomic<bool> failed_{false};
};

const SglangHttpV1* http_api(const SglangCapabilityV1& capability);
bool is_probe(std::string_view method, std::size_t body_size, std::string_view path);
void write_http_json(int fd, std::string_view status, std::string_view body, bool head_only = false,
                     std::string_view extra_headers = std::string_view());
FileDescriptor listen_http(int port);

void serve_http(const FileDescriptor& listener, const FileDescriptor& notification,
                Transport& transport);

}
