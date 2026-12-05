#pragma once

#include <atomic>
#include <functional>

namespace sglang::server {
class BatchService;
class Socket;
class ServingConnections;
}

namespace reader_queue {

class ReaderQueueTransport {
  public:
    explicit ReaderQueueTransport(int reader_capacity);
    ~ReaderQueueTransport();
    ReaderQueueTransport(const ReaderQueueTransport&) = delete;
    ReaderQueueTransport& operator=(const ReaderQueueTransport&) = delete;
    ReaderQueueTransport(ReaderQueueTransport&&) = delete;
    ReaderQueueTransport& operator=(ReaderQueueTransport&&) = delete;

    bool listening() const;
    sglang::server::Socket connect(bool reset_on_close, bool small_window) const;
    unsigned listen_backlog() const;
    void stop() const noexcept;
    void serve(sglang::server::ServingConnections& queue,
               const sglang::server::BatchService& service) const;

  private:
    std::reference_wrapper<const std::atomic<int>> listener_;
    const int reader_capacity_;
    const int stop_fd_;
};

}
