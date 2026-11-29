#pragma once

#include "sglang/core/plugin_api.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>

namespace reader_queue {

using Clock = std::chrono::steady_clock;
inline constexpr auto timeout = std::chrono::seconds(3);
inline constexpr int capacity = 2;

void require(bool condition, const char* message);
SglangCapabilityV1 scheduler_capability();

struct Gate {
    bool entered = false;
    bool released = false;
    int slot = -1;
    std::optional<bool> sent;
};

class Gates {
  public:
    void enter(Gate& gate, int slot = -1);
    int wait_entered(const Gate& gate);
    void release(Gate& gate);
    void wait_released(const Gate& gate);
    void record(Gate& gate, bool sent);
    bool finished(const Gate& gate);
    void expect_write(const Gate& gate, bool sent);
    void release_all();

  private:
    std::mutex mutex_;
    std::condition_variable changed_;
    bool stopped_ = false;
};

struct BufferedBurst {
    explicit BufferedBurst(int requests) noexcept;

    Gate accept;
    int remaining;
    bool started = false;
    std::atomic<int> preloaded{0};
};

struct Fixture {
    std::atomic<bool> abort_notified{false};
    Gates gates;
    Gate reset_ack;
    Gate restore_stop;
    std::atomic<int> listener{-1};
    std::atomic<bool> delay_reset{false};
    std::atomic<int> cache_resets{0};
    std::atomic<bool> worker_failed{false};
    std::atomic<bool> fail_accept{false};
    std::atomic<BufferedBurst*> buffered_burst{nullptr};
    BufferedBurst idle_burst{2};
    BufferedBurst saturated_burst{4};
};

Fixture& fixture();

}
