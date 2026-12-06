#pragma once

#include "sglang/generation_scheduler/detail/dep_model.h"
#include "sglang/generation_scheduler/detail/scheduler_config.h"

namespace sglang::server {

class DepService {
  public:
    struct Job;
    using Ticket = std::vector<std::shared_ptr<Job>>;
    using Clock = std::chrono::steady_clock;

    DepService(SchedulerProviders providers, const SchedulerOptions& options);
    ~DepService();
    DepService(const DepService&) = delete;
    DepService& operator=(const DepService&) = delete;
    DepService(DepService&&) = delete;
    DepService& operator=(DepService&&) = delete;
    Ticket submit(std::vector<BatchPrompt> prompts);
    void cancel(const Ticket& ticket) noexcept;
    void drain(const Ticket& ticket) noexcept;
    DecoderResult consume(const Ticket& ticket, const DecoderCallbacks& callbacks);
    bool consume_batch(const Ticket& ticket, const BatchCallbacks& callbacks);
    void notify_abort() noexcept;
    void quiesce();
    bool ready() const;
    void rethrow_failure() const;
    BatchRuntimeState runtime_state() const;
    BatchMetrics metrics() const;
    bool reset_prefix_cache();
    bool wait_for_generation(Clock::time_point since, Clock::time_point deadline,
                             const std::function<bool()>& cancelled);
    bool start_profile(std::string name, std::size_t iterations);
    std::optional<BatchProfile> stop_profile();

  private:
    struct State;
    std::unique_ptr<State> state_;
};

}
