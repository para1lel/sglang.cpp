#pragma once
#include "sglang/server/batch_request.h"
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <vector>
namespace sglang::server {
struct EngineCallbacks;
class BatchService {
  public:
    using Clock = std::chrono::steady_clock;
    using Ticket = std::shared_ptr<void>;
    static std::unique_ptr<BatchService> create(int argc, const char* const* argv,
                                                SglangCapabilityV1 model_cap,
                                                SglangCapabilityV1 cache_cap,
                                                const void* model_instance);
    static void validate_args(int argc, const char* const* argv);
    virtual ~BatchService();
    BatchService(const BatchService&) = delete;
    BatchService& operator=(const BatchService&) = delete;
    void open();
    DecoderResult generate(int slot, const std::vector<int>& prompt, const DecoderOptions& options,
                           const DecoderCallbacks& callbacks,
                           std::shared_ptr<const SglangModelMediaV1> media = nullptr,
                           std::size_t expanded_tokens = 0, BatchRequestId* request_id = nullptr,
                           std::shared_ptr<const SglangModelConstraintV1> constraint = nullptr,
                           const TextStopFactory& text_stop = TextStopFactory(),
                           int data_parallel_rank = -1, std::string_view session_id = "");
    std::optional<std::vector<DecoderResult>>
    generate_batch(int slot, const std::vector<BatchPrompt>& prompts,
                   const BatchCallbacks& callbacks);
    const SglangSchedulerConfigV1& config() const noexcept;
    bool uses_mtp() const noexcept;
    BatchTopology topology() const noexcept;
    void quiesce();
    virtual bool ready() const = 0;
    virtual void notify_abort() noexcept = 0;
    virtual void rethrow_failure() const = 0;
    virtual BatchRuntimeState runtime_state() const = 0;
    virtual BatchMetrics metrics() const = 0;
    virtual bool reset_prefix_cache() = 0;
    virtual bool start_profile(std::string name, std::size_t iterations) = 0;
    virtual std::optional<BatchProfile> stop_profile() = 0;
    virtual bool wait_for_generation(Clock::time_point since, Clock::time_point deadline,
                                     const std::function<bool()>& cancelled) = 0;

    virtual Ticket submit(std::vector<BatchPrompt>& prompts);
    virtual void cancel_ticket(const Ticket& ticket) noexcept;
    virtual void drain_ticket(const Ticket& ticket) noexcept;
    virtual bool run_engine(int slot, std::vector<BatchPrompt>& prompts, const Ticket& ticket,
                            const EngineCallbacks& callbacks) = 0;
    virtual void quiesce_engine() = 0;

  protected:
    BatchService();

  private:
    bool run(int slot, std::span<const BatchPrompt> prompts, const EngineCallbacks& ecb);
    SglangSchedulerConfigV1 cfg_{};
    SglangCapabilityV1 model_{}, cache_{};
    const void* inst_ = nullptr;
    bool dep_ = false, accepting_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<bool> active_;
};
}
