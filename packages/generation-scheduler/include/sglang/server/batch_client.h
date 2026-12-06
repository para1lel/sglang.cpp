#pragma once

#include "sglang/server/batch_request.h"

#include <chrono>
#include <string_view>

namespace sglang::server {

class BatchService {
  public:
    BatchService(SglangCapabilityV1 capability, const void* model_instance);

    DecoderResult generate(int slot, const std::vector<int>& prompt, const DecoderOptions& options,
                           const DecoderCallbacks& callbacks,
                           std::shared_ptr<const SglangModelMediaV1> media = nullptr,
                           std::size_t expanded_tokens = 0, BatchRequestId* request_id = nullptr,
                           std::shared_ptr<const SglangModelConstraintV1> constraint = nullptr,
                           const TextStopFactory& text_stop = TextStopFactory(),
                           int data_parallel_rank = -1,
                           std::string_view session_id = std::string_view()) const;
    std::optional<std::vector<DecoderResult>>
    generate_batch(int slot, const std::vector<BatchPrompt>& prompts,
                   const BatchCallbacks& callbacks) const;
    const SglangSchedulerConfigV1& config() const noexcept;
    bool ready() const;
    bool uses_mtp() const noexcept;
    BatchTopology topology() const noexcept;
    void notify_abort() const;
    void quiesce() const;
    void rethrow_failure() const;
    BatchRuntimeState runtime_state() const;
    BatchMetrics metrics() const;
    bool reset_prefix_cache() const;
    bool start_profile(std::string name, std::size_t iterations) const;
    std::optional<BatchProfile> stop_profile() const;
    bool wait_for_generation(std::chrono::steady_clock::time_point since,
                             std::chrono::steady_clock::time_point deadline,
                             const std::function<bool()>& cancelled) const;

  private:
    SglangCapabilityV1 capability_;
    const SglangGenerationSchedulerV1* api_;
    const void* model_instance_;
    const SglangSchedulerConfigV1* config_{nullptr};
};

}
