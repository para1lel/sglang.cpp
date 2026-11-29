#pragma once

#include "sglang/server/batch_request.h"
#include "sglang/runtime/cache/lmcache_client.h"
#include "sglang/decoder_media.h"
#include "sglang/runtime/server/batch_executor.h"

#include <chrono>

namespace sglang::server::batch_service_detail {

class BatchService {
  public:
    BatchService(std::unique_ptr<BatchExecutor> executor, bool trace, int mtp_steps = 0);
    BatchService(std::unique_ptr<BatchExecutor> executor, bool trace, int mtp_steps,
                 std::unique_ptr<decoder::LmCacheClient> cache, std::string cache_identity,
                 SglangCapabilityV1 cache_binding = SglangCapabilityV1());
    BatchService(std::unique_ptr<BatchExecutor> executor, bool trace, int mtp_steps,
                 const decoder::LmCacheConfig& cache,
                 std::vector<std::array<std::uint8_t, 16>> rank_devices, std::string cache_identity,
                 SglangCapabilityV1 cache_binding = SglangCapabilityV1());
    ~BatchService();
    BatchService(const BatchService&) = delete;
    BatchService& operator=(const BatchService&) = delete;
    BatchService(BatchService&&) = delete;
    BatchService& operator=(BatchService&&) = delete;
    DecoderResult generate(int slot, const std::vector<int>& prompt, const DecoderOptions& options,
                           const DecoderCallbacks& callbacks,
                           std::vector<DecoderMedia> media = std::vector<DecoderMedia>(),
                           std::size_t expanded_tokens = 0, BatchRequestId* request_id = nullptr,
                           const BatchPrompt* model_input = nullptr);
    std::optional<std::vector<DecoderResult>>
    generate_batch(int slot, const std::vector<BatchPrompt>& prompts,
                   const BatchCallbacks& callbacks);
    void notify_abort();
    void stop_cache_restores() noexcept;
    void quiesce();
    bool ready() const;
    bool wait_for_generation(std::chrono::steady_clock::time_point started,
                             std::chrono::steady_clock::time_point deadline,
                             const std::function<bool()>& cancelled);
    void rethrow_failure() const;
    BatchMetrics metrics() const;
    BatchRuntimeState runtime_state() const;
    bool reset_prefix_cache();
    bool start_profile(std::string name, std::size_t iterations);
    std::optional<BatchProfile> stop_profile();
    BatchTopology topology() const noexcept;
    bool uses_mtp() const noexcept;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

}

namespace sglang::server {
using batch_service_detail::BatchService;
}
