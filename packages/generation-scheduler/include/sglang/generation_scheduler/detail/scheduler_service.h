#pragma once

#include "sglang/generation_scheduler/detail/model_executor.h"

#include <condition_variable>
#include <mutex>

namespace sglang::server {

class SchedulerService {
  public:
    SchedulerService(SglangSchedulerConfigV1 config,
                     const std::optional<decoder::LmCacheConfig>& lmcache,
                     SchedulerProviders providers);
    void begin(int slot);
    void complete(int slot) noexcept;
    void open();
    void quiesce();
    const SglangSchedulerConfigV1& config() const noexcept;
    const void* model_instance() const noexcept;
    ModelCacheKeys cache_keys(const SglangModelMediaV1* media) const;
    BatchService& engine() const noexcept;

  private:
    SglangSchedulerConfigV1 config_;
    SchedulerProviders providers_;
    std::unique_ptr<BatchService> engine_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::array<bool, decoder_batch_max_lanes> active_{};
    bool accepting_ = true;
};

int submit_scheduler_request(void* context, int32_t slot, const SglangSchedulerItemV1* items,
                             std::size_t count, std::uint32_t flags,
                             SglangSchedulerRequestV1** receipt, SglangErrorV1* error) noexcept;
int poll_scheduler_request(SglangSchedulerRequestV1* receipt, std::uint32_t timeout_ms,
                           SglangSchedulerEventV1* event, SglangErrorV1* error) noexcept;
void cancel_scheduler_request(SglangSchedulerRequestV1* receipt) noexcept;
void release_scheduler_request(SglangSchedulerRequestV1* receipt) noexcept;

}
