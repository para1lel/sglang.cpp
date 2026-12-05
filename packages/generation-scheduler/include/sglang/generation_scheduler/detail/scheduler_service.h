#pragma once

#include "sglang/generation_scheduler/detail/dep_service.h"

#include <condition_variable>
#include <mutex>

namespace sglang::server {

class SchedulerService {
  public:
    SchedulerService(const SchedulerOptions& options, SchedulerProviders providers);
    void begin(int slot);
    void complete(int slot) noexcept;
    void open();
    void quiesce();
    const SglangSchedulerConfigV1& config() const noexcept;
    const void* model_instance() const noexcept;
    ModelCacheKeys cache_keys(const SglangModelMediaV1* media) const;
    BatchService& engine() const noexcept;
    DepService* dep() const noexcept;

  private:
    SglangSchedulerConfigV1 config_;
    SchedulerProviders providers_;
    std::unique_ptr<BatchService> engine_;
    std::unique_ptr<DepService> dep_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::array<bool, 96> active_{};
    bool accepting_ = true;
};

int submit_scheduler_request(void* context, int32_t slot, const SglangSchedulerItemV1* items,
                             std::size_t count, std::uint32_t flags,
                             SglangSchedulerRequestV1** receipt, SglangErrorV1* error) noexcept;
int submit_routed_scheduler_request(void* context, int32_t slot, const SglangSchedulerItemV1* items,
                                    std::size_t count, std::uint32_t flags,
                                    const SglangSchedulerRouteV1* route,
                                    SglangSchedulerRequestV1** receipt,
                                    SglangErrorV1* error) noexcept;
int poll_scheduler_request(SglangSchedulerRequestV1* receipt, std::uint32_t timeout_ms,
                           SglangSchedulerEventV1* event, SglangErrorV1* error) noexcept;
void cancel_scheduler_request(SglangSchedulerRequestV1* receipt) noexcept;
void release_scheduler_request(SglangSchedulerRequestV1* receipt) noexcept;

}
