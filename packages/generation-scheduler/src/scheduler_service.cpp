#include "sglang/generation_scheduler/detail/scheduler_service.h"

#include <algorithm>

namespace sglang::server {

SchedulerService::SchedulerService(SglangSchedulerConfigV1 config,
                                   const std::optional<decoder::LmCacheConfig>& lmcache,
                                   SchedulerProviders providers)
    : config_(config), providers_(providers),
      engine_(make_model_batch_service(providers, config_, lmcache)) {
}

void SchedulerService::begin(int slot) {
    if (slot < 0 || slot >= config_.max_active)
        throw std::invalid_argument("Invalid generation scheduler slot");
    const std::scoped_lock lock(mutex_);
    if (!accepting_)
        throw CacheResetUnavailable("Generation scheduler is quiescing");
    if (active_[slot])
        throw std::invalid_argument("Connection already has a generation scheduler request");
    active_[slot] = true;
}

void SchedulerService::complete(int slot) noexcept {
    const std::scoped_lock lock(mutex_);
    active_[slot] = false;
    changed_.notify_all();
}

void SchedulerService::open() {
    const std::scoped_lock lock(mutex_);
    engine_->rethrow_failure();
    accepting_ = true;
}

void SchedulerService::quiesce() {
    {
        std::unique_lock lock(mutex_);
        accepting_ = false;
        changed_.wait(lock, [this] { return std::ranges::none_of(active_, std::identity{}); });
    }
    engine_->quiesce();
}

const SglangSchedulerConfigV1& SchedulerService::config() const noexcept {
    return config_;
}

const void* SchedulerService::model_instance() const noexcept {
    return providers_.model_instance;
}

ModelCacheKeys SchedulerService::cache_keys(const SglangModelMediaV1* media) const {
    return config_.lmcache_enabled != 0 ? make_model_cache_keys(providers_, media)
                                        : ModelCacheKeys{};
}

BatchService& SchedulerService::engine() const noexcept {
    return *engine_;
}

}
