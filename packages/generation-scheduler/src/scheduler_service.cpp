#include "sglang/generation_scheduler/detail/scheduler_service.h"

#include "sglang/generation_scheduler/detail/batch_abi.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace sglang::server {

SchedulerService::SchedulerService(const SchedulerOptions& options, SchedulerProviders providers)
    : config_(options.config), providers_(providers) {
    const auto model = providers.model;
    const auto& api = *static_cast<const SglangModelBatchV1*>(model.api);
    if (api.struct_size < offsetof(SglangModelDepBatchV1, capabilities)) {
        if (config_.max_active > decoder_batch_max_lanes ||
            config_.mtp_steps > decoder_max_mtp_steps)
            throw std::invalid_argument("Invalid model batch scheduler limits");
        engine_ = make_model_batch_service(providers, config_);
        return;
    }
    SglangModelBackendV1 backend{};
    SglangErrorV1 error{};
    check_model_status(api.backend(model.context, &backend, &error), error);
    if (backend.dp_size != SGLANG_MODEL_DEP_RANKS || backend.tp_size != 1 || backend.pp_size != 1)
        throw std::invalid_argument("DEP requires TP1, DP4 and PP1");
    config_.dp_size = backend.dp_size;
    config_.tp_size = backend.tp_size;
    config_.pp_size = backend.pp_size;
    config_.max_active = options.frontend_explicit ? config_.max_active : 64;
    config_.max_num_batched_tokens = options.dep.max_target_rows;
    const auto& dep = *static_cast<const SglangModelDepBatchV1*>(model.api);
    constexpr auto capabilities_end =
        offsetof(SglangModelDepBatchV1, capabilities) + sizeof(SglangModelDepBatchV1::capabilities);
    const bool graph_supported = api.struct_size >= capabilities_end &&
                                 (dep.capabilities & SGLANG_MODEL_DEP_DECODE_GRAPHS) != 0;
    config_.eager = static_cast<int32_t>(config_.eager != 0 || !graph_supported);
    config_.mtp_steps = options.dep.mtp_steps;
    auto resolved = options;
    resolved.config = config_;
    resolved.dep.cuda_graphs = static_cast<int32_t>(config_.eager == 0);
    dep_ = std::make_unique<DepService>(providers, resolved);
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
    if (dep_)
        dep_->rethrow_failure();
    else
        engine_->rethrow_failure();
    accepting_ = true;
}

void SchedulerService::quiesce() {
    {
        std::unique_lock lock(mutex_);
        accepting_ = false;
        changed_.wait(lock, [this] { return std::ranges::none_of(active_, std::identity{}); });
    }
    if (dep_)
        dep_->quiesce();
    else
        engine_->quiesce();
}

const SglangSchedulerConfigV1& SchedulerService::config() const noexcept {
    return config_;
}

const void* SchedulerService::model_instance() const noexcept {
    return providers_.model_instance;
}

ModelCacheKeys SchedulerService::cache_keys(const SglangModelMediaV1* media) const {
    return !dep_ && config_.prefix_cache_enabled != 0 ? make_model_cache_keys(providers_, media)
                                                      : ModelCacheKeys{};
}

BatchService& SchedulerService::engine() const noexcept {
    return *engine_;
}

DepService* SchedulerService::dep() const noexcept {
    return dep_.get();
}
}
