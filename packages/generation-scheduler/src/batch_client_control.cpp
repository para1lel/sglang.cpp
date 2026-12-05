#include "sglang/server/batch_client.h"

#include "sglang/generation_scheduler/detail/scheduler_metrics.h"

#include <span>

namespace sglang::server {
namespace {

int read_metrics(void* context, const SglangSchedulerMetricsV1* input) noexcept {
    try {
        *static_cast<BatchMetrics*>(context) = read_scheduler_metrics(*input);
        return SGLANG_SCHEDULER_OK;
    } catch (...) {
        return SGLANG_SCHEDULER_ERROR;
    }
}

int read_profile(void* context, SglangStringV1 name, const SglangSchedulerProfileStepV1* steps,
                 std::size_t count) noexcept {
    try {
        auto& profile = *static_cast<BatchProfile*>(context);
        profile.name.assign(name.data, name.size);
        profile.steps.reserve(count);
        for (const auto& step : std::span(steps, count)) {
            profile.steps.push_back({
                step.elapsed_ns,
                step.width,
                step.prefill_rows,
                step.decode_lanes,
                step.graph_slots,
                step.verification_graph_slots,
            });
        }
        return SGLANG_SCHEDULER_OK;
    } catch (...) {
        return SGLANG_SCHEDULER_ERROR;
    }
}

struct WaitState {
    explicit WaitState(const std::function<bool()>& cancelled);
    const std::function<bool()>* cancelled;
    std::exception_ptr failure;
};

WaitState::WaitState(const std::function<bool()>& cancelled) : cancelled(&cancelled) {
}

int wait_cancelled(void* context) noexcept {
    auto& state = *static_cast<WaitState*>(context);
    try {
        return static_cast<int>(*state.cancelled && (*state.cancelled)());
    } catch (...) {
        state.failure = std::current_exception();
        return 1;
    }
}

}

bool BatchService::ready() const {
    return runtime_state().ready;
}

void BatchService::notify_abort() const {
    api_->notify_abort(capability_.context);
}

void BatchService::quiesce() const {
    SglangErrorV1 error{};
    check_scheduler_status(api_->quiesce(capability_.context, &error), error);
}

void BatchService::rethrow_failure() const {
    SglangErrorV1 error{};
    check_scheduler_status(api_->failure(capability_.context, &error), error);
}

BatchRuntimeState BatchService::runtime_state() const {
    SglangSchedulerRuntimeV1 state{};
    SglangErrorV1 error{};
    check_scheduler_status(api_->runtime_state(capability_.context, &state, &error), error);
    return {state.ready != 0, state.running_requests, state.generation_tokens};
}

BatchMetrics BatchService::metrics() const {
    BatchMetrics metrics;
    SglangErrorV1 error{};
    check_scheduler_status(api_->metrics(capability_.context, read_metrics, &metrics, &error),
                           error);
    if (api_->struct_size >= sizeof(*api_) && api_->dep_metrics_with_waves != nullptr) {
        SglangSchedulerDepMetricsV1 dep{};
        std::uint64_t full_waves = 0;
        check_scheduler_status(
            api_->dep_metrics_with_waves(capability_.context, &dep, &full_waves, &error), error);
        if (dep.rank_count != 0) {
            metrics.dep = dep;
            metrics.dep_all_ranks_active_waves = full_waves;
        }
    } else if (api_->struct_size >= offsetof(SglangGenerationSchedulerV1, dep_metrics_with_waves) &&
               api_->dep_metrics != nullptr) {
        SglangSchedulerDepMetricsV1 dep{};
        check_scheduler_status(api_->dep_metrics(capability_.context, &dep, &error), error);
        if (dep.rank_count != 0)
            metrics.dep = dep;
    }
    return metrics;
}

bool BatchService::reset_prefix_cache() const {
    int reset = 0;
    SglangErrorV1 error{};
    check_scheduler_status(api_->reset_prefix_cache(capability_.context, &reset, &error), error);
    return reset != 0;
}

bool BatchService::start_profile(std::string name, std::size_t iterations) const {
    int started = 0;
    SglangErrorV1 error{};
    check_scheduler_status(api_->start_profile(capability_.context, {name.data(), name.size()},
                                               iterations, &started, &error),
                           error);
    return started != 0;
}

std::optional<BatchProfile> BatchService::stop_profile() const {
    BatchProfile profile;
    int result = 0;
    SglangErrorV1 error{};
    check_scheduler_status(
        api_->stop_profile(capability_.context, read_profile, &profile, &result, &error), error);
    if (result == 0)
        return std::nullopt;
    return profile;
}

bool BatchService::wait_for_generation(std::chrono::steady_clock::time_point since,
                                       std::chrono::steady_clock::time_point deadline,
                                       const std::function<bool()>& cancelled) const {
    WaitState wait(cancelled);
    int result = 0;
    SglangErrorV1 error{};
    check_scheduler_status(api_->wait_for_generation(capability_.context, clock_ns(since),
                                                     clock_ns(deadline), wait_cancelled, &wait,
                                                     &result, &error),
                           error);
    if (wait.failure)
        std::rethrow_exception(wait.failure);
    return result != 0;
}

}
