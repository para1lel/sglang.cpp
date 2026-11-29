#include "sglang/http_transport/testing/reader_queue/fixture.h"

#include "sglang/generation_scheduler_api.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string_view>

namespace reader_queue {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void Gates::enter(Gate& gate, int slot) {
    std::unique_lock lock(mutex_);
    require(!gate.entered, "A cancelled or retired request entered its handler again");
    gate.entered = true;
    gate.slot = slot;
    changed_.notify_all();
    changed_.wait(lock, [&] { return gate.released || stopped_; });
}

int Gates::wait_entered(const Gate& gate) {
    std::unique_lock lock(mutex_);
    require(changed_.wait_for(lock, timeout, [&] { return gate.entered; }),
            "Expected completion or reset barrier was not reached");
    return gate.slot;
}

void Gates::release(Gate& gate) {
    const std::scoped_lock lock(mutex_);
    gate.released = true;
    changed_.notify_all();
}

void Gates::wait_released(const Gate& gate) {
    std::unique_lock lock(mutex_);
    require(changed_.wait_for(lock, timeout, [&] { return gate.released; }),
            "Shutdown did not stop restores before joining completion workers");
}

void Gates::record(Gate& gate, bool sent) {
    const std::scoped_lock lock(mutex_);
    gate.sent = sent;
    changed_.notify_all();
}

bool Gates::finished(const Gate& gate) {
    const std::scoped_lock lock(mutex_);
    return gate.sent.has_value();
}

void Gates::expect_write(const Gate& gate, bool sent) {
    std::unique_lock lock(mutex_);
    require(changed_.wait_for(lock, timeout, [&] { return gate.sent.has_value(); }),
            "Final response write did not return");
    require(gate.sent == sent, "Unexpected final response write result");
}

void Gates::release_all() {
    const std::scoped_lock lock(mutex_);
    stopped_ = true;
    changed_.notify_all();
}

BufferedBurst::BufferedBurst(int requests) noexcept : remaining(requests) {
}

Fixture& fixture() {
    static Fixture state;
    return state;
}

namespace {

void write_error(SglangErrorV1& error, std::string_view message) {
    require(message.size() < sizeof(error.message), "Scheduler fixture error message is too long");
    std::ranges::copy(message, std::begin(error.message));
    error.message[message.size()] = '\0';
}

const SglangSchedulerConfigV1* config() {
    static constexpr SglangSchedulerConfigV1 settings{
        .max_active = capacity,
        .max_num_batched_tokens = 0,
        .mtp_steps = 0,
        .trace_batches = 0,
        .eager = 0,
        .prefix_gqa_pages = 0,
        .prefix_gdn_slots = 0,
        .lmcache_enabled = 0,
        .dp_size = 1,
        .tp_size = 1,
        .pp_size = 1,
    };
    return &settings;
}

int submit(Fixture& state, SglangSchedulerRequestV1** request, SglangErrorV1* error) {
    *request = nullptr;
    write_error(*error, state.abort_notified.exchange(false)
                            ? "Unexpected decoder generation after an abort notification"
                            : "Unexpected decoder generation in reader queue fixture");
    return SGLANG_SCHEDULER_ERROR;
}

void notify_abort(void* context) {
    static_cast<Fixture*>(context)->abort_notified = true;
}

int runtime_state(void* context, SglangSchedulerRuntimeV1* output, SglangErrorV1* error) {
    const auto& state = *static_cast<Fixture*>(context);
    *output = {!state.worker_failed.load() ? 1 : 0, 0, 0};
    *error = {};
    return SGLANG_SCHEDULER_OK;
}

int failure(void* context, SglangErrorV1* error) {
    const auto& state = *static_cast<Fixture*>(context);
    if (state.worker_failed.load()) {
        write_error(*error, "Injected decoder worker failure");
        return SGLANG_SCHEDULER_ERROR;
    }
    *error = {};
    return SGLANG_SCHEDULER_OK;
}

int reset_prefix_cache(void* context, int* reset, SglangErrorV1* error) {
    const int status = failure(context, error);
    if (status != SGLANG_SCHEDULER_OK) {
        *reset = 0;
        return status;
    }
    auto& state = *static_cast<Fixture*>(context);
    ++state.cache_resets;
    if (state.delay_reset.exchange(false)) {
        state.gates.enter(state.reset_ack);
    }
    *reset = 1;
    return SGLANG_SCHEDULER_OK;
}

void stop_cache_restores(void* context) {
    auto& state = *static_cast<Fixture*>(context);
    state.gates.release(state.restore_stop);
}

int unavailable(int* result, SglangErrorV1* error) {
    *result = 0;
    *error = {};
    return SGLANG_SCHEDULER_OK;
}

}

SglangCapabilityV1 scheduler_capability() {
    static constexpr SglangGenerationSchedulerV1 api{
        .struct_size = sizeof(SglangGenerationSchedulerV1),
        .config = [](void*) { return config(); },
        .submit =
            [](void* context, int, const SglangSchedulerItemV1*, std::size_t, std::uint32_t,
               SglangSchedulerRequestV1** request, SglangErrorV1* error) {
                return submit(*static_cast<Fixture*>(context), request, error);
            },
        .poll = nullptr,
        .cancel = nullptr,
        .release = nullptr,
        .notify_abort = notify_abort,
        .runtime_state = runtime_state,
        .failure = failure,
        .wait_for_generation = [](void* context, std::uint64_t, std::uint64_t,
                                  int (*cancelled)(void*), void* cancellation, int* healthy,
                                  SglangErrorV1* error) -> int {
            const auto& state = *static_cast<Fixture*>(context);
            *healthy = !state.worker_failed.load() && cancelled(cancellation) == 0 ? 1 : 0;
            *error = {};
            return SGLANG_SCHEDULER_OK;
        },
        .metrics =
            [](void*, SglangSchedulerMetricsSinkV1 sink, void* sink_context, SglangErrorV1* error) {
                const SglangSchedulerMetricsV1 metrics{};
                *error = {};
                return sink(sink_context, &metrics);
            },
        .reset_prefix_cache = reset_prefix_cache,
        .stop_cache_restores = stop_cache_restores,
        .start_profile = [](void*, SglangStringV1, std::size_t, int* started,
                            SglangErrorV1* error) { return unavailable(started, error); },
        .stop_profile = [](void*, SglangSchedulerProfileSinkV1, void*, int* stopped,
                           SglangErrorV1* error) { return unavailable(stopped, error); },
        .quiesce = nullptr,
    };
    return {&api, &fixture()};
}

}
