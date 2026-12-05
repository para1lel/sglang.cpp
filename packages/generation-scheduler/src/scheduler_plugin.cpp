#include "sglang/generation_scheduler/detail/scheduler_config.h"
#include "sglang/generation_scheduler/detail/scheduler_metrics.h"
#include "sglang/generation_scheduler/detail/scheduler_service.h"

#include "sglang/sequence_cache_api.h"
#include "sglang/service_control.h"

#include <cstddef>
#include <string_view>
#include <utility>

namespace sglang::server {
namespace {

struct PluginState {
    PluginState(const SchedulerOptions& options, SchedulerProviders providers,
                SglangCapabilityV1 service_control);
    SchedulerService scheduler;
    SglangCapabilityV1 control;
    std::uint64_t registration = 0;
};

PluginState::PluginState(const SchedulerOptions& options, SchedulerProviders providers,
                         SglangCapabilityV1 service_control)
    : scheduler(options, providers), control(service_control) {
}

SchedulerService& scheduler(void* context) noexcept {
    return *static_cast<SchedulerService*>(context);
}

template <typename Operation> decltype(auto) with_engine(void* context, Operation&& operation) {
    const auto& service = scheduler(context);
    if (auto* dep = service.dep())
        return std::forward<Operation>(operation)(*dep);
    return std::forward<Operation>(operation)(service.engine());
}

template <typename Operation> int invoke(SglangErrorV1* error, Operation operation) noexcept {
    try {
        operation();
        return SGLANG_SCHEDULER_OK;
    } catch (...) {
        return batch_exception(std::current_exception(), error);
    }
}

const SglangSchedulerConfigV1* config(void* context) noexcept {
    return &scheduler(context).config();
}

void notify_abort(void* context) noexcept {
    with_engine(context, [](auto& engine) { engine.notify_abort(); });
}

int runtime_state(void* context, SglangSchedulerRuntimeV1* output, SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        const auto state =
            with_engine(context, [](auto& engine) { return engine.runtime_state(); });
        *output = {state.ready, state.running_requests, state.generation_tokens};
    });
}

int failure(void* context, SglangErrorV1* error) noexcept {
    return invoke(error,
                  [&] { with_engine(context, [](auto& engine) { engine.rethrow_failure(); }); });
}

int wait_for_generation(void* context, std::uint64_t since, std::uint64_t deadline,
                        int (*cancelled)(void*), void* cancel_context, int* output,
                        SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        *output = with_engine(context, [&](auto& engine) {
            return engine.wait_for_generation(time_from_ns(since), time_from_ns(deadline), [&] {
                return cancelled && cancelled(cancel_context);
            });
        });
    });
}

int metrics(void* context, SglangSchedulerMetricsSinkV1 sink, void* output,
            SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        const auto stats = with_engine(context, [](auto& engine) { return engine.metrics(); });
        if (!sink || !write_scheduler_metrics(stats, sink, output))
            throw std::runtime_error("Generation scheduler metrics receiver failed");
    });
}

int dep_metrics(void* context, SglangSchedulerDepMetricsV1* output, SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        if (output == nullptr)
            throw std::invalid_argument("Missing DEP metrics output");
        const auto* dep = scheduler(context).dep();
        *output = dep ? *dep->metrics().dep : SglangSchedulerDepMetricsV1{};
    });
}

int dep_metrics_with_waves(void* context, SglangSchedulerDepMetricsV1* output,
                           std::uint64_t* all_ranks_active_waves, SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        if (output == nullptr || all_ranks_active_waves == nullptr)
            throw std::invalid_argument("Missing DEP metrics output");
        const auto* dep = scheduler(context).dep();
        const auto stats = dep != nullptr ? dep->metrics() : BatchMetrics{};
        *output = stats.dep.value_or(SglangSchedulerDepMetricsV1{});
        *all_ranks_active_waves = stats.dep_all_ranks_active_waves.value_or(0);
    });
}

int reset_prefix_cache(void* context, int* output, SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        *output = with_engine(context, [](auto& engine) { return engine.reset_prefix_cache(); });
    });
}

int start_profile(void* context, SglangStringV1 name, std::size_t iterations, int* output,
                  SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        *output = with_engine(context, [&](auto& engine) {
            return engine.start_profile(std::string(name.data, name.size), iterations);
        });
    });
}

int stop_profile(void* context, SglangSchedulerProfileSinkV1 sink, void* output, int* present,
                 SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        const auto profile =
            with_engine(context, [](auto& engine) { return engine.stop_profile(); });
        *present = profile.has_value();
        if (!profile)
            return;
        std::vector<SglangSchedulerProfileStepV1> steps;
        steps.reserve(profile->steps.size());
        for (const auto& step : profile->steps) {
            steps.push_back({
                step.elapsed_ns,
                step.width,
                step.prefill_rows,
                step.decode_lanes,
                step.graph_slots,
                step.verification_graph_slots,
            });
        }
        if (!sink || sink(output, {profile->name.data(), profile->name.size()}, steps.data(),
                          steps.size()) != SGLANG_SCHEDULER_OK) {
            throw std::runtime_error("Generation scheduler profile receiver failed");
        }
    });
}

int quiesce(void* context, SglangErrorV1* error) noexcept {
    return invoke(error, [&] { scheduler(context).quiesce(); });
}

int service_open(void* context, [[maybe_unused]] const SglangCompositionV1* composition,
                 SglangErrorV1* error) noexcept {
    return invoke(error, [&] { scheduler(context).open(); });
}

int service_ready(void* context) noexcept {
    return with_engine(context, [](auto& engine) { return static_cast<int>(engine.ready()); });
}

constexpr SglangServiceHooksV1 hooks{
    sizeof(SglangServiceHooksV1), service_open, nullptr, quiesce, service_ready,
};

constexpr SglangGenerationSchedulerV1 api{
    sizeof(SglangGenerationSchedulerV1),
    config,
    submit_scheduler_request,
    poll_scheduler_request,
    cancel_scheduler_request,
    release_scheduler_request,
    notify_abort,
    runtime_state,
    failure,
    wait_for_generation,
    metrics,
    reset_prefix_cache,
    start_profile,
    stop_profile,
    quiesce,
    submit_routed_scheduler_request,
    dep_metrics,
    dep_metrics_with_waves,
};

template <typename Api>
const Api& table(SglangCapabilityV1 binding, std::size_t required_size = sizeof(Api)) {
    const auto* api = static_cast<const Api*>(binding.api);
    if (!api || api->struct_size < required_size)
        throw std::invalid_argument("Invalid generation scheduler dependency function table");
    return *api;
}

SglangCapabilityV1 resolve(const SglangHostV1& host, const char* name) {
    SglangCapabilityV1 capability{};
    SglangErrorV1 error{};
    if (host.resolve(host.context, name, &capability, &error) != 0)
        throw std::runtime_error(error.message);
    return capability;
}

const void* validate_model(SglangCapabilityV1 model, SglangCapabilityV1 batch) {
    constexpr auto size =
        offsetof(SglangModelV1, instance_identity) + sizeof(SglangModelV1::instance_identity);
    const auto& model_api = table<SglangModelV1>(model, size);
    const auto& api = table<SglangModelBatchV1>(batch);
    if (model_api.instance_identity == nullptr || api.instance_identity == nullptr)
        throw std::invalid_argument("Incomplete model instance identity");
    const void* instance = model_api.instance_identity(model.context);
    if (instance == nullptr || instance != api.instance_identity(batch.context))
        throw std::invalid_argument("Model and model batch capabilities must share one instance");
    if (api.struct_size >= offsetof(SglangModelDepBatchV1, capabilities)) {
        const auto& dep = *static_cast<const SglangModelDepBatchV1*>(batch.api);
        if (api.backend == nullptr || api.session_release == nullptr ||
            dep.session_create_dep == nullptr || dep.admit_rank == nullptr ||
            dep.cancel_rank == nullptr || dep.advance_wave == nullptr)
            throw std::invalid_argument("Incomplete model DEP batch capability");
        return instance;
    }
    if ((api.backend == nullptr) || (api.session_create == nullptr) ||
        (api.session_release == nullptr) || (api.admit == nullptr) || (api.cancel == nullptr) ||
        (api.advance == nullptr) || (api.request_device_allocation_bytes == nullptr) ||
        (api.release_retired_allocations == nullptr) || (api.prefix_cache_stats == nullptr) ||
        (api.reset_prefix_cache == nullptr) || (api.available == nullptr)) {
        throw std::invalid_argument("Incomplete model batch capability");
    }
    return instance;
}

int validate_args(const SglangPluginArgsV1* args, SglangErrorV1* error) noexcept {
    return invoke(error, [&] { static_cast<void>(parse_scheduler_options(*args)); });
}

int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
          SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        const auto options = parse_scheduler_options(*args);
        const auto model = resolve(*host, SGLANG_MODEL_CAPABILITY);
        const auto batch = resolve(*host, SGLANG_MODEL_BATCH_CAPABILITY);
        const auto* const model_instance = validate_model(model, batch);
        const auto cache = resolve(*host, SGLANG_SEQUENCE_CACHE_CAPABILITY);
        const auto control = resolve(*host, SGLANG_SERVICE_CONTROL_CAPABILITY);
        table<SglangSequenceCacheV1>(cache);
        const auto& service = table<SglangServiceControlV1>(control);
        if (!service.add_hooks || !service.remove_hooks)
            throw std::invalid_argument("Incomplete service-control capability");
        auto state = std::make_unique<PluginState>(
            options, SchedulerProviders{batch, cache, model_instance}, control);
        SglangErrorV1 registration_error{};
        if (service.add_hooks(control.context, &hooks, &state->scheduler, &state->registration,
                              &registration_error) != 0) {
            throw std::runtime_error(registration_error.message);
        }
        *instance = state.release();
    });
}

int stop(void* instance, SglangErrorV1* error) noexcept {
    auto* state = static_cast<PluginState*>(instance);
    const auto& control = *static_cast<const SglangServiceControlV1*>(state->control.api);
    const auto status = quiesce(&state->scheduler, error);
    if (status != SGLANG_SCHEDULER_OK)
        return status;
    if (control.remove_hooks(state->control.context, state->registration, error) != 0)
        return SGLANG_SCHEDULER_ERROR;
    delete state;
    return SGLANG_SCHEDULER_OK;
}

int get_capability(void* instance, const char* name, SglangCapabilityV1* capability,
                   SglangErrorV1* error) noexcept {
    if (std::string_view(name) != SGLANG_GENERATION_SCHEDULER_CAPABILITY) {
        set_batch_error(error, "Unknown generation scheduler capability");
        return SGLANG_SCHEDULER_INVALID;
    }
    *capability = {&api, &static_cast<PluginState*>(instance)->scheduler};
    return SGLANG_SCHEDULER_OK;
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_GENERATION_SCHEDULER_CAPABILITY, SGLANG_GENERATION_SCHEDULER_VERSION},
};
constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_MODEL_CAPABILITY, "^1.0.0"},
    {SGLANG_MODEL_BATCH_CAPABILITY, "^2.0.0"},
    {SGLANG_SEQUENCE_CACHE_CAPABILITY, "^2.0.0"},
    {SGLANG_SERVICE_CONTROL_CAPABILITY, "^1.0.0"},
};
constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "generation-scheduler",
    SGLANG_GENERATION_SCHEDULER_VERSION,
    capabilities,
    std::size(capabilities),
    dependencies,
    std::size(dependencies),
    start,
    stop,
    get_capability,
    validate_args,
    nullptr,
};

}
}

extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::server::plugin;
}
