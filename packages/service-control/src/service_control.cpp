#include "sglang/service_control.h"
#include "sglang/telemetry.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <ranges>
#include <string_view>
#include <system_error>
#include <vector>

#ifndef SGLANG_SERVICE_CONTROL_PACKAGE_VERSION
    #define SGLANG_SERVICE_CONTROL_PACKAGE_VERSION "1.0.0"
#endif

namespace {

struct Hook {
    std::uint64_t registration;
    SglangServiceHooksV1 callbacks;
    void* context;
    bool pending = false;
    int close_mode = -1;
};

struct Service {
    const SglangTelemetryV1& telemetry;
    void* telemetry_context;
    std::uint32_t warm_seconds;
    std::mutex mutex;
    std::condition_variable idle;
    std::vector<Hook> hooks;
    std::uint64_t registration = 0;
    std::uint64_t generation = 0;
    std::uint64_t active = 0;
    std::size_t readiness_calls = 0;
    std::uint32_t phase = SGLANG_SERVICE_OFFLINE;
    bool transitioning = false;
};

struct Receipt {
    Service& service;
    SglangTelemetryTicketV1 ticket{};
    std::atomic<std::uint64_t> references{1};
    std::atomic<unsigned> result{0};
};

constexpr unsigned reported = 1;
constexpr unsigned failed = 2;
constexpr unsigned discarded = 4;

int fail(SglangErrorV1* error, std::string_view message) noexcept {
    if (error != nullptr) {
        const auto count = std::min(message.size(), sizeof(error->message) - 1);
        std::copy_n(message.begin(), count, error->message);
        error->message[count] = '\0';
    }
    return 1;
}

void retain(void* context) noexcept {
    auto& receipt = *static_cast<Receipt*>(context);
    receipt.references.fetch_add(1, std::memory_order_relaxed);
}

void release(void* context) noexcept {
    auto* const receipt = static_cast<Receipt*>(context);
    if (receipt->references.fetch_sub(1, std::memory_order_acq_rel) != 1)
        return;
    auto& service = receipt->service;
    const auto result = receipt->result.load(std::memory_order_relaxed);
    const bool error = (result & reported) == 0 || (result & failed) != 0;
    const std::scoped_lock lock(service.mutex);
    service.telemetry.complete(service.telemetry_context, &receipt->ticket, static_cast<int>(error),
                               static_cast<int>((result & discarded) != 0));
    delete receipt;
    if (--service.active == 0)
        service.idle.notify_all();
}

void record_result(void* context, int failure) noexcept {
    auto& receipt = *static_cast<Receipt*>(context);
    receipt.result.fetch_or(reported | (failure != 0 ? failed : 0), std::memory_order_relaxed);
}

void discard(void* context) noexcept {
    auto& receipt = *static_cast<Receipt*>(context);
    receipt.result.fetch_or(discarded, std::memory_order_relaxed);
}

int admit(void* context, SglangServiceReceiptV1* output, SglangErrorV1* error) noexcept {
    auto& service = *static_cast<Service*>(context);
    *output = {};
    try {
        const std::scoped_lock lock(service.mutex);
        if (service.phase != SGLANG_SERVICE_ACTIVE)
            return SGLANG_SERVICE_UNAVAILABLE;
        auto receipt = std::make_unique<Receipt>(service);
        if (service.telemetry.admit(service.telemetry_context, service.generation, &receipt->ticket,
                                    error) != 0)
            return SGLANG_SERVICE_ERROR;
        ++service.active;
        *output = {receipt.release(), retain, release, record_result, discard};
        return SGLANG_SERVICE_ADMITTED;
    } catch (const std::exception& exception) {
        fail(error, exception.what());
        return SGLANG_SERVICE_ERROR;
    }
}

bool hook_ready(const Hook& hook) noexcept {
    try {
        return hook.callbacks.ready == nullptr || hook.callbacks.ready(hook.context) != 0;
    } catch (...) {
        return false;
    }
}

int ready(void* context) noexcept {
    auto& service = *static_cast<Service*>(context);
    std::unique_lock lock(service.mutex);
    if (service.phase != SGLANG_SERVICE_ACTIVE)
        return 0;
    ++service.readiness_calls;
    lock.unlock();
    const auto result = std::ranges::all_of(service.hooks, hook_ready);
    lock.lock();
    if (--service.readiness_calls == 0)
        service.idle.notify_all();
    return static_cast<int>(result && service.phase == SGLANG_SERVICE_ACTIVE);
}

bool transition_pending(const Service& service) noexcept {
    return service.transitioning ||
           std::ranges::any_of(service.hooks, [](const Hook& hook) { return hook.pending; });
}

int add_hooks(void* context, const SglangServiceHooksV1* hooks, void* hook_context,
              std::uint64_t* registration, SglangErrorV1* error) noexcept {
    auto& service = *static_cast<Service*>(context);
    try {
        const std::scoped_lock lock(service.mutex);
        if (hooks->struct_size < sizeof(*hooks) ||
            (hooks->open == nullptr && hooks->close == nullptr && hooks->quiesce == nullptr &&
             hooks->ready == nullptr))
            return fail(error, "Invalid service lifecycle hooks");
        if (service.phase == SGLANG_SERVICE_ACTIVE || transition_pending(service))
            return fail(error, "Cannot register service hooks during activity or drain");
        if (service.registration == std::numeric_limits<std::uint64_t>::max())
            return fail(error, "Service hook registration space exhausted");
        service.hooks.push_back({service.registration + 1, *hooks, hook_context});
        *registration = ++service.registration;
        return 0;
    } catch (const std::exception& exception) {
        return fail(error, exception.what());
    }
}

int remove_hooks(void* context, std::uint64_t registration, SglangErrorV1* error) noexcept {
    auto& service = *static_cast<Service*>(context);
    const std::scoped_lock lock(service.mutex);
    if (service.phase == SGLANG_SERVICE_ACTIVE || transition_pending(service))
        return fail(error, "Cannot remove service hooks during activity or drain");
    const auto hook = std::ranges::find(service.hooks, registration, &Hook::registration);
    if (hook == service.hooks.end())
        return fail(error, "Unknown service lifecycle registration");
    service.hooks.erase(hook);
    return 0;
}

void state(void* context, SglangServiceStateV1* output) noexcept {
    auto& service = *static_cast<Service*>(context);
    const std::scoped_lock lock(service.mutex);
    *output = {service.generation, service.active, service.phase};
}

void record_rejection(void* context) noexcept {
    auto& service = *static_cast<Service*>(context);
    const std::scoped_lock lock(service.mutex);
    if (service.generation != 0)
        service.telemetry.record_rejection(service.telemetry_context, service.generation);
}

void close_hooks(Service& service, int mode) {
    for (auto& hook : std::views::reverse(service.hooks)) {
        if (hook.pending && hook.close_mode < mode) {
            if (hook.callbacks.close != nullptr)
                hook.callbacks.close(hook.context, mode);
            hook.close_mode = mode;
        }
    }
}

int quiesce_hooks(Service& service, SglangErrorV1* error) {
    for (auto& hook : std::views::reverse(service.hooks)) {
        if (!hook.pending)
            continue;
        if (hook.callbacks.quiesce != nullptr && hook.callbacks.quiesce(hook.context, error) != 0)
            return 1;
        hook.pending = false;
    }
    return 0;
}

int drain(Service& service, std::unique_lock<std::mutex>& lock, int mode, SglangErrorV1* error) {
    service.idle.wait(lock, [&service] { return service.readiness_calls == 0; });
    lock.unlock();
    close_hooks(service, mode);
    lock.lock();
    service.idle.wait(lock, [&service] { return service.active == 0; });
    lock.unlock();
    return quiesce_hooks(service, error);
}

int before_change(void* context, int shutting_down, SglangErrorV1* error) noexcept {
    auto& service = *static_cast<Service*>(context);
    std::unique_lock lock(service.mutex);
    if (service.transitioning)
        return fail(error, "Service lifecycle transition is already running");
    service.transitioning = true;
    service.phase = shutting_down != 0 ? SGLANG_SERVICE_STOPPING : SGLANG_SERVICE_DRAINING;
    if (service.generation != 0)
        service.telemetry.begin_update(service.telemetry_context, service.generation);
    int result = 0;
    try {
        result = drain(service, lock, static_cast<int>(shutting_down != 0), error);
    } catch (...) {
        result = fail(error, "Service drain callback threw an exception");
    }
    if (!lock.owns_lock())
        lock.lock();
    service.transitioning = false;
    if (result == 0 && shutting_down == 0)
        service.phase = SGLANG_SERVICE_OFFLINE;
    return result;
}

int open_hooks(Service& service, const SglangCompositionV1* composition, SglangErrorV1* error) {
    for (auto& hook : service.hooks) {
        hook.pending = true;
        hook.close_mode = -1;
        if (hook.callbacks.open != nullptr &&
            hook.callbacks.open(hook.context, composition, error) != 0)
            return 1;
    }
    return 0;
}

int after_change(void* context, const SglangCompositionV1* composition,
                 SglangErrorV1* error) noexcept {
    auto& service = *static_cast<Service*>(context);
    std::unique_lock lock(service.mutex);
    if (service.phase == SGLANG_SERVICE_ACTIVE || transition_pending(service))
        return fail(error, "Service hooks still need quiescence before activation");
    service.transitioning = true;
    lock.unlock();
    int result = 0;
    try {
        result = open_hooks(service, composition, error);
    } catch (...) {
        result = fail(error, "Service open callback threw an exception");
    }
    lock.lock();
    if (result == 0)
        result = service.telemetry.publish(service.telemetry_context, composition,
                                           service.warm_seconds, error);
    if (result == 0) {
        service.generation = composition->generation;
        service.phase = SGLANG_SERVICE_ACTIVE;
    }
    service.transitioning = false;
    return result;
}

int parse_warm_seconds(const SglangPluginArgsV1& arguments, std::uint32_t& seconds,
                       SglangErrorV1* error) noexcept {
    constexpr std::string_view option = "--service-warm-seconds=";
    bool configured = false;
    for (int index = 0; index < arguments.argc; ++index) {
        auto argument = std::string_view(arguments.argv[index]);
        if (!argument.starts_with(option))
            continue;
        argument.remove_prefix(option.size());
        const auto* const begin = argument.data();
        const auto* const end = begin + argument.size();
        const auto parsed = std::from_chars(begin, end, seconds);
        if (configured || parsed.ec != std::errc{} || parsed.ptr != end)
            return fail(error, "Expected one unsigned integer in --service-warm-seconds=N");
        configured = true;
    }
    return 0;
}

int start(const SglangHostV1* host, const SglangPluginArgsV1* arguments, void** instance,
          SglangErrorV1* error) noexcept {
    std::uint32_t seconds = 30;
    if (parse_warm_seconds(*arguments, seconds, error) != 0)
        return 1;
    SglangCapabilityV1 capability{};
    if (host->resolve(host->context, SGLANG_TELEMETRY_CAPABILITY, &capability, error) != 0)
        return 1;
    const auto* const api = static_cast<const SglangTelemetryV1*>(capability.api);
    if (api == nullptr || api->struct_size < sizeof(*api) || api->publish == nullptr ||
        api->begin_update == nullptr || api->admit == nullptr || api->complete == nullptr ||
        api->record_rejection == nullptr)
        return fail(error, "Invalid telemetry function table");
    try {
        *instance = new Service{*api, capability.context, seconds, {}, {}, {}};
        return 0;
    } catch (const std::exception& exception) {
        return fail(error, exception.what());
    }
}

int stop(void* context, SglangErrorV1* error) noexcept {
    auto* const service = static_cast<Service*>(context);
    {
        const std::scoped_lock lock(service->mutex);
        if (service->active != 0 || service->readiness_calls != 0 || !service->hooks.empty() ||
            service->phase == SGLANG_SERVICE_ACTIVE || service->transitioning)
            return fail(error, "Service still owns activity or registered hooks");
    }
    delete service;
    return 0;
}

constexpr SglangLifecycleV1 lifecycle{sizeof(SglangLifecycleV1), before_change, after_change};
constexpr SglangServiceControlV1 api{
    sizeof(SglangServiceControlV1), admit, ready, add_hooks, remove_hooks, state, record_rejection,
};

int get_capability(void* context, const char* name, SglangCapabilityV1* capability,
                   SglangErrorV1* error) noexcept {
    if (std::string_view(name) == SGLANG_SERVICE_CONTROL_CAPABILITY) {
        *capability = {&api, context};
    } else if (std::string_view(name) == SGLANG_LIFECYCLE_CAPABILITY) {
        *capability = {&lifecycle, context};
    } else {
        return fail(error, "Unknown service-control capability");
    }
    return 0;
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_LIFECYCLE_CAPABILITY, SGLANG_LIFECYCLE_VERSION},
    {SGLANG_SERVICE_CONTROL_CAPABILITY, SGLANG_SERVICE_CONTROL_VERSION},
};
constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_TELEMETRY_CAPABILITY, "^1.0.0"},
};
constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "service-control",
    SGLANG_SERVICE_CONTROL_PACKAGE_VERSION,
    capabilities,
    std::size(capabilities),
    dependencies,
    std::size(dependencies),
    start,
    stop,
    get_capability,
    nullptr,
    nullptr,
};
}

extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &plugin;
}
