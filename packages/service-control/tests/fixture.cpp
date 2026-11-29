#include "sglang/service_control/testing/fixture.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <memory>
#include <string_view>
#include <thread>

namespace {

struct Fixture {
    const SglangServiceControlV1& service;
    void* service_context;
    std::uint64_t device_registration = 0;
    std::uint64_t producer_registration = 0;
    std::jthread producer;
    std::atomic<unsigned> closes{0};
    std::atomic<unsigned> quiesces{0};
    std::atomic<bool> ending{false};
    std::atomic<bool> leaving{false};
    std::atomic<bool> fail_device{false};
};

void post(std::atomic<bool>& flag) noexcept {
    flag.store(true, std::memory_order_release);
    flag.notify_one();
}

void begin_stream(void* context, SglangServiceReceiptV1 receipt) {
    auto& fixture = *static_cast<Fixture*>(context);
    fixture.producer = std::jthread([&fixture, receipt] {
        fixture.ending.wait(false, std::memory_order_acquire);
        receipt.record_result(receipt.context, 1);
        receipt.release(receipt.context);
        fixture.leaving.wait(false, std::memory_order_acquire);
    });
}

void end_stream(void* context) noexcept {
    post(static_cast<Fixture*>(context)->ending);
}

void leave_producer(void* context) noexcept {
    post(static_cast<Fixture*>(context)->leaving);
}

unsigned closes(void* context) noexcept {
    return static_cast<Fixture*>(context)->closes.load(std::memory_order_acquire);
}

unsigned quiesces(void* context) noexcept {
    return static_cast<Fixture*>(context)->quiesces.load(std::memory_order_acquire);
}

void fail_device_once(void* context) noexcept {
    static_cast<Fixture*>(context)->fail_device.store(true, std::memory_order_release);
}

void close(void* context, [[maybe_unused]] int shutting_down) noexcept {
    static_cast<Fixture*>(context)->closes.fetch_add(1, std::memory_order_release);
}

int fail(SglangErrorV1* error, std::string_view message) noexcept {
    const auto count = std::min(message.size(), sizeof(error->message) - 1);
    std::copy_n(message.begin(), count, error->message);
    error->message[count] = '\0';
    return 1;
}

int quiesce(void* context, SglangErrorV1* error) noexcept {
    auto& fixture = *static_cast<Fixture*>(context);
    fixture.quiesces.fetch_add(1, std::memory_order_release);
    try {
        if (fixture.producer.joinable())
            fixture.producer.join();
        return 0;
    } catch (const std::exception& exception) {
        return fail(error, exception.what());
    }
}

int fence_device(void* context, SglangErrorV1* error) noexcept {
    auto& fixture = *static_cast<Fixture*>(context);
    if (fixture.producer.joinable())
        return fail(error, "Device fence ran before the producer joined");
    if (fixture.fail_device.exchange(false, std::memory_order_acq_rel))
        return fail(error, "First device fence failed");
    return 0;
}

int stop(void* context, SglangErrorV1* error) noexcept {
    auto* const fixture = static_cast<Fixture*>(context);
    if (fixture->producer.joinable())
        return fail(error, "Consumer stopped before its callback stack retired");
    if (fixture->producer_registration != 0) {
        if (fixture->service.remove_hooks(fixture->service_context, fixture->producer_registration,
                                          error) != 0)
            return 1;
        fixture->producer_registration = 0;
    }
    if (fixture->device_registration != 0 &&
        fixture->service.remove_hooks(fixture->service_context, fixture->device_registration,
                                      error) != 0)
        return 1;
    delete fixture;
    return 0;
}

int start(const SglangHostV1* host, [[maybe_unused]] const SglangPluginArgsV1* args,
          void** instance, SglangErrorV1* error) noexcept {
    SglangCapabilityV1 capability{};
    if (host->resolve(host->context, SGLANG_SERVICE_CONTROL_CAPABILITY, &capability, error) != 0)
        return 1;
    const auto& service = *static_cast<const SglangServiceControlV1*>(capability.api);
    try {
        auto fixture = std::make_unique<Fixture>(service, capability.context, 0, 0, std::jthread{});
        constexpr SglangServiceHooksV1 device{
            sizeof(device), nullptr, nullptr, fence_device, nullptr,
        };
        constexpr SglangServiceHooksV1 producer{sizeof(producer), nullptr, close, quiesce, nullptr};
        if (service.add_hooks(capability.context, &device, fixture.get(),
                              &fixture->device_registration, error) != 0)
            return 1;
        if (service.add_hooks(capability.context, &producer, fixture.get(),
                              &fixture->producer_registration, error) != 0) {
            SglangErrorV1 cleanup{};
            static_cast<void>(stop(fixture.release(), &cleanup));
            return 1;
        }
        *instance = fixture.release();
        return 0;
    } catch (const std::exception& exception) {
        return fail(error, exception.what());
    }
}

constexpr ServiceFixtureV1 fixture{
    begin_stream, end_stream, leave_producer, closes, quiesces, fail_device_once,
};

int get_capability(void* context, const char* name, SglangCapabilityV1* capability,
                   SglangErrorV1* error) noexcept {
    if (std::string_view(name) != SGLANG_SERVICE_FIXTURE_CAPABILITY)
        return fail(error, "Unknown fixture capability");
    *capability = {&fixture, context};
    return 0;
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_SERVICE_FIXTURE_CAPABILITY, "1.0.0"},
};
constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_SERVICE_CONTROL_CAPABILITY, "^1.0.0"},
};
constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "service-fixture",
    "1.0.0",
    capabilities,
    1,
    dependencies,
    1,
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
