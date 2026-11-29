#include "sglang/service_control/testing/fixture.h"
#include "sglang/core/plugin_runtime.h"
#include "sglang/telemetry.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <span>
#include <string_view>
#include <thread>

namespace {

using namespace std::chrono_literals;

[[noreturn]] void fail(const char* message) {
    static_cast<void>(std::fputs(message, stderr));
    static_cast<void>(std::fputc('\n', stderr));
    std::exit(EXIT_FAILURE);
}

void require(bool condition, const char* message) {
    if (!condition)
        fail(message);
}

template <typename Predicate> void wait_for(Predicate predicate, const char* message) {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!predicate()) {
        require(std::chrono::steady_clock::now() < deadline, message);
        std::this_thread::sleep_for(1ms);
    }
}

SglangCapabilityV1 resolve(const sglang::core::PluginRuntime& runtime, const char* name) {
    const auto capability = runtime.resolve(name, "^1.0.0");
    if (!capability)
        fail("Expected capability did not resolve");
    return *capability;
}

sglang::core::RuntimeUpdate apply(sglang::core::PluginRuntime& runtime, char** paths, bool update) {
    return runtime.apply(
        {
            {paths[1], "telemetry", "1.0.0"},
            {paths[update ? 3 : 2], "service-control", update ? "1.0.1" : "1.0.0"},
            {paths[4], "service-fixture", "1.0.0"},
        },
        {"service-control-check", "--service-warm-seconds=0"}, "service-control");
}

void check_attribution(const sglang::core::PluginRuntime& runtime) {
    const auto capability = resolve(runtime, SGLANG_TELEMETRY_CAPABILITY);
    const auto& telemetry = *static_cast<const SglangTelemetryV1*>(capability.api);
    SglangErrorV1 error{};
    SglangTelemetrySnapshotV1 stats{};
    require(telemetry.snapshot(capability.context, &stats, &error) == 0, error.message);
    require(stats.epoch_count == 2, "Controller replacement should preserve old observations");
    const auto epochs = std::span(stats.epochs, stats.epoch_count);
    const auto versions = std::span(epochs[1].packages, epochs[1].package_count);
    require(epochs[0].generation < epochs[1].generation &&
                std::ranges::any_of(
                    versions,
                    [](const SglangPackageVersionV1& version) {
                        return std::string_view(version.name) == "service-control" &&
                               std::string_view(version.version) == "1.0.1";
                    }),
            "Composition did not attribute the replacement controller's version");
    require(epochs[0].steady.requests == 1 && epochs[0].steady.errors == 1 &&
                epochs[0].update.rejected_requests == 1 && epochs[1].steady.requests == 1 &&
                epochs[1].steady.errors == 0,
            "Traffic was not attributed to its admission epoch and window");
    stats.release(stats.context);
}

void replace_under_stream(sglang::core::PluginRuntime& runtime, char** paths) {
    const auto controller = resolve(runtime, SGLANG_SERVICE_CONTROL_CAPABILITY);
    const auto fixture = resolve(runtime, SGLANG_SERVICE_FIXTURE_CAPABILITY);
    const auto& service = *static_cast<const SglangServiceControlV1*>(controller.api);
    const auto& producer = *static_cast<const ServiceFixtureV1*>(fixture.api);
    require(service.ready(controller.context) == 1, "Initial controller is unavailable");
    SglangErrorV1 error{};
    SglangServiceReceiptV1 receipt{};
    require(service.admit(controller.context, &receipt, &error) == SGLANG_SERVICE_ADMITTED,
            error.message);
    receipt.retain(receipt.context);
    producer.begin_stream(fixture.context, receipt);
    receipt.record_result(receipt.context, 0);
    receipt.release(receipt.context);

    producer.fail_device_once(fixture.context);
    auto update =
        std::async(std::launch::async, [&runtime, paths] { return apply(runtime, paths, true); });
    wait_for([&] { return producer.closes(fixture.context) == 1; },
             "Drain did not notify producer");
    SglangServiceStateV1 state{};
    service.state(controller.context, &state);
    require(state.phase == SGLANG_SERVICE_DRAINING && state.active_requests == 1 &&
                producer.quiesces(fixture.context) == 0 && service.ready(controller.context) == 0,
            "Drain did not preserve the retained stream");
    require(service.admit(controller.context, &receipt, &error) == SGLANG_SERVICE_UNAVAILABLE,
            "Controller admitted new work during drain");
    service.record_rejection(controller.context);
    producer.end_stream(fixture.context);
    wait_for([&] { return producer.quiesces(fixture.context) == 1; }, "Producer did not quiesce");
    service.state(controller.context, &state);
    require(state.active_requests == 0 && update.wait_for(0s) != std::future_status::ready,
            "Replacement passed a still-running callback stack");
    producer.leave_producer(fixture.context);
    const auto attempt = update.get();
    require(!attempt.applied &&
                attempt.error.find("First device fence failed") != std::string::npos,
            "Device quiescence failure did not block replacement");
    require(service.ready(controller.context) == 0 && producer.closes(fixture.context) == 1 &&
                producer.quiesces(fixture.context) == 1,
            "Failed drain reopened admission or repeated completed work");
}

}

int main(int argc, char** argv) {
    require(argc == 5, "Pass telemetry, both service-control versions, and the consumer fixture");
    sglang::core::PluginRuntime runtime;
    const auto opened = apply(runtime, argv, false);
    require(opened.applied, opened.error.c_str());
    replace_under_stream(runtime, argv);
    const auto updated = apply(runtime, argv, true);
    require(updated.applied, updated.error.c_str());
    const auto controller = resolve(runtime, SGLANG_SERVICE_CONTROL_CAPABILITY);
    const auto& service = *static_cast<const SglangServiceControlV1*>(controller.api);
    SglangErrorV1 error{};
    SglangServiceReceiptV1 receipt{};
    require(service.admit(controller.context, &receipt, &error) == SGLANG_SERVICE_ADMITTED,
            error.message);
    receipt.record_result(receipt.context, 0);
    receipt.release(receipt.context);
    check_attribution(runtime);
    const auto closed = runtime.shutdown();
    require(closed.applied, closed.error.c_str());
    std::puts("PASS service admission, callback fencing, drain retry, and controller replacement");
}
