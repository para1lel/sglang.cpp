#include "sglang/core/plugin_runtime.h"
#include "sglang/telemetry.h"

#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {

[[noreturn]] void fail(const char* message) {
    static_cast<void>(std::fputs(message, stderr));
    static_cast<void>(std::fputc('\n', stderr));
    std::exit(EXIT_FAILURE);
}

void require(bool condition, const char* message) {
    if (!condition)
        fail(message);
}

void check_windows(const SglangTelemetryV1& api, void* context) {
    SglangErrorV1 error{};
    char package_name[] = "sample";
    char package_version[] = "1.0.0";
    const SglangPackageVersionV1 packages[]{{package_name, package_version}};
    const SglangCompositionV1 old{1, packages, 1, nullptr, nullptr};
    require(api.publish(context, &old, 30, &error) == 0, error.message);
    SglangTelemetryTicketV1 streamed{};
    SglangTelemetryTicketV1 probe{};
    require(api.admit(context, 1, &streamed, &error) == 0, error.message);
    require(api.admit(context, 1, &probe, &error) == 0, error.message);
    api.complete(context, &probe, 1, 1);
    api.begin_update(context, 1);
    api.record_rejection(context, 1);
    require(api.admit(context, 1, &probe, &error) != 0, "Drain kept telemetry admission open");
    api.complete(context, &streamed, 1, 0);

    package_name[0] = 'S';
    package_version[0] = '2';
    const SglangCompositionV1 next{2, packages, 1, nullptr, nullptr};
    require(api.publish(context, &next, 0, &error) == 0, error.message);
    require(api.admit(context, 2, &streamed, &error) == 0, error.message);
    api.complete(context, &streamed, 0, 0);

    SglangTelemetrySnapshotV1 snapshot{};
    require(api.snapshot(context, &snapshot, &error) == 0, error.message);
    require(snapshot.epoch_count == 2, "Expected two telemetry epochs");
    const auto& prior = snapshot.epochs[0];
    const auto& current = snapshot.epochs[1];
    require(prior.package_count == 1 && std::string_view(prior.packages[0].name) == "sample" &&
                std::string_view(prior.packages[0].version) == "1.0.0" &&
                std::string_view(current.packages[0].version) == "2.0.0",
            "Published identities did not retain their original values");
    require(prior.total.requests == 1 && prior.total.errors == 1 &&
                prior.total.active_requests == 0,
            "Probe or streamed failure was accounted incorrectly");
    require(prior.warm.requests == 1 && prior.warm.errors == 1 && prior.steady.requests == 0 &&
                prior.total.rejected_requests == 1 && prior.update.rejected_requests == 1 &&
                prior.update.requests == 0,
            "Completion or rejection lost its observation window");
    require(current.steady.requests == 1 && current.warm.requests == 0 && current.total.errors == 0,
            "Zero warm interval did not classify the request in steady traffic");
    snapshot.release(snapshot.context);
}

}

int main(int argc, char** argv) {
    require(argc == 2, "Pass the telemetry shared library path");
    sglang::core::PluginRuntime runtime;
    const auto applied = runtime.apply({{argv[1], "telemetry", "1.0.0"}}, {});
    require(applied.applied, applied.error.c_str());
    const auto capability = runtime.resolve(SGLANG_TELEMETRY_CAPABILITY, "^1.0.0");
    if (!capability)
        fail("Telemetry did not resolve");
    const auto& api = *static_cast<const SglangTelemetryV1*>(capability->api);
    require(api.struct_size >= sizeof(api), "Unexpected telemetry ABI size");
    check_windows(api, capability->context);
    SglangErrorV1 error{};
    SglangTelemetrySnapshotV1 outstanding{};
    require(api.snapshot(capability->context, &outstanding, &error) == 0, error.message);
    const auto busy = runtime.shutdown();
    require(!busy.applied && busy.error.find("Telemetry still owns") != std::string_view::npos,
            "Telemetry stopped with an outstanding snapshot");
    require(outstanding.epoch_count == 2 && outstanding.epochs[1].generation == 2,
            "Failed shutdown invalidated a snapshot");
    outstanding.release(outstanding.context);
    const auto stopped = runtime.shutdown();
    require(stopped.applied, stopped.error.c_str());
    std::puts("PASS telemetry attribution, completion, rejections, and traffic windows");
}
