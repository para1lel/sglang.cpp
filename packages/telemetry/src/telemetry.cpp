#include "sglang/telemetry.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr double nanoseconds_per_second = 1'000'000'000;
constexpr double nanoseconds_per_millisecond = 1'000'000;

enum class Window : std::uint32_t { steady, warm };

struct Counts {
    std::uint64_t requests = 0;
    std::uint64_t errors = 0;
    std::uint64_t active = 0;
    std::uint64_t rejected = 0;
    std::uint64_t first_ns = 0;
    std::uint64_t last_ns = 0;
    double latency_ns = 0;
};

struct PackageSet {
    explicit PackageSet(const SglangCompositionV1& composition);

    struct Identity {
        std::string name;
        std::string version;
    };
    std::vector<Identity> identities;
    std::vector<SglangPackageVersionV1> versions;
};

struct Epoch {
    explicit Epoch(const SglangCompositionV1& composition);

    PackageSet packages;
    std::uint64_t warm_until = 0;
    std::optional<std::uint64_t> update_started = std::nullopt;
    std::optional<std::uint64_t> update_ended = std::nullopt;
    Counts total{};
    Counts steady{};
    Counts update{};
    Counts warm{};
};

struct Telemetry {
    const Clock::time_point origin = Clock::now();
    std::mutex mutex;
    std::map<std::uint64_t, Epoch> epochs;
    std::uint64_t active = 0;
    std::size_t snapshots = 0;
};

struct Snapshot {
    explicit Snapshot(Telemetry& owner);

    Telemetry* telemetry;
    std::vector<SglangTelemetryEpochStatsV1> epochs;
};

PackageSet::PackageSet(const SglangCompositionV1& composition) {
    identities.reserve(composition.package_count);
    versions.reserve(composition.package_count);
    for (std::size_t index = 0; index < composition.package_count; ++index) {
        const auto& package = composition.packages[index];
        identities.push_back({package.name, package.version});
    }
    for (const auto& package : identities)
        versions.push_back({package.name.c_str(), package.version.c_str()});
}

Epoch::Epoch(const SglangCompositionV1& composition) : packages(composition) {
}

Snapshot::Snapshot(Telemetry& owner) : telemetry(&owner) {
}

int fail(SglangErrorV1* error, std::string_view message) noexcept {
    if (error != nullptr) {
        const auto count = std::min(message.size(), sizeof(error->message) - 1);
        std::copy_n(message.begin(), count, error->message);
        error->message[count] = '\0';
    }
    return 1;
}

std::uint64_t now_ns(const Telemetry& telemetry) noexcept {
    const auto time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - telemetry.origin);
    return static_cast<std::uint64_t>(time.count());
}

void finish(Counts& counts, const SglangTelemetryTicketV1& ticket, std::uint64_t now, bool failed,
            bool discarded) noexcept {
    --counts.active;
    if (discarded)
        return;
    counts.first_ns =
        counts.requests == 0 ? ticket.admitted_ns : std::min(counts.first_ns, ticket.admitted_ns);
    counts.last_ns = std::max(counts.last_ns, now);
    ++counts.requests;
    counts.errors += static_cast<std::uint64_t>(failed);
    counts.latency_ns += static_cast<double>(now - ticket.admitted_ns);
}

SglangTelemetryWindowV1 window_stats(const Counts& counts, std::uint64_t duration_ns) noexcept {
    const auto duration = static_cast<double>(duration_ns) / nanoseconds_per_second;
    const auto requests = static_cast<double>(counts.requests);
    return {
        counts.requests,
        counts.errors,
        counts.active,
        counts.rejected,
        duration,
        duration > 0 ? requests / duration : 0,
        counts.requests != 0 ? counts.latency_ns / requests / nanoseconds_per_millisecond : 0,
    };
}

SglangTelemetryWindowV1 window_stats(const Counts& counts) noexcept {
    return window_stats(counts, counts.last_ns - counts.first_ns);
}

void release_snapshot(void* context) noexcept {
    auto snapshot = std::unique_ptr<Snapshot>(static_cast<Snapshot*>(context));
    auto& telemetry = *snapshot->telemetry;
    snapshot.reset();
    const std::scoped_lock lock(telemetry.mutex);
    --telemetry.snapshots;
}

int snapshot(void* context, SglangTelemetrySnapshotV1* output, SglangErrorV1* error) noexcept {
    auto& telemetry = *static_cast<Telemetry*>(context);
    *output = {};
    try {
        const std::scoped_lock lock(telemetry.mutex);
        const auto now = now_ns(telemetry);
        auto result = std::make_unique<Snapshot>(telemetry);
        result->epochs.reserve(telemetry.epochs.size());
        for (const auto& [generation, epoch] : telemetry.epochs) {
            const auto elapsed =
                epoch.update_started ? epoch.update_ended.value_or(now) - *epoch.update_started : 0;
            const auto& packages = epoch.packages.versions;
            result->epochs.push_back({
                generation,
                packages.data(),
                packages.size(),
                window_stats(epoch.total),
                window_stats(epoch.steady),
                window_stats(epoch.update, elapsed),
                window_stats(epoch.warm),
            });
        }
        const auto* const epochs = result->epochs.data();
        const auto count = result->epochs.size();
        *output = {result.release(), epochs, count, release_snapshot};
        ++telemetry.snapshots;
        return 0;
    } catch (const std::exception& exception) {
        return fail(error, exception.what());
    }
}

int publish(void* context, const SglangCompositionV1* composition, std::uint32_t warm_seconds,
            SglangErrorV1* error) noexcept {
    auto& telemetry = *static_cast<Telemetry*>(context);
    try {
        const std::scoped_lock lock(telemetry.mutex);
        auto& epochs = telemetry.epochs;
        if (!epochs.empty() && composition->generation <= epochs.rbegin()->first)
            return fail(error, "Telemetry generation must increase on publication");
        auto* const prior = epochs.empty() ? nullptr : &epochs.rbegin()->second;
        auto& epoch = epochs.try_emplace(composition->generation, *composition).first->second;
        const auto now = now_ns(telemetry);
        epoch.warm_until = now + (std::uint64_t{1'000'000'000} * warm_seconds);
        if (prior != nullptr && prior->update_started)
            prior->update_ended = now;
        return 0;
    } catch (const std::exception& exception) {
        return fail(error, exception.what());
    }
}

void begin_update(void* context, std::uint64_t generation) noexcept {
    auto& telemetry = *static_cast<Telemetry*>(context);
    const std::scoped_lock lock(telemetry.mutex);
    const auto entry = telemetry.epochs.find(generation);
    if (entry != telemetry.epochs.end() && !entry->second.update_started)
        entry->second.update_started = now_ns(telemetry);
}

int admit(void* context, std::uint64_t generation, SglangTelemetryTicketV1* ticket,
          SglangErrorV1* error) noexcept {
    auto& telemetry = *static_cast<Telemetry*>(context);
    const std::scoped_lock lock(telemetry.mutex);
    const auto entry = telemetry.epochs.find(generation);
    if (entry == telemetry.epochs.end() || entry->second.update_started)
        return fail(error, "Telemetry epoch is closed to admission");
    auto& epoch = entry->second;
    const auto now = now_ns(telemetry);
    const auto window = now < epoch.warm_until ? Window::warm : Window::steady;
    auto& counts = window == Window::warm ? epoch.warm : epoch.steady;
    ++epoch.total.active;
    ++counts.active;
    ++telemetry.active;
    *ticket = {generation, now, static_cast<std::uint32_t>(window)};
    return 0;
}

void complete(void* context, const SglangTelemetryTicketV1* ticket, int failed,
              int discarded) noexcept {
    auto& telemetry = *static_cast<Telemetry*>(context);
    const std::scoped_lock lock(telemetry.mutex);
    auto& epoch = telemetry.epochs.find(ticket->generation)->second;
    const auto now = now_ns(telemetry);
    finish(epoch.total, *ticket, now, failed != 0, discarded != 0);
    auto& window = static_cast<Window>(ticket->window) == Window::warm ? epoch.warm : epoch.steady;
    finish(window, *ticket, now, failed != 0, discarded != 0);
    --telemetry.active;
}

void record_rejection(void* context, std::uint64_t generation) noexcept {
    auto& telemetry = *static_cast<Telemetry*>(context);
    const std::scoped_lock lock(telemetry.mutex);
    const auto entry = telemetry.epochs.find(generation);
    if (entry == telemetry.epochs.end())
        return;
    auto& epoch = entry->second;
    const auto now = now_ns(telemetry);
    auto& open_window = now < epoch.warm_until ? epoch.warm : epoch.steady;
    auto& window = epoch.update_started ? epoch.update : open_window;
    ++epoch.total.rejected;
    ++window.rejected;
}

int start([[maybe_unused]] const SglangHostV1* host,
          [[maybe_unused]] const SglangPluginArgsV1* arguments, void** instance,
          SglangErrorV1* error) noexcept {
    try {
        *instance = new Telemetry;
        return 0;
    } catch (const std::exception& exception) {
        return fail(error, exception.what());
    }
}

int stop(void* instance, SglangErrorV1* error) noexcept {
    auto* const telemetry = static_cast<Telemetry*>(instance);
    {
        const std::scoped_lock lock(telemetry->mutex);
        if (telemetry->active != 0 || telemetry->snapshots != 0)
            return fail(error, "Telemetry still owns active tickets or snapshots");
    }
    delete telemetry;
    return 0;
}

constexpr SglangTelemetryV1 api{
    sizeof(SglangTelemetryV1), snapshot, publish, begin_update, admit, complete, record_rejection,
};

int get_capability(void* instance, const char* name, SglangCapabilityV1* capability,
                   SglangErrorV1* error) noexcept {
    if (std::string_view(name) != SGLANG_TELEMETRY_CAPABILITY)
        return fail(error, "Unknown telemetry capability");
    *capability = {&api, instance};
    return 0;
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_TELEMETRY_CAPABILITY, SGLANG_TELEMETRY_VERSION},
};
constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "telemetry",
    "1.0.0",
    capabilities,
    1,
    nullptr,
    0,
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
