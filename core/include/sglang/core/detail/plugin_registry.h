#pragma once

#include "sglang/core/detail/semver.h"
#include "sglang/core/plugin_runtime.h"

#include <atomic>
#include <map>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace sglang::core::detail {

class SharedLibrary {
  public:
    explicit SharedLibrary(const std::string& path);
    ~SharedLibrary();
    SharedLibrary(const SharedLibrary&) = delete;
    SharedLibrary& operator=(const SharedLibrary&) = delete;
    SharedLibrary(SharedLibrary&&) = delete;
    SharedLibrary& operator=(SharedLibrary&&) = delete;
    const SglangPluginV1& descriptor() const;
    const char* usage(const PluginSelection& selection) const;

  private:
    void* handle_;
};

class RuntimeFailure {
  public:
    RuntimeFailure();
    ~RuntimeFailure();
    RuntimeFailure(const RuntimeFailure&) = delete;
    RuntimeFailure& operator=(const RuntimeFailure&) = delete;
    RuntimeFailure(RuntimeFailure&&) = delete;
    RuntimeFailure& operator=(RuntimeFailure&&) = delete;
    int fd() const noexcept;
    std::optional<std::string> message() const;
    void report(const char* message) noexcept;

  private:
    int fd_;
    std::atomic_flag reported_;
    std::atomic<bool> ready_{false};
    SglangErrorV1 failure_{};
};

struct Package;

struct Provider {
    Package* package;
    std::size_t capability_index;

    bool operator==(const Provider&) const;
};

struct CapabilityInfo {
    std::string_view name;
    SemVer version;
};

using BindingList = std::vector<Provider>;

struct Cleanup {
    SglangCleanupV1 callback;
    void* context;
};

struct Package {
    Package(PluginSelection selected, std::shared_ptr<RuntimeFailure> failure);
    ~Package();
    Package(const Package&) = delete;
    Package& operator=(const Package&) = delete;
    Package(Package&&) = delete;
    Package& operator=(Package&&) = delete;

    void validate_arguments(const SglangPluginArgsV1& arguments) const;
    void start(const BindingList& bindings, const SglangPluginArgsV1& arguments);
    void stop();
    bool needs_stop() const noexcept;

    PluginSelection selection;
    SharedLibrary library;
    const SglangPluginV1& descriptor;
    std::vector<CapabilityInfo> capabilities;
    std::vector<SglangCapabilityV1> exports;

  private:
    static int resolve_dependency(void* context, const char* name, SglangCapabilityV1* result,
                                  SglangErrorV1* error) noexcept;
    static int track_cleanup(void* context, SglangCleanupV1 callback, void* callback_context,
                             SglangErrorV1* error) noexcept;
    static void report_fatal(void* context, const char* message) noexcept;

    std::shared_ptr<RuntimeFailure> failure_;
    SglangHostV1 host_;
    const BindingList* starting_bindings_ = nullptr;
    void* instance_ = nullptr;
    bool started_ = false;
    std::vector<Cleanup> cleanups_;
};

using ProviderIndex = std::map<std::string_view, std::vector<Provider>, std::less<>>;

struct PlannedPackage {
    std::shared_ptr<Package> package;
    BindingList bindings;
    std::optional<std::vector<std::string>> argument_override;
    std::vector<const char*> argv;
    bool restart;
};

struct CapabilityRequirement {
    std::string_view name;
    std::string_view version_range;
};

struct Plan {
    Plan(std::vector<PluginSelection> selections, std::vector<std::string> args,
         std::string_view coordinator, const Plan* previous,
         const std::shared_ptr<RuntimeFailure>& failure);
    ~Plan();
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;
    Plan(Plan&&) = delete;
    Plan& operator=(Plan&&) = delete;
    void start();
    void stop(const Plan* next);
    void stop_restarted();
    bool equivalent(const Plan& next) const;
    std::optional<SglangCapabilityV1> resolve(CapabilityRequirement requirement,
                                              bool* ambiguous = nullptr) const;
    void before_change(bool shutting_down);
    void after_change(std::uint64_t generation);

    std::vector<PlannedPackage> packages;

  private:
    void prepare_arguments();
    SglangPluginArgsV1 arguments_view(const PlannedPackage& node) const noexcept;
    static int resolve_composition(void* context, const char* name, const char* version_range,
                                   SglangCapabilityV1* capability, SglangErrorV1* error) noexcept;

    ProviderIndex providers_;
    std::vector<std::string> arguments_;
    std::vector<const char*> argv_;
    std::optional<Provider> coordinator_;
    std::optional<SglangCapabilityV1> engaged_coordinator_;
    std::vector<SglangPackageVersionV1> package_versions_;
};

std::optional<Provider> resolve_provider(const ProviderIndex& providers,
                                         CapabilityRequirement requirement,
                                         bool* ambiguous = nullptr);

}
