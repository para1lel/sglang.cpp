#include "sglang/core/detail/plugin_registry.h"

#include <algorithm>
#include <limits>
#include <span>
#include <cstring>
#include <filesystem>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace sglang::core::detail {
namespace {

using PackageIndex = std::map<std::string_view, std::size_t, std::less<>>;

std::span<const std::string>
effective_options(const std::vector<std::string>& global,
                  const std::optional<std::vector<std::string>>& override) {
    if (override)
        return *override;
    const std::span<const std::string> arguments(global);
    return arguments.subspan(global.empty() ? 0 : 1);
}
using Packages = std::vector<PlannedPackage>;

const SemVer& version_of(const Provider& provider) {
    return provider.package->capabilities[provider.capability_index].version;
}

const PlannedPackage* find_package(const Plan* plan, std::string_view name) {
    if (plan == nullptr)
        return nullptr;
    const auto found = std::ranges::find_if(plan->packages, [name](const PlannedPackage& node) {
        return node.package->selection.name == name;
    });
    return found == plan->packages.end() ? nullptr : &*found;
}

std::shared_ptr<Package> select_package(PluginSelection selection, const PlannedPackage* previous,
                                        const std::shared_ptr<RuntimeFailure>& failure) {
    if (selection.path.empty() || selection.name.empty() || !SemVer::parse(selection.version) ||
        selection.path.find('\0') != std::string::npos) {
        throw std::runtime_error("Invalid package selection: " + selection.name);
    }
    selection.path = std::filesystem::canonical(selection.path).string();
    if (previous != nullptr && previous->package->selection.path == selection.path &&
        previous->package->selection.version == selection.version) {
        return previous->package;
    }
    return std::make_shared<Package>(std::move(selection), failure);
}

BindingList bind_dependencies(const Package& package, const ProviderIndex& providers) {
    BindingList bindings;
    bindings.reserve(package.descriptor.dependency_count);
    for (std::size_t i = 0; i < package.descriptor.dependency_count; ++i) {
        const auto& dependency = package.descriptor.dependencies[i];
        if (dependency.name == nullptr || *dependency.name == '\0' ||
            dependency.version_range == nullptr ||
            !match_version_range(SemVer{"0", "0", "0", {}}, dependency.version_range).has_value()) {
            throw std::runtime_error("Invalid dependency declaration in " + package.selection.name);
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (std::string_view(dependency.name) == package.descriptor.dependencies[j].name) {
                throw std::runtime_error("Duplicate dependency in " + package.selection.name);
            }
        }
        const auto provider =
            resolve_provider(providers, {dependency.name, dependency.version_range});
        if (!provider) {
            throw std::runtime_error(package.selection.name + " requires unambiguous capability " +
                                     dependency.name + " " + dependency.version_range);
        }
        bindings.push_back(*provider);
    }
    return bindings;
}

Provider select_coordinator(const Packages& packages, const PackageIndex& indices,
                            std::string_view name) {
    const auto selected = indices.find(name);
    if (selected == indices.end())
        throw std::runtime_error("Coordinator is not selected: " + std::string(name));
    auto* package = packages[selected->second].package.get();
    const auto& capabilities = package->capabilities;
    const auto position =
        std::ranges::find(capabilities, SGLANG_LIFECYCLE_CAPABILITY, &CapabilityInfo::name);
    if (position == capabilities.end() ||
        !match_version_range(position->version, SGLANG_LIFECYCLE_VERSION).value_or(false)) {
        throw std::runtime_error(std::string("Coordinator must provide ") +
                                 SGLANG_LIFECYCLE_CAPABILITY + " " + SGLANG_LIFECYCLE_VERSION +
                                 ": " + std::string(name));
    }
    return {package, static_cast<std::size_t>(position - capabilities.begin())};
}

const SglangLifecycleV1& lifecycle_api(const SglangCapabilityV1& capability) {
    const auto& api = *static_cast<const SglangLifecycleV1*>(capability.api);
    if (api.struct_size < sizeof(SglangLifecycleV1) || api.before_change == nullptr ||
        api.after_change == nullptr) {
        throw std::runtime_error("Invalid coordinator lifecycle capability");
    }
    return api;
}

std::runtime_error lifecycle_failure(std::string_view phase, const SglangErrorV1& error) {
    const auto* const end = std::ranges::find(error.message, '\0');
    const std::string message(error.message, end);
    return std::runtime_error("Coordinator " + std::string(phase) + " failed" +
                              (message.empty() ? std::string{} : ": " + message));
}

int resolve_failure(SglangErrorV1* error, std::string_view message) noexcept {
    if (error != nullptr) {
        const auto size = std::min(message.size(), sizeof(error->message) - 1);
        std::memcpy(error->message, message.data(), size);
        error->message[size] = '\0';
    }
    return SGLANG_RESOLVE_ERROR;
}

enum class Visit { unseen, visiting, complete };

struct VisitFrame {
    std::size_t index;
    std::size_t next_dependency = 0;
};

Packages order_packages(const PackageIndex& indices, Packages& selected) {
    Packages ordered;
    ordered.reserve(selected.size());
    std::vector<Visit> visits(selected.size());
    std::vector<VisitFrame> stack;
    for (const auto& [name, index] : indices) {
        if (visits[index] == Visit::complete)
            continue;
        visits[index] = Visit::visiting;
        stack.push_back({index});
        while (!stack.empty()) {
            auto& frame = stack.back();
            auto& node = selected[frame.index];
            if (frame.next_dependency == node.bindings.size()) {
                visits[frame.index] = Visit::complete;
                ordered.push_back(std::move(node));
                stack.pop_back();
                continue;
            }
            const auto& dependency = node.bindings[frame.next_dependency];
            const auto provider = indices.at(dependency.package->selection.name);
            if (visits[provider] == Visit::visiting) {
                throw std::runtime_error("Dependency cycle involving " +
                                         node.package->selection.name);
            }
            if (visits[provider] == Visit::unseen) {
                visits[provider] = Visit::visiting;
                stack.push_back({provider});
                continue;
            }
            node.restart |= selected[provider].restart;
            ++frame.next_dependency;
        }
    }
    return ordered;
}

}

std::optional<Provider> resolve_provider(const ProviderIndex& providers,
                                         CapabilityRequirement requirement, bool* ambiguous) {
    const auto found = providers.find(requirement.name);
    if (found == providers.end())
        return std::nullopt;
    std::optional<Provider> best;
    for (const auto& provider : found->second) {
        const auto& version = version_of(provider);
        if (best && version < version_of(*best))
            break;
        if (!match_version_range(version, requirement.version_range).value_or(false))
            continue;
        if (best) {
            if (ambiguous != nullptr)
                *ambiguous = true;
            return std::nullopt;
        }
        best = provider;
    }
    return best;
}

Plan::Plan(std::vector<PluginSelection> selections, std::vector<std::string> args,
           std::string_view coordinator, const Plan* previous,
           const std::shared_ptr<RuntimeFailure>& failure)
    : arguments_(std::move(args)) {
    PackageIndex indices;
    Packages selected;
    selected.reserve(selections.size());
    const bool changed_program =
        previous != nullptr && !std::ranges::equal(arguments_ | std::views::take(1),
                                                   previous->arguments_ | std::views::take(1));
    for (auto& selection : selections) {
        const auto* old_node = find_package(previous, selection.name);
        auto argument_override = std::move(selection.args);
        selection.args.reset();
        auto package = select_package(std::move(selection), old_node, failure);
        if (!indices.emplace(package->selection.name, selected.size()).second) {
            throw std::runtime_error("Duplicate package selection: " + package->selection.name);
        }
        for (std::size_t i = 0; i < package->capabilities.size(); ++i) {
            providers_[package->capabilities[i].name].push_back({package.get(), i});
        }
        const bool restart = old_node == nullptr || old_node->package != package ||
                             changed_program ||
                             !std::ranges::equal(effective_options(arguments_, argument_override),
                                                 effective_options(previous->arguments_,
                                                                   old_node->argument_override));
        selected.push_back({std::move(package), {}, std::move(argument_override), {}, restart});
    }
    for (auto& [name, versions] : providers_) {
        std::ranges::sort(versions, std::greater<>{}, version_of);
    }
    for (auto& node : selected) {
        node.bindings = bind_dependencies(*node.package, providers_);
        const auto* old_node = find_package(previous, node.package->selection.name);
        node.restart |= old_node != nullptr && old_node->bindings != node.bindings;
    }
    if (!coordinator.empty()) {
        coordinator_ = select_coordinator(selected, indices, coordinator);
        package_versions_.reserve(selected.size());
        for (const auto& [name, index] : indices) {
            const auto& selection = selected[index].package->selection;
            package_versions_.push_back({selection.name.c_str(), selection.version.c_str()});
        }
    }
    packages = order_packages(indices, selected);
    prepare_arguments();
    for (const auto& node : packages)
        node.package->validate_arguments(arguments_view(node));
}

Plan::~Plan() = default;

void Plan::prepare_arguments() {
    argv_.reserve(arguments_.size() + 1);
    for (const auto& value : arguments_)
        argv_.push_back(value.c_str());
    argv_.push_back(nullptr);
    for (auto& node : packages) {
        if (!node.argument_override)
            continue;
        const std::size_t argc = node.argument_override->size() + (arguments_.empty() ? 0 : 1);
        if (argc > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("Too many arguments for package " +
                                     node.package->selection.name);
        node.argv.reserve(argc + 1);
        if (!arguments_.empty())
            node.argv.push_back(arguments_.front().c_str());
        for (const auto& value : *node.argument_override)
            node.argv.push_back(value.c_str());
        node.argv.push_back(nullptr);
    }
}

SglangPluginArgsV1 Plan::arguments_view(const PlannedPackage& node) const noexcept {
    const auto& argv = node.argument_override ? node.argv : argv_;
    return {static_cast<int>(argv.size() - 1), argv.data()};
}

void Plan::start() {
    for (const auto& node : packages) {
        if (!node.package->needs_stop())
            node.package->start(node.bindings, arguments_view(node));
    }
}

void Plan::stop(const Plan* next) {
    for (const auto& node : std::views::reverse(packages)) {
        const auto* replacement = find_package(next, node.package->selection.name);
        if (replacement == nullptr || replacement->restart)
            node.package->stop();
    }
}

void Plan::stop_restarted() {
    for (const auto& node : std::views::reverse(packages)) {
        if (node.restart)
            node.package->stop();
    }
}

bool Plan::equivalent(const Plan& next) const {
    return packages.size() == next.packages.size() && coordinator_ == next.coordinator_ &&
           std::ranges::none_of(next.packages, &PlannedPackage::restart);
}

std::optional<SglangCapabilityV1> Plan::resolve(CapabilityRequirement requirement,
                                                bool* ambiguous) const {
    const auto provider = resolve_provider(providers_, requirement, ambiguous);
    if (!provider)
        return std::nullopt;
    return provider->package->exports[provider->capability_index];
}

int Plan::resolve_composition(void* context, const char* name, const char* version_range,
                              SglangCapabilityV1* capability, SglangErrorV1* error) noexcept {
    if (context == nullptr || name == nullptr || *name == '\0' || version_range == nullptr ||
        capability == nullptr ||
        !match_version_range(SemVer{"0", "0", "0", {}}, version_range).has_value()) {
        return resolve_failure(error, "Invalid composition capability lookup");
    }
    *capability = {};
    bool ambiguous = false;
    const auto& plan = *static_cast<const Plan*>(context);
    if (const auto resolved = plan.resolve({name, version_range}, &ambiguous)) {
        *capability = *resolved;
        return SGLANG_RESOLVE_FOUND;
    }
    return ambiguous ? resolve_failure(error, "Ambiguous composition capability")
                     : SGLANG_RESOLVE_NOT_FOUND;
}

void Plan::before_change(bool shutting_down) {
    if (!engaged_coordinator_)
        return;
    const auto& capability = *engaged_coordinator_;
    const auto& api = lifecycle_api(capability);
    SglangErrorV1 error{};
    if (api.before_change(capability.context, static_cast<int>(shutting_down), &error) != 0)
        throw lifecycle_failure("before_change", error);
    engaged_coordinator_.reset();
}

void Plan::after_change(std::uint64_t generation) {
    if (!coordinator_)
        return;
    const auto capability = coordinator_->package->exports[coordinator_->capability_index];
    const auto& api = lifecycle_api(capability);
    const SglangCompositionV1 composition{
        generation, package_versions_.data(), package_versions_.size(), this, resolve_composition,
    };
    engaged_coordinator_ = capability;
    SglangErrorV1 error{};
    if (api.after_change(capability.context, &composition, &error) != 0)
        throw lifecycle_failure("after_change", error);
}

}
