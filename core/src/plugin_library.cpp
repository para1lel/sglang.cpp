#include "sglang/core/detail/plugin_registry.h"

#include <algorithm>
#include <cstring>
#include <dlfcn.h>
#include <link.h>
#include <stdexcept>
#include <utility>

namespace sglang::core::detail {
namespace {

bool valid_name(const char* name) {
    if (name == nullptr || *name == '\0')
        return false;
    return std::ranges::all_of(std::string_view(name), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '.' || c == '-' || c == '_';
    });
}

int fail(SglangErrorV1* error, std::string_view message) noexcept {
    if (error != nullptr) {
        const auto size = std::min(message.size(), sizeof(error->message) - 1);
        std::memcpy(error->message, message.data(), size);
        error->message[size] = '\0';
    }
    return 1;
}

std::runtime_error callback_error(const Package& package, const char* operation,
                                  const SglangErrorV1& error) {
    const auto* const end = std::ranges::find(error.message, '\0');
    const std::string message(error.message, end);
    return std::runtime_error(package.selection.name + " " + operation + " failed" +
                              (message.empty() ? std::string{} : ": " + message));
}

const SglangPluginV1& checked_descriptor(const SharedLibrary& library,
                                         const PluginSelection& selection) {
    const auto& descriptor = library.descriptor();
    if (!valid_name(descriptor.name) || descriptor.version == nullptr ||
        selection.name != descriptor.name || selection.version != descriptor.version) {
        throw std::runtime_error("Package identity does not match selection: " + selection.path);
    }
    if (descriptor.start == nullptr || descriptor.stop == nullptr ||
        (descriptor.capability_count != 0 &&
         (descriptor.capabilities == nullptr || descriptor.get_capability == nullptr)) ||
        (descriptor.dependency_count != 0 && descriptor.dependencies == nullptr)) {
        throw std::runtime_error("Incomplete package descriptor: " + selection.name);
    }
    return descriptor;
}

}

SharedLibrary::SharedLibrary(const std::string& path)
    : handle_(::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
    if (handle_ == nullptr)
        throw std::runtime_error("Cannot load " + path + ": " + ::dlerror());
}

SharedLibrary::~SharedLibrary() {
    if (handle_ != nullptr)
        ::dlclose(handle_);
}

const SglangPluginV1& SharedLibrary::descriptor() const {
    ::dlerror();
    auto* address = ::dlsym(handle_, "sglang_plugin_v1");
    if (const char* error = ::dlerror(); error != nullptr)
        throw std::runtime_error(error);
    if (address == nullptr)
        throw std::runtime_error("Missing sglang_plugin_v1 entry point");
    link_map* selected_map = nullptr;
    if (::dlinfo(handle_, RTLD_DI_LINKMAP, static_cast<void*>(&selected_map)) != 0 ||
        selected_map == nullptr)
        throw std::runtime_error("Cannot identify selected plugin library");
    Dl_info symbol_info{};
    void* symbol_map = nullptr;
    if (::dladdr1(address, &symbol_info, &symbol_map, RTLD_DL_LINKMAP) == 0 ||
        symbol_map != selected_map) {
        throw std::runtime_error("Selected library does not define sglang_plugin_v1");
    }
    const auto entry = reinterpret_cast<SglangPluginEntryV1>(address);
    const auto* descriptor = entry();
    if (descriptor == nullptr || descriptor->abi_version != SGLANG_PLUGIN_ABI_V1 ||
        descriptor->struct_size < offsetof(SglangPluginV1, validate_args)) {
        throw std::runtime_error("Unsupported plugin ABI descriptor");
    }
    return *descriptor;
}

const char* SharedLibrary::usage(const PluginSelection& selection) const {
    const auto& plugin = checked_descriptor(*this, selection);
    constexpr auto size = offsetof(SglangPluginV1, usage) + sizeof(SglangPluginV1::usage);
    return plugin.struct_size < size ? nullptr : plugin.usage;
}

bool Provider::operator==(const Provider& other) const = default;

Package::Package(PluginSelection selected, std::shared_ptr<RuntimeFailure> failure)
    : selection(std::move(selected)), library(selection.path),
      descriptor(checked_descriptor(library, selection)), failure_(std::move(failure)),
      host_{
          SGLANG_PLUGIN_ABI_V1, sizeof(SglangHostV1), this,
          resolve_dependency,   track_cleanup,        report_fatal,
      } {
    capabilities.reserve(descriptor.capability_count);
    for (std::size_t i = 0; i < descriptor.capability_count; ++i) {
        const auto& spec = descriptor.capabilities[i];
        const auto version = spec.version == nullptr ? std::nullopt : SemVer::parse(spec.version);
        if (!valid_name(spec.name) || !version ||
            std::ranges::find(capabilities, std::string_view(spec.name), &CapabilityInfo::name) !=
                capabilities.end()) {
            throw std::runtime_error("Invalid or duplicate capability in " + selection.name);
        }
        capabilities.push_back({spec.name, *version});
    }
    exports.resize(capabilities.size());
}

Package::~Package() = default;

void Package::validate_arguments(const SglangPluginArgsV1& arguments) const {
    constexpr auto size =
        offsetof(SglangPluginV1, validate_args) + sizeof(SglangPluginV1::validate_args);
    if (descriptor.struct_size < size || descriptor.validate_args == nullptr)
        return;
    SglangErrorV1 error{};
    if (descriptor.validate_args(&arguments, &error) != 0)
        throw callback_error(*this, "validate_args", error);
}

bool Package::needs_stop() const noexcept {
    return started_ || instance_ != nullptr || !cleanups_.empty();
}

void Package::start(const BindingList& bindings, const SglangPluginArgsV1& arguments) {
    starting_bindings_ = &bindings;
    SglangErrorV1 error{};
    int status = 0;
    try {
        status = descriptor.start(&host_, &arguments, &instance_, &error);
    } catch (...) {
        starting_bindings_ = nullptr;
        throw;
    }
    starting_bindings_ = nullptr;
    if (status != 0)
        throw callback_error(*this, "start", error);
    started_ = true;
    for (std::size_t i = 0; i < capabilities.size(); ++i) {
        SglangCapabilityV1 capability{};
        error = {};
        if (descriptor.get_capability(instance_, descriptor.capabilities[i].name, &capability,
                                      &error) != 0 ||
            capability.api == nullptr) {
            throw callback_error(*this, "get_capability", error);
        }
        exports[i] = capability;
    }
}

void Package::stop() {
    if (started_ || instance_ != nullptr) {
        SglangErrorV1 error{};
        if (descriptor.stop(instance_, &error) != 0)
            throw callback_error(*this, "stop", error);
        instance_ = nullptr;
        started_ = false;
        std::ranges::fill(exports, SglangCapabilityV1{});
    }
    while (!cleanups_.empty()) {
        const auto& cleanup = cleanups_.back();
        SglangErrorV1 error{};
        if (cleanup.callback(cleanup.context, &error) != 0) {
            throw callback_error(*this, "cleanup", error);
        }
        cleanups_.pop_back();
    }
}

int Package::resolve_dependency(void* context, const char* name, SglangCapabilityV1* result,
                                SglangErrorV1* error) noexcept {
    const auto& package = *static_cast<Package*>(context);
    if (package.starting_bindings_ == nullptr || name == nullptr || result == nullptr) {
        return fail(error, "resolve requires a declared dependency during start");
    }
    for (const auto& provider : *package.starting_bindings_) {
        const auto index = provider.capability_index;
        if (provider.package->capabilities[index].name == name) {
            *result = provider.package->exports[index];
            return 0;
        }
    }
    return fail(error, "Capability is not a declared dependency");
}

int Package::track_cleanup(void* context, SglangCleanupV1 callback, void* callback_context,
                           SglangErrorV1* error) noexcept {
    auto& package = *static_cast<Package*>(context);
    if (package.starting_bindings_ == nullptr || callback == nullptr) {
        return fail(error, "track_cleanup requires a callback during start");
    }
    try {
        package.cleanups_.push_back({callback, callback_context});
        return 0;
    } catch (...) {
        return fail(error, "Could not register cleanup callback");
    }
}

void Package::report_fatal(void* context, const char* message) noexcept {
    static_cast<Package*>(context)->failure_->report(message);
}

}
