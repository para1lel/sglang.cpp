#include "sglang/testing/cuda_execution_fixture.h"

#include "sglang/model_qwen_decoder/testing/fixtures/native_provider.h"
#include "sglang/runtime/backend/cuda_resources.h"

#include <dlfcn.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace sglang::testing {
namespace {

struct CloseLibrary {
    void operator()(void* handle) const noexcept {
        dlclose(handle);
    }
};

using Library = std::unique_ptr<void, CloseLibrary>;

Library open_library(const char* environment) {
    const char* path = std::getenv(environment);
    if (path == nullptr || *path == '\0') {
        throw std::runtime_error(std::string("Set ") + environment + " to the provider library");
    }
    const auto library_path = std::filesystem::canonical(path);
    Library library(dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL));
    if (!library) {
        throw std::runtime_error(dlerror());
    }
    return library;
}

const SglangPluginV1* load_plugin(const Library& library) {
    const auto entry =
        reinterpret_cast<SglangPluginEntryV1>(dlsym(library.get(), "sglang_plugin_v1"));
    if (entry == nullptr) {
        throw std::runtime_error(dlerror());
    }
    return entry();
}

const SglangPluginV1& validate(const SglangPluginV1* plugin) {
    if (plugin == nullptr || plugin->abi_version != SGLANG_PLUGIN_ABI_V1 ||
        plugin->struct_size < sizeof(SglangPluginV1) || plugin->start == nullptr ||
        plugin->stop == nullptr || plugin->get_capability == nullptr) {
        throw std::runtime_error("Invalid native test provider descriptor");
    }
    return *plugin;
}

void stop_provider(const SglangPluginV1& plugin, void* instance) noexcept {
    SglangErrorV1 error{};
    if (plugin.stop(instance, &error) != 0) {
        std::cerr << "Stop " << plugin.name << ": " << error.message << '\n';
        std::terminate();
    }
}

}

NativeProvider::NativeProvider(NativeProviderSelection selection) {
    const bool dynamic = selection.plugin == nullptr;
    auto library = dynamic ? open_library(selection.library_environment) : Library{};
    plugin_ = &validate(dynamic ? load_plugin(library) : selection.plugin);
    const SglangPluginArgsV1 args{};
    SglangErrorV1 error{};
    if (plugin_->start(selection.host, &args, &instance_, &error) != 0) {
        throw std::runtime_error(error.message);
    }
    if (plugin_->get_capability(instance_, selection.capability, &capability_, &error) != 0 ||
        capability_.api == nullptr) {
        stop_provider(*plugin_, instance_);
        throw std::runtime_error(std::string("Resolve ") + selection.capability + ": " +
                                 error.message);
    }
    library_ = library.release();
}
NativeProvider::~NativeProvider() {
    stop_provider(*plugin_, instance_);
    if (library_ != nullptr) {
        dlclose(library_);
    }
}

SglangCapabilityV1 NativeProvider::binding() const {
    return capability_;
}

struct CudaExecutionFixture::State {
    explicit State(const SglangPluginV1* plugin)
        : provider({SGLANG_CUDA_EXECUTION_CAPABILITY, "SGLANG_TEST_EXECUTION_CUDA_PLUGIN", plugin}),
          scope(provider.binding()) {
    }

    NativeProvider provider;
    decoder::CudaExecutionScope scope;
};

CudaExecutionFixture::CudaExecutionFixture() : state_(std::make_unique<State>(nullptr)) {
}

CudaExecutionFixture::CudaExecutionFixture(const SglangPluginV1& plugin)
    : state_(std::make_unique<State>(&plugin)) {
}

CudaExecutionFixture::~CudaExecutionFixture() = default;

}
