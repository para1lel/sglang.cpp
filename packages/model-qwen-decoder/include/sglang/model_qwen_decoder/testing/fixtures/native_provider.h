#pragma once

#include "sglang/core/plugin_api.h"

namespace sglang::testing {

struct NativeProviderSelection {
    const char* capability = nullptr;
    const char* library_environment = nullptr;
    const SglangPluginV1* plugin = nullptr;
    const SglangHostV1* host = nullptr;
};

class NativeProvider {
  public:
    explicit NativeProvider(NativeProviderSelection selection);
    ~NativeProvider();
    NativeProvider(const NativeProvider&) = delete;
    NativeProvider& operator=(const NativeProvider&) = delete;
    NativeProvider(NativeProvider&&) = delete;
    NativeProvider& operator=(NativeProvider&&) = delete;
    SglangCapabilityV1 binding() const;

  private:
    void* library_ = nullptr;
    const SglangPluginV1* plugin_ = nullptr;
    void* instance_ = nullptr;
    SglangCapabilityV1 capability_{};
};

}
