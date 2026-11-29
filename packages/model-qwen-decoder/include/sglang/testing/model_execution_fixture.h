#pragma once

#include "sglang/core/plugin_api.h"

#include <memory>

namespace sglang::testing {

struct ModelExecutionPlugins {
    const SglangPluginV1* cuda = nullptr;
    const SglangPluginV1* ops = nullptr;
    const SglangPluginV1* parallel = nullptr;
};

class ModelExecutionFixture {
  public:
    ModelExecutionFixture();
    explicit ModelExecutionFixture(ModelExecutionPlugins plugins);
    ~ModelExecutionFixture();
    ModelExecutionFixture(const ModelExecutionFixture&) = delete;
    ModelExecutionFixture& operator=(const ModelExecutionFixture&) = delete;
    ModelExecutionFixture(ModelExecutionFixture&&) = delete;
    ModelExecutionFixture& operator=(ModelExecutionFixture&&) = delete;
    SglangCapabilityV1 parallel() const;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

}
