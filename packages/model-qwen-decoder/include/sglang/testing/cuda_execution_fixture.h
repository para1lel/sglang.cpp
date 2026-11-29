#pragma once

#include "sglang/core/plugin_api.h"

#include <memory>

namespace sglang::testing {

class CudaExecutionFixture {
  public:
    CudaExecutionFixture();
    explicit CudaExecutionFixture(const SglangPluginV1& plugin);
    ~CudaExecutionFixture();
    CudaExecutionFixture(const CudaExecutionFixture&) = delete;
    CudaExecutionFixture& operator=(const CudaExecutionFixture&) = delete;
    CudaExecutionFixture(CudaExecutionFixture&&) = delete;
    CudaExecutionFixture& operator=(CudaExecutionFixture&&) = delete;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

}
