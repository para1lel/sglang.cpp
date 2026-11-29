#include "sglang/testing/model_execution_fixture.h"

#include "sglang/model_qwen_decoder/testing/fixtures/native_provider.h"
#include "sglang/decoder_sampling.h"
#include "sglang/ops/sm100.h"
#include "sglang/ops/sm100_attention.h"
#include "sglang/ops/sm100_client.h"
#include "sglang/parallel/api.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/cache/sequence_cache_binding.h"
#include "sglang/sequence_cache_api.h"
#include "sglang/service_control.h"
#include "sglang/telemetry.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>

namespace sglang::testing {
namespace {

class OpsScope {
  public:
    explicit OpsScope(const SglangCapabilityV1& binding) {
        if (!ops_sm100::bind(binding)) {
            throw std::runtime_error("Bind SM100 test operator provider");
        }
    }

    ~OpsScope() {
        ops_sm100::unbind();
    }
    OpsScope(const OpsScope&) = delete;
    OpsScope& operator=(const OpsScope&) = delete;
    OpsScope(OpsScope&&) = delete;
    OpsScope& operator=(OpsScope&&) = delete;
};

class SamplingScope {
  public:
    explicit SamplingScope(const SglangCapabilityV1& binding) {
        if (!decoder::bind_sampling(binding)) {
            throw std::runtime_error("Bind Qwen sampling test provider");
        }
    }

    ~SamplingScope() {
        decoder::unbind_sampling();
    }
    SamplingScope(const SamplingScope&) = delete;
    SamplingScope& operator=(const SamplingScope&) = delete;
    SamplingScope(SamplingScope&&) = delete;
    SamplingScope& operator=(SamplingScope&&) = delete;
};

constexpr const char* parallel_environment = "SGLANG_TEST_PARALLEL_PLUGIN";

struct Dependency {
    std::string_view capability;
    SglangCapabilityV1 binding;
};

class DependencyHost {
  public:
    explicit DependencyHost(std::span<const Dependency> dependencies)
        : dependencies_(dependencies),
          host_{SGLANG_PLUGIN_ABI_V1, sizeof(SglangHostV1), this, resolve, nullptr, nullptr} {
    }

    const SglangHostV1* get() const {
        return &host_;
    }

  private:
    static int resolve(void* context, const char* name, SglangCapabilityV1* result,
                       SglangErrorV1* error) {
        const auto& host = *static_cast<const DependencyHost*>(context);
        for (const auto& dependency : host.dependencies_) {
            if (name == dependency.capability) {
                *result = dependency.binding;
                return SGLANG_RESOLVE_FOUND;
            }
        }
        if (error != nullptr) {
            constexpr char message[] = "Missing native provider dependency";
            std::ranges::copy(message, error->message);
        }
        return SGLANG_RESOLVE_NOT_FOUND;
    }

    std::span<const Dependency> dependencies_;
    SglangHostV1 host_;
};

struct ParallelScope {
    ParallelScope(const SglangCapabilityV1& cuda, const SglangPluginV1* plugin)
        : telemetry({SGLANG_TELEMETRY_CAPABILITY, "SGLANG_TEST_TELEMETRY_PLUGIN"}),
          service_dependencies{{{SGLANG_TELEMETRY_CAPABILITY, telemetry.binding()}}},
          service_host(service_dependencies), service({
                                                  SGLANG_SERVICE_CONTROL_CAPABILITY,
                                                  "SGLANG_TEST_SERVICE_CONTROL_PLUGIN",
                                                  nullptr,
                                                  service_host.get(),
                                              }),
          parallel_dependencies{
              Dependency{SGLANG_SERVICE_CONTROL_CAPABILITY, service.binding()},
              Dependency{SGLANG_CUDA_EXECUTION_CAPABILITY, cuda},
          },
          parallel_host(parallel_dependencies),
          parallel(
              {SGLANG_PARALLEL_CAPABILITY, parallel_environment, plugin, parallel_host.get()}) {
    }

    NativeProvider telemetry;
    std::array<Dependency, 1> service_dependencies;
    DependencyHost service_host;
    NativeProvider service;
    std::array<Dependency, 2> parallel_dependencies;
    DependencyHost parallel_host;
    NativeProvider parallel;
};

}

struct ModelExecutionFixture::State {
    explicit State(ModelExecutionPlugins plugins)
        : cuda({
              SGLANG_CUDA_EXECUTION_CAPABILITY,
              "SGLANG_TEST_EXECUTION_CUDA_PLUGIN",
              plugins.cuda,
          }),
          cuda_scope(cuda.binding()), attention({
                                          SGLANG_OPS_SM100_ATTENTION_CAPABILITY,
                                          "SGLANG_TEST_OPS_SM100_ATTENTION_PLUGIN",
                                      }),
          ops_dependencies{{{SGLANG_OPS_SM100_ATTENTION_CAPABILITY, attention.binding()}}},
          ops_host(ops_dependencies), ops({
                                          SGLANG_OPS_SM100_CAPABILITY,
                                          "SGLANG_TEST_OPS_SM100_PLUGIN",
                                          plugins.ops,
                                          ops_host.get(),
                                      }),
          ops_scope(ops.binding()),
          sampling({SGLANG_QWEN_SAMPLING_CAPABILITY, "SGLANG_TEST_QWEN_SAMPLING_PLUGIN"}),
          sampling_scope(sampling.binding()),
          cache({SGLANG_SEQUENCE_CACHE_CAPABILITY, "SGLANG_TEST_SEQUENCE_CACHE_PLUGIN"}),
          cache_scope(cache.binding()) {
        if (plugins.parallel != nullptr || std::getenv(parallel_environment) != nullptr) {
            parallel.emplace(cuda.binding(), plugins.parallel);
        }
    }

    NativeProvider cuda;
    decoder::CudaExecutionScope cuda_scope;
    NativeProvider attention;
    std::array<Dependency, 1> ops_dependencies;
    DependencyHost ops_host;
    NativeProvider ops;
    OpsScope ops_scope;
    NativeProvider sampling;
    SamplingScope sampling_scope;
    NativeProvider cache;
    decoder::SequenceCacheScope cache_scope;
    std::optional<ParallelScope> parallel;
};

ModelExecutionFixture::ModelExecutionFixture() : ModelExecutionFixture(ModelExecutionPlugins{}) {
}

ModelExecutionFixture::ModelExecutionFixture(ModelExecutionPlugins plugins)
    : state_(std::make_unique<State>(plugins)) {
}

ModelExecutionFixture::~ModelExecutionFixture() = default;

SglangCapabilityV1 ModelExecutionFixture::parallel() const {
    if (!state_->parallel) {
        throw std::runtime_error(
            "Set SGLANG_TEST_PARALLEL_PLUGIN to the parallel provider library");
    }
    return state_->parallel->parallel.binding();
}

}
