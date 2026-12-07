#include "sglang/model_qwen/detail/plugin/model_runtime.h"

#include "sglang/execution/cuda_api.h"
#include "sglang/model_qwen_decoder/detail/plugin/model_runtime.h"
#include "sglang/parallel/api.h"
#include "sglang/sequence_cache_api.h"

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace sglang::model_qwen {
namespace {

struct ModelPluginState {
    SglangCapabilityV1 batch{};
    std::unique_ptr<State> serving;
};

SglangCapabilityV1 require(const SglangHostV1& host, const char* name) {
    SglangCapabilityV1 capability{};
    SglangErrorV1 error{};
    if (host.resolve(host.context, name, &capability, &error) != SGLANG_RESOLVE_FOUND ||
        capability.api == nullptr) {
        throw std::runtime_error(error.message);
    }
    return capability;
}

int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
          SglangErrorV1* error) {
    try {
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        const auto start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
        auto config = parse_runtime_settings(*args);
        const Providers providers{
            require(*host, SGLANG_CUDA_EXECUTION_CAPABILITY),
            require(*host, SGLANG_PARALLEL_CAPABILITY),
            require(*host, SGLANG_SEQUENCE_CACHE_CAPABILITY),
        };
        auto* state = new ModelPluginState{{}, {}};
        *instance = state;
        SglangStringV1 accelerator{};
        const int result = create_decoder_runtime(
            DecoderRuntimeSettings{
                config.serving.checkpoint,
                state,
                config.device,
                config.ranks,
                config.mtp_steps,
                config.help,
                config.utilization,
            },
            providers, static_cast<uint64_t>(start_ns), &state->batch, &accelerator, error);
        if (result != SGLANG_MODEL_OK) {
            return result;
        }
        if (accelerator.size != 0) {
            config.serving.accelerator = view(accelerator);
        }
        state->serving = create_model(std::move(config.serving), {
                                                                     state->batch.context,
                                                                     encode_media,
                                                                     nullptr,
                                                                     state,
                                                                 });
        return SGLANG_MODEL_OK;
    } catch (...) {
        return current_exception(error);
    }
}

int stop(void* instance, SglangErrorV1* error) {
    const std::unique_ptr<ModelPluginState> state(static_cast<ModelPluginState*>(instance));
    if (state != nullptr && state->batch.context != nullptr) {
        const auto result = destroy_decoder_runtime(state->batch.context, error);
        if (result != SGLANG_MODEL_OK) {
            return result;
        }
    }
    return SGLANG_MODEL_OK;
}

int capability(void* instance, const char* name, SglangCapabilityV1* result, SglangErrorV1* error) {
    if (std::strcmp(name, SGLANG_MODEL_CAPABILITY) == 0) {
        *result = {&model_api(), static_cast<ModelPluginState*>(instance)->serving.get()};
        return 0;
    }
    if (std::strcmp(name, SGLANG_MODEL_BATCH_CAPABILITY) == 0) {
        *result = static_cast<ModelPluginState*>(instance)->batch;
        return 0;
    }
    return status(error, SGLANG_MODEL_INVALID, "Unknown model capability");
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_MODEL_CAPABILITY, SGLANG_MODEL_VERSION},
    {SGLANG_MODEL_BATCH_CAPABILITY, SGLANG_MODEL_BATCH_VERSION},
};

constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_CUDA_EXECUTION_CAPABILITY, "^2.0.0"},
    {SGLANG_PARALLEL_CAPABILITY, "^1.0.0"},
    {SGLANG_SEQUENCE_CACHE_CAPABILITY, "^2.0.0"},
};

const SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "model-qwen",
    SGLANG_MODEL_BATCH_VERSION,
    capabilities,
    std::size(capabilities),
    dependencies,
    std::size(dependencies),
    start,
    stop,
    capability,
    nullptr,
    nullptr,
};
}
}

extern "C" [[gnu::visibility("default")]] const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::model_qwen::plugin;
}
