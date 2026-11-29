#include "model_runtime.h"

#include "../../apps/launch.h"
#include "sglang/ops/sm100.h"
#include "sglang/ops/sm100_client.h"
#include "sglang/parallel/api.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/cache/sequence_cache_binding.h"
#include "sglang/runtime/server/cache_identity.h"

#include <chrono>
#include <cstring>

namespace sglang::model_qwen {
namespace {

SglangCapabilityV1 require(const SglangHostV1& host, const char* name) {
    SglangCapabilityV1 capability{};
    SglangErrorV1 error{};
    if (host.resolve(host.context, name, &capability, &error) != SGLANG_RESOLVE_FOUND ||
        capability.api == nullptr) {
        throw std::runtime_error(error.message[0] == '\0' ? name : error.message);
    }
    return capability;
}

int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
          SglangErrorV1* error) {
    try {
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        const auto start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
        const Providers providers{
            require(*host, SGLANG_CUDA_EXECUTION_CAPABILITY),
            require(*host, SGLANG_PARALLEL_CAPABILITY),
            require(*host, SGLANG_SEQUENCE_CACHE_CAPABILITY),
            require(*host, SGLANG_OPS_SM100_CAPABILITY),
        };
        if (!ops_sm100::bind(providers.operators)) {
            throw std::runtime_error("Invalid SM100 operator capability");
        }
        const auto unbind = [](auto, auto) {
            ops_sm100::unbind();
            return 0;
        };
        if (host->track_cleanup(host->context, unbind, nullptr, error) != 0) {
            ops_sm100::unbind();
            return SGLANG_MODEL_ERROR;
        }
        auto state = std::make_unique<Runtime>(parse_runtime_settings(*args), providers);
        state->startup_monotonic_ns = static_cast<uint64_t>(start_ns);
        auto* loaded = state.get();
        *instance = state.release();
        loaded->load();
        return 0;
    } catch (...) {
        return runtime_exception(error);
    }
}

int stop(void* instance, SglangErrorV1* error) {
    try {
        auto* state = static_cast<Runtime*>(instance);
        if (state != nullptr) {
            const decoder::CudaExecutionScope execution(state->providers.execution);
            if (state->decoder) {
                state->decoder->quiesce();
            }
            delete state;
        }
        return 0;
    } catch (...) {
        return runtime_exception(error);
    }
}

int capability(void* instance, const char* name, SglangCapabilityV1* result, SglangErrorV1* error) {
    auto& state = *static_cast<Runtime*>(instance);
    if (std::strcmp(name, SGLANG_MODEL_CAPABILITY) == 0) {
        *result = {&model_api(), state.serving.get()};
        return 0;
    }
    if (std::strcmp(name, SGLANG_MODEL_BATCH_CAPABILITY) == 0) {
        *result = {&batch_api(), &state};
        return 0;
    }
    return status(error, SGLANG_MODEL_INVALID, "Unknown model capability");
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_MODEL_CAPABILITY, SGLANG_MODEL_VERSION},
    {SGLANG_MODEL_BATCH_CAPABILITY, SGLANG_MODEL_BATCH_VERSION},
};

constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_CUDA_EXECUTION_CAPABILITY, "^1.0.0"},
    {SGLANG_PARALLEL_CAPABILITY, "^1.0.0"},
    {SGLANG_SEQUENCE_CACHE_CAPABILITY, "^1.0.0"},
    {SGLANG_OPS_SM100_CAPABILITY, "^1.0.0"},
};

const SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "model-qwen",
    "1.0.0",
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

Runtime::Runtime(RuntimeSettings settings, Providers capabilities)
    : config(std::move(settings)), providers(capabilities),
      operator_identity(
          static_cast<const SglangOpsSm100V1*>(providers.operators.api)->numerical_semantics) {
}

void Runtime::load() {
    const decoder::CudaExecutionScope execution(providers.execution);
    const decoder::SequenceCacheScope cache(providers.cache);
    if (!config.help) {
        decoder = std::make_unique<Decoder>(
            config.serving.checkpoint, config.device, config.mtp_steps != 0, config.ranks,
            DecoderMemoryOptions{config.utilization, providers.parallel});
        config.serving.accelerator = decoder->accelerator_name();
        print_tp_receipt(*decoder);
    }
    serving = create_model(config.serving, {this, encode_media, run_generate});
}

const std::string& Runtime::cache_identity() {
    std::call_once(cache_identified, [&] {
        checkpoint_identity = server::cache_identity(config.serving.checkpoint);
    });
    return checkpoint_identity;
}

int runtime_exception(SglangErrorV1* error) noexcept {
    try {
        throw;
    } catch (const DecoderCapacityError& failure) {
        const int code = failure.retryable() ? SGLANG_MODEL_RETRY : SGLANG_MODEL_CAPACITY;
        return status(error, code, failure.what());
    } catch (const DecoderConstraintError& failure) {
        return status(error, SGLANG_MODEL_CONSTRAINT_FAILED, failure.what());
    } catch (const DecoderSamplingError& failure) {
        return status(error, SGLANG_MODEL_SAMPLING_FAILED, failure.what());
    } catch (...) {
        return current_exception(error);
    }
}

}

extern "C" [[gnu::visibility("default")]] const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::model_qwen::plugin;
}
