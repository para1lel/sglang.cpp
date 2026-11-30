#include "sglang/model_qwen_decoder/detail/plugin/model_runtime.h"

#include "sglang/model_qwen_decoder/detail/launch.h"
#include "sglang/decoder_sampling.h"
#include "sglang/ops/sm100.h"
#include "sglang/ops/sm100_client.h"
#include "sglang/parallel/api.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/cache/sequence_cache_binding.h"
#include "sglang/runtime/server/cache_identity.h"

#include <cstring>
#include <utility>

namespace sglang::model_qwen {
namespace {

SglangCapabilityV1 require(const SglangHostV1& host, const char* name) {
    SglangCapabilityV1 capability{};
    SglangErrorV1 error{};
    if (host.resolve(host.context, name, &capability, &error) != SGLANG_RESOLVE_FOUND ||
        capability.api == nullptr) {
        throw std::runtime_error(error.message);
    }
    return capability;
}

constexpr auto unbind = [](void*, SglangErrorV1*) {
    decoder::unbind_sampling();
    ops_sm100::unbind();
    return 0;
};

int start(const SglangHostV1* host, [[maybe_unused]] const SglangPluginArgsV1* args,
          void** instance, SglangErrorV1* error) {
    try {
        auto providers = std::make_unique<Providers>(Providers{
            require(*host, SGLANG_CUDA_EXECUTION_CAPABILITY),
            require(*host, SGLANG_PARALLEL_CAPABILITY),
            require(*host, SGLANG_SEQUENCE_CACHE_CAPABILITY),
            require(*host, SGLANG_OPS_SM100_CAPABILITY),
            require(*host, SGLANG_QWEN_VISION_CAPABILITY),
        });
        const auto* vision = static_cast<const SglangQwenVisionV1*>(providers->vision.api);
        if (vision->struct_size < sizeof(*vision) || vision->create == nullptr ||
            vision->destroy == nullptr || vision->feature_rows == nullptr ||
            vision->encode == nullptr) {
            throw std::runtime_error("Incompatible Qwen vision provider");
        }
        const auto sampling = require(*host, SGLANG_QWEN_SAMPLING_CAPABILITY);
        if (!decoder::bind_sampling(sampling)) {
            throw std::runtime_error("Incompatible Qwen sampling provider");
        }
        if (!ops_sm100::bind(providers->operators)) {
            decoder::unbind_sampling();
            throw std::runtime_error("Incompatible SM100 operator provider");
        }
        if (host->track_cleanup(host->context, unbind, nullptr, error) != 0) {
            unbind(nullptr, nullptr);
            return SGLANG_MODEL_ERROR;
        }
        *instance = providers.release();
        return 0;
    } catch (...) {
        return runtime_exception(error);
    }
}

constexpr auto stop = [](void* instance, SglangErrorV1*) {
    const std::unique_ptr<Providers> providers(static_cast<Providers*>(instance));
    return 0;
};

int create(const void* context, const SglangQwenDecoderConfigV1* args, SglangCapabilityV1* batch,
           SglangStringV1* accelerator, SglangErrorV1* error) {
    try {
        auto runtime = std::make_unique<Runtime>(
            RuntimeSettings{
                std::string(view(args->checkpoint)),
                args->model_identity,
                args->device,
                args->ranks,
                args->mtp_steps,
                args->help != 0,
                args->utilization,
            },
            *static_cast<const Providers*>(context), args->startup_monotonic_ns);
        auto* loaded = runtime.get();
        *batch = {&batch_api(), runtime.release()};
        loaded->load();
        *accelerator =
            loaded->decoder ? bytes(loaded->decoder->accelerator_name()) : SglangStringV1{};
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

int destroy(void* context, SglangErrorV1* error) {
    try {
        auto* runtime = static_cast<Runtime*>(context);
        const decoder::CudaExecutionScope execution(runtime->providers.execution);
        if (runtime->decoder) {
            runtime->decoder->quiesce();
        }
        const int result = runtime->vision.close(error);
        if (result != SGLANG_MODEL_OK) {
            return result;
        }
        delete runtime;
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

const SglangQwenDecoderV1 api{sizeof(api), create, destroy, encode_media, run_generate};

int capability(void* instance, const char* name, SglangCapabilityV1* result, SglangErrorV1* error) {
    if (std::strcmp(name, SGLANG_QWEN_DECODER_CAPABILITY) == 0) {
        *result = {&api, instance};
        return 0;
    }
    return status(error, SGLANG_MODEL_INVALID, "Unknown Qwen decoder capability");
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_QWEN_DECODER_CAPABILITY, SGLANG_QWEN_DECODER_VERSION},
};

constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_CUDA_EXECUTION_CAPABILITY, "^2.0.0"}, {SGLANG_PARALLEL_CAPABILITY, "^1.0.0"},
    {SGLANG_SEQUENCE_CACHE_CAPABILITY, "^2.0.0"}, {SGLANG_QWEN_VISION_CAPABILITY, "^1.0.0"},
    {SGLANG_QWEN_SAMPLING_CAPABILITY, "^1.0.0"},  {SGLANG_OPS_SM100_CAPABILITY, "^1.0.0"},
};

const SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "model-qwen-decoder",
    SGLANG_QWEN_DECODER_VERSION,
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

Runtime::Runtime(RuntimeSettings settings, const Providers& bindings, uint64_t startup_ns)
    : config(std::move(settings)), providers(bindings), startup_monotonic_ns(startup_ns),
      operator_identity(
          static_cast<const SglangOpsSm100V1*>(bindings.operators.api)->numerical_semantics),
      vision(bindings.vision) {
}

void Runtime::load() {
    const decoder::CudaExecutionScope execution(providers.execution);
    const decoder::SequenceCacheScope cache(providers.cache);
    if (!config.help) {
        decoder = std::make_unique<Decoder>(
            config.checkpoint, config.device, config.mtp_steps != 0, config.ranks,
            DecoderMemoryOptions{config.utilization, providers.parallel});
        print_tp_receipt(*decoder);
    }
}

const std::string& Runtime::cache_identity() {
    std::call_once(cache_identified,
                   [&] { checkpoint_identity = server::cache_identity(config.checkpoint); });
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
    } catch (const std::length_error& failure) {
        return status(error, SGLANG_MODEL_LENGTH, failure.what());
    } catch (const std::invalid_argument& failure) {
        return status(error, SGLANG_MODEL_INVALID, failure.what());
    } catch (const std::exception& failure) {
        return status(error, SGLANG_MODEL_ERROR, failure.what());
    } catch (...) {
        return status(error, SGLANG_MODEL_ERROR, "Unknown model error");
    }
}

}

extern "C" [[gnu::visibility("default")]] const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::model_qwen::plugin;
}
