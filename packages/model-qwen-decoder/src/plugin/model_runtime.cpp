#include "sglang/model_qwen_decoder/detail/plugin/model_runtime.h"

#include "sglang/model_qwen_decoder/detail/launch.h"
#include "sglang/parallel/api.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/cache/sequence_cache_binding.h"
#include "sglang/runtime/server/cache_identity.h"

#include <utility>

namespace sglang::model_qwen {

Runtime::Runtime(DecoderRuntimeSettings settings, Providers bindings, uint64_t startup_ns)
    : config(std::move(settings)), providers(bindings), startup_monotonic_ns(startup_ns),
      operator_identity("sglang.ops.cuda.sm100.numerical.v1") {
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

int create_decoder_runtime(DecoderRuntimeSettings settings, Providers providers,
                           uint64_t startup_ns, SglangCapabilityV1* batch,
                           SglangStringV1* accelerator, SglangErrorV1* error) {
    try {
        auto runtime = std::make_unique<Runtime>(std::move(settings), providers, startup_ns);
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

int destroy_decoder_runtime(void* context, SglangErrorV1* error) {
    try {
        auto* runtime = static_cast<Runtime*>(context);
        const decoder::CudaExecutionScope execution(runtime->providers.execution);
        if (runtime->decoder) {
            runtime->decoder->quiesce();
        }
        runtime->vision.close();
        delete runtime;
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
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
