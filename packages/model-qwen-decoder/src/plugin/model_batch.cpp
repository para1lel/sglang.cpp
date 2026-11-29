#include "sglang/model_qwen_decoder/detail/plugin/model_batch.h"

#include "sglang/model_qwen_decoder/detail/plugin/decoded_media.h"
#include "sglang/decoder_media.h"

#include <span>

namespace {

sglang::DecoderBatchOptions batch_options(const SglangModelBatchOptionsV1& options) {
    return {
        .cuda_graphs = options.cuda_graphs != 0,
        .max_lanes = options.max_lanes,
        .max_num_batched_tokens = options.max_num_batched_tokens,
        .tp_verification_graphs = options.tp_verification_graphs != 0,
        .resident_prefix_cache = options.resident_prefix_cache != 0,
        .prefix_gqa_pages = options.prefix_gqa_pages,
        .prefix_gdn_slots = options.prefix_gdn_slots,
        .scheduler_priority = true,
    };
}

}

SglangModelBatchSessionV1::SglangModelBatchSessionV1(sglang::model_qwen::Runtime& runtime,
                                                     const SglangModelBatchOptionsV1& options)
    : owner(runtime), batch(*owner.decoder, batch_options(options)), lanes(options.max_lanes) {
}

namespace sglang::model_qwen {
namespace {

int create(void* context, const SglangModelBatchOptionsV1* options,
           SglangModelBatchSessionV1** result, SglangErrorV1* error) {
    try {
        auto& model = *static_cast<Runtime*>(context);
        if (!model.decoder) {
            throw std::logic_error("Model decoder is unavailable");
        }
        const decoder::CudaExecutionScope execution(model.providers.execution);
        std::string semantics;
        if (options->resident_prefix_cache != 0) {
            semantics = model.cache_identity();
            semantics.push_back('\n');
            semantics.append(model.operator_identity);
        }
        const decoder::SequenceCacheScope cache(model.providers.cache, semantics);
        *result = new SglangModelBatchSessionV1(model, *options);
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

void release(SglangModelBatchSessionV1* session) {
    if (session != nullptr) {
        const decoder::CudaExecutionScope execution(session->owner.providers.execution);
        const std::unique_ptr<SglangModelBatchSessionV1> owned(session);
    }
}

int admit(SglangModelBatchSessionV1* session, int32_t slot, const SglangModelRequestV1* request,
          int32_t* cached, SglangErrorV1* error) {
    if ((request->media != nullptr || request->options.constraint != nullptr) &&
        request->model_instance != session->owner.config.model_identity) {
        return status(error, SGLANG_MODEL_INVALID, "Model request belongs to another instance");
    }
    try {
        const decoder::CudaExecutionScope execution(session->owner.providers.execution);
        const decoder::SequenceCacheScope cache(session->owner.providers.cache);
        const auto options = request_options(*request, session->owner.providers.cache);
        const std::span prompt(request->prompt.data, request->prompt.size);
        std::vector<int> tokens(prompt.begin(), prompt.end());
        *cached = request->media != nullptr
                      ? session->batch.admit_multimodal(
                            slot, std::move(tokens), options,
                            reinterpret_cast<const DecodedMedia*>(request->media)->items)
                      : session->batch.admit(slot, std::move(tokens), options);
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

int cancel(SglangModelBatchSessionV1* session, int32_t slot, SglangErrorV1* error) {
    try {
        const decoder::CudaExecutionScope execution(session->owner.providers.execution);
        session->batch.cancel(slot);
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

int poll_prefix(SglangModelBatchSessionV1* session, int32_t slot, SglangModelPrefixUpdateV1* update,
                SglangErrorV1* error) {
    try {
        const decoder::CudaExecutionScope execution(session->owner.providers.execution);
        const auto result = session->batch.poll_prefix(slot);
        *update = {static_cast<int32_t>(result.pending), result.restored.value_or(-1)};
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

int prefix_restore_waiting(const SglangModelBatchSessionV1* session, int32_t slot) {
    return static_cast<int>(0 <= slot && slot < session->lanes &&
                            session->batch.prefix_restore_waiting(slot));
}

int request_device_allocation_bytes(const SglangModelBatchSessionV1* session, size_t* bytes_out,
                                    SglangErrorV1* error) {
    try {
        *bytes_out = session->batch.request_device_allocation_bytes();
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

int release_retired_allocations(SglangModelBatchSessionV1* session, SglangErrorV1* error) {
    try {
        const decoder::CudaExecutionScope execution(session->owner.providers.execution);
        session->batch.release_retired_allocations();
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

int prefix_backup_pending(const SglangModelBatchSessionV1* session) {
    return static_cast<int>(session->batch.prefix_backup_pending());
}

int reset_prefix_cache(SglangModelBatchSessionV1* session, SglangErrorV1* error) {
    try {
        const decoder::CudaExecutionScope execution(session->owner.providers.execution);
        session->batch.reset_prefix_cache();
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

int available(const SglangModelBatchSessionV1* session) {
    return static_cast<int>(session->batch.available());
}

}

const SglangModelBatchV1& batch_api() noexcept {
    static constexpr SglangModelBatchV1 api{
        .struct_size = sizeof(SglangModelBatchV1),
        .backend = backend,
        .cache_keys = cache_keys,
        .device = device,
        .cache_identity = cache_identity,
        .ar_counters = ar_counters,
        .session_create = create,
        .session_release = release,
        .admit = admit,
        .cancel = cancel,
        .poll_prefix = poll_prefix,
        .prefix_restore_waiting = prefix_restore_waiting,
        .advance = advance,
        .request_device_allocation_bytes = request_device_allocation_bytes,
        .release_retired_allocations = release_retired_allocations,
        .prefix_cache_stats = prefix_cache_stats,
        .prefix_backup_pending = prefix_backup_pending,
        .reset_prefix_cache = reset_prefix_cache,
        .available = available,
        .instance_identity = [](const void* instance) -> const void* {
            return static_cast<const Runtime*>(instance)->config.model_identity;
        },
    };
    return api;
}

}
