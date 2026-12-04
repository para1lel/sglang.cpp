#include "sglang/model_deepseek_v41/detail/session.h"

#include "sglang/model_deepseek_v41/device.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

struct SglangModelBatchSessionV1 {
    SglangModelBatchSessionV1(sglang::deepseek_v41::Runtime& owner,
                              const SglangModelDepOptionsV1& options)
        : runtime(owner), session(owner, options) {
    }

    sglang::deepseek_v41::Runtime& runtime;
    sglang::deepseek_v41::Session session;
};

namespace sglang::deepseek_v41 {
namespace {

int backend(void* const context, SglangModelBackendV1* output, SglangErrorV1* error) {
    const auto& runtime = *static_cast<Runtime*>(context);
    *output = {
        .device = runtime.devices.front(),
        .tp_size = 1,
        .dp_size = dep_ranks,
        .pp_size = 1,
        .gpu_memory_utilization = runtime.settings.utilization,
        .has_int8_draft_head = 0,
        .has_certified_vocab = 0,
        .tensor_core_prefill = 1,
        .grouped_target_attention = 1,
        .paired_prefill = 0,
        .paired_prefill_threshold = 0,
        .draft_online_attention = 0,
        .draft_wmma_seed_fc = 0,
        .draft_seed_min_prompt_tokens = 0,
        .draft_seed_min_rows = 0,
        .draft_seed_max_rows = 0,
        .startup_monotonic_ns = runtime.startup,
    };
    return set_model_error(error, SGLANG_MODEL_OK, {});
}

int device(void* const context, int32_t rank, SglangModelDeviceV1* output, SglangErrorV1* error) {
    try {
        if (rank < 0 || rank >= dep_ranks)
            throw std::invalid_argument("Invalid DeepSeek model device rank");
        auto& runtime = *static_cast<Runtime*>(context);
        const std::scoped_lock lock(runtime.session_mutex);
        const int ordinal = runtime.devices[rank];
        const DeviceGuard guard(ordinal);
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, ordinal), "Read DeepSeek CUDA properties");
        size_t free = 0;
        size_t capacity = 0;
        check_cuda(cudaMemGetInfo(&free, &capacity), "Read DeepSeek CUDA memory");
        const size_t budget = memory_budget(capacity, runtime.settings.utilization);
        const size_t used = capacity - free;
        const size_t cache = runtime.cache_bytes;
        const size_t available = budget - std::min(used, budget);
        *output = {ordinal, {}, capacity, budget, cache, available, 0};
        std::memcpy(output->uuid, properties.uuid.bytes, sizeof(output->uuid));
        return SGLANG_MODEL_OK;
    } catch (...) {
        return exception_status(error);
    }
}

int cache_identity(void* const context, SglangModelByteSinkV1 sink, void* output,
                   SglangErrorV1* error) {
    const auto& runtime = *static_cast<Runtime*>(context);
    return deliver(sink(output, bytes(runtime.checkpoint.identity())), error);
}

int create_planned(void* context, SglangModelDepOptionsV1* options,
                   SglangModelBatchSessionV1** output, SglangErrorV1* error) {
    *output = nullptr;
    try {
        auto& runtime = *static_cast<Runtime*>(context);
        const std::scoped_lock lock(runtime.session_mutex);
        auto session = std::make_unique<SglangModelBatchSessionV1>(runtime, *options);
        options->page_capacity = session->session.page_capacity();
        const auto bytes = size_t{SGLANG_MODEL_DEP_PAGE_BYTES} * options->page_capacity;
        runtime.workspace_reserved += session->session.reserved_workspace();
        runtime.cache_bytes += bytes;
        *output = session.release();
        return SGLANG_MODEL_OK;
    } catch (...) {
        return exception_status(error);
    }
}

int create(void* context, const SglangModelDepOptionsV1* options,
           SglangModelBatchSessionV1** output, SglangErrorV1* error) {
    if (options->page_capacity <= 0) {
        *output = nullptr;
        return set_model_error(error, SGLANG_MODEL_INVALID, "Expected a positive DEP page count");
    }
    auto planned = *options;
    return create_planned(context, &planned, output, error);
}

void release(SglangModelBatchSessionV1* const session) {
    if (session == nullptr)
        return;
    auto& runtime = session->runtime;
    const std::scoped_lock lock(runtime.session_mutex);
    const auto bytes = size_t{SGLANG_MODEL_DEP_PAGE_BYTES} * session->session.page_capacity();
    const auto workspace = session->session.reserved_workspace();
    const std::unique_ptr<SglangModelBatchSessionV1> owner(session);
    runtime.workspace_reserved -= workspace;
    runtime.cache_bytes -= bytes;
}

int admit(SglangModelBatchSessionV1* session, int32_t rank, int32_t lane,
          const SglangModelRequestV1* request, int32_t hit, int32_t replay, SglangErrorV1* error) {
    try {
        session->session.admit(rank, lane, *request, hit, replay);
        return SGLANG_MODEL_OK;
    } catch (...) {
        return exception_status(error);
    }
}

int admit_media(SglangModelBatchSessionV1* session, int32_t rank, int32_t lane,
                const SglangModelRequestV1* request, int32_t hit, int32_t replay,
                const SglangModelDepMediaReplayV1* media, SglangErrorV1* error) {
    try {
        session->session.admit(rank, lane, *request, hit, replay, media);
        return SGLANG_MODEL_OK;
    } catch (...) {
        return exception_status(error);
    }
}

int cancel(SglangModelBatchSessionV1* session, int32_t rank, int32_t lane, SglangErrorV1* error) {
    try {
        session->session.cancel(rank, lane);
        return SGLANG_MODEL_OK;
    } catch (...) {
        return exception_status(error);
    }
}

int advance(SglangModelBatchSessionV1* session, uint64_t wave_id,
            const SglangModelDepRankPlanV1* plans, size_t count, SglangModelDepStepSinkV1 sink,
            void* output, SglangErrorV1* error) {
    try {
        return session->session.advance(wave_id, {plans, count}, sink, output, error);
    } catch (...) {
        return exception_status(error);
    }
}

int allocation_bytes(const SglangModelBatchSessionV1* session, size_t* output,
                     SglangErrorV1* error) {
    *output = session->session.device_bytes();
    return set_model_error(error, SGLANG_MODEL_OK, {});
}

int quiesce(SglangModelBatchSessionV1* session, SglangErrorV1* error) {
    try {
        session->session.quiesce();
        return SGLANG_MODEL_OK;
    } catch (...) {
        return exception_status(error);
    }
}

int available(const SglangModelBatchSessionV1* session) {
    return static_cast<int>(session->session.available());
}

}

const SglangModelDepBatchV1& batch_api() noexcept {
    static const SglangModelDepBatchV1 api{
        .base =
            {
                .struct_size = sizeof(SglangModelDepBatchV1),
                .backend = backend,
                .cache_keys = nullptr,
                .device = device,
                .cache_identity = cache_identity,
                .ar_counters = nullptr,
                .session_create = nullptr,
                .session_release = release,
                .admit = nullptr,
                .cancel = nullptr,
                .advance = nullptr,
                .request_device_allocation_bytes = allocation_bytes,
                .release_retired_allocations = quiesce,
                .prefix_cache_stats = nullptr,
                .reset_prefix_cache = nullptr,
                .available = available,
                .instance_identity = identity,
            },
        .session_create_dep = create,
        .admit_rank = admit,
        .cancel_rank = cancel,
        .advance_wave = advance,
        .capabilities = SGLANG_MODEL_DEP_DECODE_GRAPHS,
        .media_spans = media_spans,
        .session_create_dep_planned = create_planned,
        .admit_media_rank = admit_media,
    };
    return api;
}

}
