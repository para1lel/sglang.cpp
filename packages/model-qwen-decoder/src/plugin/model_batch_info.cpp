#include "sglang/model_qwen_decoder/detail/plugin/model_batch.h"

#include "sglang/model_qwen_decoder/detail/plugin/decoded_media.h"
#include "sglang/decoder_media.h"
#include "sglang/parallel/counters.h"
#include "sglang/runtime/backend/cuda_backend_policy.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/runtime/cache/prefix_cache_layout.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/runtime/execution/decoder_tp.h"

#include <cstring>
#include <span>

namespace sglang::model_qwen {
namespace {

SglangModelArRankV1 rank_view(const SglangParallelRankCountersV1& rank) {
    return {
        rank.ar_calls_total,
        rank.ar_mnnvl_oneshot_total,
        rank.ar_mnnvl_twoshot_total,
        rank.ar_nccl_total,
        rank.ar_fallback_disabled_total,
        rank.ar_fallback_setup_unavailable_total,
        rank.ar_fallback_oversize_total,
        rank.ar_fallback_capture_mismatch_total,
        rank.ar_fallback_unaligned_total,
        rank.ar_fallback_after_error_total,
        rank.ar_vendor_failed_total,
        rank.ar_bytes_payload_total,
        rank.ar_bytes_aggregated_total,
    };
}

}

int backend(void* context, SglangModelBackendV1* out, SglangErrorV1* error) {
    const auto& model = *static_cast<Runtime*>(context);
    if (!model.decoder) {
        return status(error, SGLANG_MODEL_ERROR, "Model decoder is unavailable");
    }
    const auto& policy = model.decoder->backend_policy();
    *out = {
        .device = model.config.device,
        .tp_size = model.config.ranks,
        .dp_size = 1,
        .pp_size = 1,
        .gpu_memory_utilization = model.config.utilization,
        .has_int8_draft_head = static_cast<int32_t>(model.decoder->has_int8_draft_head()),
        .has_certified_vocab = static_cast<int32_t>(model.decoder->has_certified_vocab()),
        .tensor_core_prefill = static_cast<int32_t>(policy.tensor_core_prefill),
        .grouped_target_attention = static_cast<int32_t>(policy.grouped_target_attention),
        .paired_prefill = static_cast<int32_t>(policy.paired_prefill),
        .paired_prefill_threshold = model.decoder->paired_prefill_threshold(),
        .draft_online_attention = static_cast<int32_t>(policy.draft.online_attention),
        .draft_wmma_seed_fc = static_cast<int32_t>(policy.draft.wmma_seed_fc),
        .draft_seed_min_prompt_tokens = decoder::wmma_seed_min_prompt_tokens,
        .draft_seed_min_rows = decoder::wmma_seed_min_rows,
        .draft_seed_max_rows = decoder::wmma_seed_max_rows,
        .startup_monotonic_ns = model.startup_monotonic_ns,
    };
    return SGLANG_MODEL_OK;
}

int device(void* context, int32_t rank, SglangModelDeviceV1* out, SglangErrorV1* error) {
    try {
        const auto& model = *static_cast<Runtime*>(context);
        const auto ordinal =
            model.decoder ? model.decoder->cuda_device_for_rank(rank) : std::nullopt;
        if (!ordinal) {
            throw std::invalid_argument("Invalid model device rank");
        }
        const decoder::CudaExecutionScope execution(model.providers.execution);
        cudaDeviceProp properties{};
        decoder::check(cudaGetDeviceProperties(&properties, *ordinal), "Read CUDA device UUID");
        const auto arena = decoder::DeviceArena::current(*ordinal);
        *out = {
            *ordinal,
            {},
            arena->capacity(),
            arena->budget_bytes(),
            arena->cache_capacity(),
            arena->available_bytes(),
            arena->cache_available_bytes(),
        };
        std::memcpy(out->uuid, properties.uuid.bytes, sizeof(out->uuid));
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

int cache_keys(void* context, SglangModelTokensV1 prompt, SglangStringV1 salt,
               const SglangModelMediaV1* media, const void* model_instance, int32_t world,
               int32_t rank, const SglangCacheKeysV1** result, SglangErrorV1* error) {
    try {
        const auto& model = *static_cast<Runtime*>(context);
        if (media != nullptr && model_instance != model.config.model_identity) {
            return status(error, SGLANG_MODEL_INVALID, "Model media belongs to another instance");
        }
        if ((world != 1 && world != 2) || rank < 0 || rank >= world) {
            throw std::invalid_argument("Invalid model cache rank");
        }
        const auto* layout = world == 2 ? &decoder::tp2_prefix_layouts()[rank] : nullptr;
        const std::span tokens(prompt.data, prompt.size);
        const auto* decoded = reinterpret_cast<const DecodedMedia*>(media);
        const decoder::PrefixCacheKeys keys({tokens.begin(), tokens.end()}, view(salt),
                                            decoded != nullptr ? &decoded->items : nullptr, layout,
                                            model.providers.cache);
        decoder::sequence_cache_api(model.providers.cache).retain_keys(keys.handle());
        *result = keys.handle();
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

int cache_identity(void* context, SglangModelByteSinkV1 sink, void* output, SglangErrorV1* error) {
    try {
        auto& model = *static_cast<Runtime*>(context);
        return delivery(sink(output, bytes(model.cache_identity())), error);
    } catch (...) {
        return runtime_exception(error);
    }
}

int ar_counters(void* context, SglangModelArSinkV1 sink, void* output, SglangErrorV1* error) {
    try {
        const auto& model = *static_cast<Runtime*>(context);
        const auto stats =
            model.decoder ? model.decoder->tp_ar_counters() : decoder::TpArCounters{};
        std::array<SglangModelArRankV1, SGLANG_PARALLEL_MAX_RANKS> ranks{};
        for (size_t index = 0; index < stats.per_rank.size(); ++index) {
            ranks[index] = rank_view(stats.per_rank[index]);
        }
        std::vector<SglangModelArWidthV1> widths;
        widths.reserve(stats.widths.size());
        for (const auto& width : stats.widths) {
            widths.push_back({
                width.width,
                width.mnnvl_calls_total.data(),
                width.nccl_calls_total.data(),
                width.bytes_payload_total.data(),
                width.mnnvl_calls_total.size(),
            });
        }
        const SglangModelArV1 result{
            static_cast<int32_t>(stats.mnnvl_built),
            static_cast<int32_t>(stats.mnnvl_active),
            ranks.data(),
            stats.per_rank.size(),
            widths.data(),
            widths.size(),
        };
        return delivery(sink(output, &result), error);
    } catch (...) {
        return runtime_exception(error);
    }
}

int prefix_cache_stats(const SglangModelBatchSessionV1* session, SglangModelCacheStatsV1* out,
                       SglangErrorV1* error) {
    try {
        const auto stats = session->batch.prefix_cache_stats();
        *out = {
            stats.device_bytes,
            stats.entries,
            stats.pages,
            stats.hits,
            stats.cached_tokens,
            stats.prefill_tokens,
            stats.stores,
            stats.evictions,
            stats.draft_device_bytes,
            stats.draft_cached_rows,
            stats.draft_prefill_rows,
            stats.draft_misses,
            stats.gqa_restored_tokens,
            stats.gqa_read_only_tokens,
            stats.gqa_computed_tokens,
            stats.gqa_matched_tokens,
            stats.gdn_matched_tokens,
            stats.prefill_checkpoints_planned,
            stats.prefill_checkpoints_resident,
            stats.prefill_checkpoints_published,
            stats.prefill_checkpoints_declined,
            stats.pending_release_bytes,
            stats.failed_release_bytes,
            stats.gqa_page_capacity,
            stats.gdn_slot_capacity,
            stats.draft_pages,
            stats.pending_backups,
            stats.gqa_resident_hits,
            stats.gqa_resident_tokens,
            stats.gdn_resident_hits,
            stats.gdn_resident_tokens,
            stats.backups_started,
            stats.backups_completed,
            stats.backups_failed,
            stats.backed_evictions,
            stats.unbacked_evictions,
        };
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

}
