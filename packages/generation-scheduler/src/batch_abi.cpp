#include "sglang/generation_scheduler/detail/batch_abi.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace sglang::server {
namespace {

constexpr int32_t prefix_publication(bool enabled, int32_t endpoint) {
    if (!enabled)
        return 0;
    return endpoint > 0 && endpoint <= static_cast<int32_t>(SGLANG_MODEL_PREFIX_RETENTION_MASK)
               ? static_cast<int32_t>(SGLANG_MODEL_PREFIX_RETENTION_TAG |
                                      static_cast<uint32_t>(endpoint))
               : 1;
}

template <typename Range> SglangModelTokensV1 token_view(const Range& range) {
    return {range.data(), range.size()};
}

template <typename Output, typename Input> Output cache_stats(const Input& value) {
    return {
        value.device_bytes,
        value.entries,
        value.pages,
        value.hits,
        value.cached_tokens,
        value.prefill_tokens,
        value.stores,
        value.evictions,
        value.draft_device_bytes,
        value.draft_cached_rows,
        value.draft_prefill_rows,
        value.draft_misses,
        value.gqa_restored_tokens,
        value.gqa_read_only_tokens,
        value.gqa_computed_tokens,
        value.gqa_matched_tokens,
        value.gdn_matched_tokens,
        value.prefill_checkpoints_planned,
        value.prefill_checkpoints_resident,
        value.prefill_checkpoints_published,
        value.prefill_checkpoints_declined,
        value.pending_release_bytes,
        value.failed_release_bytes,
        value.gqa_page_capacity,
        value.gdn_slot_capacity,
        value.draft_pages,
        value.pending_backups,
        value.gqa_resident_hits,
        value.gqa_resident_tokens,
        value.gdn_resident_hits,
        value.gdn_resident_tokens,
        value.backups_started,
        value.backups_completed,
        value.backups_failed,
        value.backed_evictions,
        value.unbacked_evictions,
    };
}

}

ModelOptionView::ModelOptionView(const DecoderOptions& options,
                                 const SglangModelConstraintV1* constraint)
    : stops(options.additional_stop_token_ids.begin(), options.additional_stop_token_ids.end()),
      value{} {
    if (options.logit_bias) {
        bias.reserve(options.logit_bias->size());
        for (const auto& entry : *options.logit_bias)
            bias.push_back({entry.token_id, entry.bias});
    }
    value = {
        options.max_new_tokens,
        options.stop_token_id.value_or(-1),
        options.top_logits,
        options.mtp_steps,
        token_view(stops),
        static_cast<int32_t>(options.eager),
        options.temperature,
        options.top_p,
        options.top_k,
        options.seed.value_or(0),
        static_cast<int32_t>(options.seed.has_value()),
        constraint,
        {options.prefix_cache_salt.data(), options.prefix_cache_salt.size()},
        options.min_p,
        options.max_num_batched_tokens,
        static_cast<int32_t>(options.incremental_kv),
        options.generated_top_logprobs,
        bias.data(),
        bias.size(),
        options.frequency_penalty,
        options.presence_penalty,
        options.repetition_penalty,
        options.min_new_tokens,
        static_cast<int32_t>(options.ignore_eos),
        static_cast<int32_t>(options.score_prompt),
        options.prompt_logprob_start,
        options.label_token_ids ? token_view(*options.label_token_ids) : SglangModelTokensV1{},
        prefix_publication(options.publish_prefix_checkpoints, options.prompt_retention_end),
    };
}

DecoderOptions read_model_options(const SglangModelOptionsV1& input) {
    DecoderOptions options;
    options.max_new_tokens = input.max_new_tokens;
    if (input.stop_token_id >= 0)
        options.stop_token_id = input.stop_token_id;
    options.top_logits = input.top_logits;
    options.mtp_steps = input.mtp_steps;
    const auto stops = input.additional_stop_token_ids;
    if (stops.size != 0) {
        if (stops.data == nullptr)
            throw std::invalid_argument("Missing stop token IDs");
        options.additional_stop_token_ids.insert(stops.data, stops.data + stops.size);
    }
    options.eager = input.eager != 0;
    options.temperature = input.temperature;
    options.top_p = input.top_p;
    options.top_k = input.top_k;
    if (input.has_seed != 0)
        options.seed = input.seed;
    if (input.prefix_cache_salt.size != 0) {
        if (input.prefix_cache_salt.data == nullptr)
            throw std::invalid_argument("Missing prefix cache salt");
        options.prefix_cache_salt.assign(input.prefix_cache_salt.data,
                                         input.prefix_cache_salt.size);
    }
    options.min_p = input.min_p;
    options.max_num_batched_tokens = input.max_num_batched_tokens;
    options.incremental_kv = input.incremental_kv != 0;
    options.generated_top_logprobs = input.generated_top_logprobs;
    if (input.logit_bias_count != 0) {
        if (input.logit_bias == nullptr)
            throw std::invalid_argument("Missing logit biases");
        const auto bias = std::make_shared<std::vector<DecoderLogitBias>>();
        bias->reserve(input.logit_bias_count);
        for (std::size_t i = 0; i < input.logit_bias_count; ++i)
            bias->push_back({input.logit_bias[i].token_id, input.logit_bias[i].bias});
        options.logit_bias = bias;
    }
    options.frequency_penalty = input.frequency_penalty;
    options.presence_penalty = input.presence_penalty;
    options.repetition_penalty = input.repetition_penalty;
    options.min_new_tokens = input.min_new_tokens;
    options.ignore_eos = input.ignore_eos != 0;
    options.score_prompt = input.score_prompt != 0;
    options.prompt_logprob_start = input.prompt_logprob_start;
    if (input.label_token_ids.size != 0) {
        const auto* first = input.label_token_ids.data;
        if (first == nullptr)
            throw std::invalid_argument("Missing label token IDs");
        options.label_token_ids =
            std::make_shared<const std::vector<int>>(first, first + input.label_token_ids.size);
    }
    const auto publication = static_cast<uint32_t>(input.publish_prefix_checkpoints);
    options.publish_prefix_checkpoints = publication != 0;
    options.prompt_retention_end =
        (publication & ~SGLANG_MODEL_PREFIX_RETENTION_MASK) == SGLANG_MODEL_PREFIX_RETENTION_TAG
            ? static_cast<int32_t>(publication & SGLANG_MODEL_PREFIX_RETENTION_MASK)
            : 0;
    return options;
}

DecoderPrefixCacheStats read_model_cache_stats(const SglangModelCacheStatsV1& input) {
    return cache_stats<DecoderPrefixCacheStats>(input);
}

SglangModelCacheStatsV1 write_model_cache_stats(const DecoderPrefixCacheStats& input) {
    return cache_stats<SglangModelCacheStatsV1>(input);
}

decoder::TpArCounters read_model_ar(const SglangModelArV1& input) {
    decoder::TpArCounters result;
    result.ranks = static_cast<int>(input.rank_count);
    result.mnnvl_built = input.mnnvl_built != 0;
    result.mnnvl_active = input.mnnvl_active != 0;
    result.per_rank.reserve(input.rank_count);
    for (std::size_t rank = 0; rank < input.rank_count; ++rank) {
        const auto& row = input.ranks[rank];
        result.per_rank.push_back({
            row.ar_calls_total,
            row.ar_mnnvl_oneshot_total,
            row.ar_mnnvl_twoshot_total,
            row.ar_nccl_total,
            row.ar_fallback_disabled_total,
            row.ar_fallback_setup_unavailable_total,
            row.ar_fallback_oversize_total,
            row.ar_fallback_capture_mismatch_total,
            row.ar_fallback_unaligned_total,
            row.ar_fallback_after_error_total,
            row.ar_vendor_failed_total,
            row.ar_bytes_payload_total,
            row.ar_bytes_aggregated_total,
        });
    }
    result.widths.reserve(input.width_count);
    for (std::size_t index = 0; index < input.width_count; ++index) {
        const auto& row = input.widths[index];
        result.widths.push_back({
            row.width,
            {row.mnnvl_calls_total, row.mnnvl_calls_total + row.rank_count},
            {row.nccl_calls_total, row.nccl_calls_total + row.rank_count},
            {row.bytes_payload_total, row.bytes_payload_total + row.rank_count},
        });
    }
    return result;
}

std::optional<DecoderFinishReason> read_model_finish(int reason) {
    switch (reason) {
    case SGLANG_MODEL_FINISH_NONE:
        return std::nullopt;
    case SGLANG_MODEL_FINISH_LENGTH:
        return DecoderFinishReason::length;
    case SGLANG_MODEL_FINISH_STOP:
        return DecoderFinishReason::stop;
    case SGLANG_MODEL_FINISH_CANCELLED:
        return DecoderFinishReason::cancelled;
    case SGLANG_MODEL_FINISH_CONSTRAINT:
        return DecoderFinishReason::constraint;
    case SGLANG_MODEL_FINISH_ABORTED:
        return DecoderFinishReason::aborted;
    default:
        throw std::runtime_error("Invalid model finish reason");
    }
}

void check_model_status(int status, const SglangErrorV1& error) {
    switch (status) {
    case SGLANG_MODEL_OK:
        return;
    case SGLANG_MODEL_INVALID:
        throw std::invalid_argument(error.message);
    case SGLANG_MODEL_CAPACITY:
    case SGLANG_MODEL_RETRY:
        throw DecoderCapacityError(error.message, status == SGLANG_MODEL_RETRY);
    case SGLANG_MODEL_CONSTRAINT_FAILED:
        throw DecoderConstraintError();
    case SGLANG_MODEL_SAMPLING_FAILED:
        throw DecoderSamplingError();
    default:
        throw std::runtime_error(error.message);
    }
}

void check_scheduler_status(int status, const SglangErrorV1& error) {
    switch (status) {
    case SGLANG_SCHEDULER_OK:
        return;
    case SGLANG_SCHEDULER_INVALID:
        throw std::invalid_argument(error.message);
    case SGLANG_SCHEDULER_CAPACITY:
    case SGLANG_SCHEDULER_RETRY:
        throw DecoderCapacityError(error.message, status == SGLANG_SCHEDULER_RETRY);
    case SGLANG_SCHEDULER_CONSTRAINT_FAILED:
        throw DecoderConstraintError();
    case SGLANG_SCHEDULER_SAMPLING_FAILED:
        throw DecoderSamplingError();
    case SGLANG_SCHEDULER_CACHE_UNAVAILABLE:
        throw CacheResetUnavailable(error.message);
    default:
        throw std::runtime_error(error.message);
    }
}

void set_batch_error(SglangErrorV1* error, std::string_view message) noexcept {
    if (error != nullptr) {
        const auto count = std::min(message.size(), sizeof(error->message) - 1);
        std::memcpy(error->message, message.data(), count);
        error->message[count] = '\0';
    }
}

int batch_exception(std::exception_ptr failure, SglangErrorV1* error) noexcept {
    try {
        std::rethrow_exception(std::move(failure));
    } catch (const DecoderCapacityError& caught) {
        set_batch_error(error, caught.what());
        return caught.retryable() ? SGLANG_SCHEDULER_RETRY : SGLANG_SCHEDULER_CAPACITY;
    } catch (const DecoderConstraintError& caught) {
        set_batch_error(error, caught.what());
        return SGLANG_SCHEDULER_CONSTRAINT_FAILED;
    } catch (const DecoderSamplingError& caught) {
        set_batch_error(error, caught.what());
        return SGLANG_SCHEDULER_SAMPLING_FAILED;
    } catch (const CacheResetUnavailable& caught) {
        set_batch_error(error, caught.what());
        return SGLANG_SCHEDULER_CACHE_UNAVAILABLE;
    } catch (const std::invalid_argument& caught) {
        set_batch_error(error, caught.what());
        return SGLANG_SCHEDULER_INVALID;
    } catch (const std::exception& caught) {
        set_batch_error(error, caught.what());
    } catch (...) {
        set_batch_error(error, "Unknown generation scheduler failure");
    }
    return SGLANG_SCHEDULER_ERROR;
}

}
