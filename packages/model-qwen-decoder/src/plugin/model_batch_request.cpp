#include "sglang/model_qwen_decoder/detail/plugin/model_batch.h"

#include "sglang/decoder_constraint.h"
#include "sglang/runtime/cache/lmcache_group.h"
#include "sglang/runtime/cache/prefix_payload.h"

#include <span>

namespace sglang::model_qwen {
namespace {

using Restore = decltype(SglangModelRequestV1::restore_prefix);

class RestoreCompletion {
  public:
    RestoreCompletion(Restore restore, const void* context,
                      const decoder::PrefixDeviceTransfer& source)
        : attention_only_(source.attention_only_restore) {
        const decoder::SequenceCacheTransfer transfer(source);
        SglangErrorV1 error{};
        const int result = restore(context, &transfer.view(), &receipt_, &error);
        if (result != 0 || (receipt_.release == nullptr) || (receipt_.poll == nullptr)) {
            release();
            throw std::runtime_error(error.message[0] == '\0' ? "Invalid prefix restore receipt"
                                                              : error.message);
        }
    }

    ~RestoreCompletion() {
        release();
    }

    RestoreCompletion(const RestoreCompletion&) = delete;
    RestoreCompletion& operator=(const RestoreCompletion&) = delete;
    RestoreCompletion(RestoreCompletion&&) = delete;
    RestoreCompletion& operator=(RestoreCompletion&&) = delete;

    std::optional<bool> poll() const {
        SglangErrorV1 error{};
        SglangModelPrefixResultV1 result{};
        if (receipt_.poll(receipt_.context, &result, &error) != 0) {
            throw std::runtime_error(error.message);
        }
        if (result.ready == 0) {
            return std::nullopt;
        }
        if (attention_only_ && (result.attention_only != 0)) {
            *attention_only_ = true;
        }
        return result.restored != 0;
    }

  private:
    void release() const noexcept {
        if (receipt_.release != nullptr) {
            receipt_.release(receipt_.context);
        }
    }

    SglangModelPrefixCompletionV1 receipt_{};
    std::shared_ptr<bool> attention_only_;
};

std::shared_ptr<const decoder::PrefixCacheRead> cache_read(const SglangCacheReadV1* read) {
    if (read == nullptr) {
        return {};
    }
    auto result = std::make_shared<decoder::PrefixCacheRead>();
    result->matched_gqa = read->matched_gqa;
    result->matched_gdn = read->matched_gdn;
    result->usable_gqa = read->usable_gqa;
    result->usable_gdn = read->usable_gdn;
    result->usable_draft = read->usable_draft;
    result->matched_draft = read->matched_draft;
    result->matched_gdn_endpoints.reserve(read->endpoint_count);
    for (const auto& endpoint : std::span(read->endpoints, read->endpoint_count)) {
        result->matched_gdn_endpoints.push_back(endpoint.end);
        if (endpoint.draft != 0) {
            result->draft_ready_gdn_endpoints.push_back(endpoint.end);
        }
    }
    return result;
}

void cache_options(DecoderOptions& options, const SglangModelRequestV1& request,
                   const SglangCapabilityV1& cache) {
    options.prefix_cache_read = cache_read(request.prefix_read);
    options.prefix_cache_keys.reserve(request.cache_key_count);
    for (const auto* key : std::span(request.cache_keys, request.cache_key_count)) {
        options.prefix_cache_keys.push_back(std::make_shared<decoder::PrefixCacheKeys>(key, cache));
    }
    if (request.cache_group != nullptr) {
        options.prefix_cache_backing =
            std::make_shared<decoder::LmCacheGroup>(request.cache_group, cache);
    }
    if (request.restore_prefix != nullptr) {
        options.pollable_restore_prefix = [restore = request.restore_prefix,
                                           context = request.callback_context](const auto& source) {
            const auto completion = std::make_shared<RestoreCompletion>(restore, context, source);
            return [completion] { return completion->poll(); };
        };
    }
}

void callbacks(DecoderOptions& options, const SglangModelRequestV1& request) {
    const void* const context = request.callback_context;
    if (request.text_stop != nullptr) {
        options.text_stop = [stop = request.text_stop, context](const int* tokens, int size,
                                                                bool final) {
            return stop(context, {tokens, static_cast<size_t>(size)}, final);
        };
    }
    if (request.claim_completion != nullptr) {
        options.claim_completion = [claim = request.claim_completion, context] {
            return claim(context) != 0;
        };
    }
}

}

DecoderOptions request_options(const SglangModelRequestV1& request,
                               const SglangCapabilityV1& cache) {
    const auto& input = request.options;
    DecoderOptions result;
    result.max_new_tokens = input.max_new_tokens;
    if (input.stop_token_id >= 0) {
        result.stop_token_id = input.stop_token_id;
    }
    result.top_logits = input.top_logits;
    result.mtp_steps = input.mtp_steps;
    const std::span stop(input.additional_stop_token_ids.data,
                         input.additional_stop_token_ids.size);
    result.additional_stop_token_ids.insert(stop.begin(), stop.end());
    result.eager = input.eager != 0;
    result.temperature = input.temperature;
    result.top_p = input.top_p;
    result.top_k = input.top_k;
    if (input.has_seed != 0) {
        result.seed = input.seed;
    }
    if (input.constraint != nullptr) {
        SglangQwenConstraintV1 constraint{};
        input.constraint->borrow(input.constraint, &constraint);
        result.constraint = std::make_shared<const TokenConstraint>(constraint);
    }
    result.prefix_cache_salt = view(input.prefix_cache_salt);
    result.min_p = input.min_p;
    result.max_num_batched_tokens = input.max_num_batched_tokens;
    result.incremental_kv = input.incremental_kv != 0;
    result.generated_top_logprobs = input.generated_top_logprobs;
    if (input.logit_bias_count != 0) {
        auto biases = std::make_shared<std::vector<DecoderLogitBias>>();
        biases->reserve(input.logit_bias_count);
        for (const auto& entry : std::span(input.logit_bias, input.logit_bias_count)) {
            biases->push_back({entry.token_id, entry.bias});
        }
        result.logit_bias = std::move(biases);
    }
    result.frequency_penalty = input.frequency_penalty;
    result.presence_penalty = input.presence_penalty;
    result.repetition_penalty = input.repetition_penalty;
    result.min_new_tokens = input.min_new_tokens;
    result.ignore_eos = input.ignore_eos != 0;
    result.score_prompt = input.score_prompt != 0;
    result.prompt_logprob_start = input.prompt_logprob_start;
    if (input.label_token_ids.size != 0) {
        const std::span labels(input.label_token_ids.data, input.label_token_ids.size);
        result.label_token_ids =
            std::make_shared<const std::vector<int>>(labels.begin(), labels.end());
    }
    const auto publication = static_cast<uint32_t>(input.publish_prefix_checkpoints);
    result.publish_prefix_checkpoints = publication != 0;
    result.prompt_retention_end =
        (publication & ~SGLANG_MODEL_PREFIX_RETENTION_MASK) == SGLANG_MODEL_PREFIX_RETENTION_TAG
            ? static_cast<int32_t>(publication & SGLANG_MODEL_PREFIX_RETENTION_MASK)
            : 0;
    callbacks(result, request);
    cache_options(result, request, cache);
    return result;
}

}
