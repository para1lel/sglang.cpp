#include "sglang/api_protocols/testing/chat/batch.h"

#include "sglang/model_qwen/detail/plugin/model_state.h"
#include "sglang/decoder_batch.h"
#include "sglang/sequence_cache_api.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <span>
#include <utility>

struct SglangModelBatchSessionV1 {
    const sglang::model_qwen::State* model;
    sglang::Decoder decoder;
    sglang::DecoderBatch batch;

    SglangModelBatchSessionV1(const sglang::model_qwen::State& state,
                              const SglangModelBatchOptionsV1& options);
};

SglangModelBatchSessionV1::SglangModelBatchSessionV1(const sglang::model_qwen::State& state,
                                                     const SglangModelBatchOptionsV1& options)
    : model(&state), decoder(state.config.checkpoint, 0, false),
      batch(decoder, {
                         .cuda_graphs = options.cuda_graphs != 0,
                         .max_lanes = options.max_lanes,
                         .max_num_batched_tokens = options.max_num_batched_tokens,
                         .tp_verification_graphs = options.tp_verification_graphs != 0,
                         .resident_prefix_cache = options.resident_prefix_cache != 0,
                         .prefix_gqa_pages = options.prefix_gqa_pages,
                         .prefix_gdn_slots = options.prefix_gdn_slots,
                     }) {
}

namespace sglang::test {
namespace {

int failed(SglangErrorV1* error, const std::exception& exception, SglangModelStatusV1 status) {
    return model_qwen::status(error, status, exception.what());
}

template <typename Action> int run(SglangErrorV1* error, const Action& action) {
    try {
        action();
        return SGLANG_MODEL_OK;
    } catch (const DecoderCapacityError& exception) {
        return failed(error, exception,
                      exception.retryable() ? SGLANG_MODEL_RETRY : SGLANG_MODEL_CAPACITY);
    } catch (const std::invalid_argument& exception) {
        return failed(error, exception, SGLANG_MODEL_INVALID);
    } catch (const std::exception& exception) {
        return failed(error, exception, SGLANG_MODEL_ERROR);
    }
}

DecoderOptions options_for(const SglangModelRequestV1& request) {
    const auto& source = request.options;
    DecoderOptions options;
    options.max_new_tokens = source.max_new_tokens;
    if (source.stop_token_id >= 0) {
        options.stop_token_id = source.stop_token_id;
    }
    for (const auto token :
         std::span(source.additional_stop_token_ids.data, source.additional_stop_token_ids.size)) {
        options.additional_stop_token_ids.insert(token);
    }
    options.top_logits = source.top_logits;
    options.mtp_steps = source.mtp_steps;
    options.eager = source.eager != 0;
    options.temperature = source.temperature;
    options.top_p = source.top_p;
    options.top_k = source.top_k;
    if (source.has_seed != 0) {
        options.seed = source.seed;
    }
    if (source.constraint != nullptr) {
        SglangQwenConstraintV1 constraint{};
        source.constraint->borrow(source.constraint, &constraint);
        options.constraint = std::make_shared<const TokenConstraint>(constraint);
    }
    if (source.prefix_cache_salt.size != 0) {
        options.prefix_cache_salt.assign(source.prefix_cache_salt.data,
                                         source.prefix_cache_salt.size);
    }
    options.min_p = source.min_p;
    options.max_num_batched_tokens = source.max_num_batched_tokens;
    options.incremental_kv = source.incremental_kv != 0;
    options.generated_top_logprobs = source.generated_top_logprobs;
    if (source.logit_bias_count != 0) {
        auto biases = std::make_shared<std::vector<DecoderLogitBias>>();
        biases->reserve(source.logit_bias_count);
        for (const auto& bias : std::span(source.logit_bias, source.logit_bias_count)) {
            biases->push_back({bias.token_id, bias.bias});
        }
        options.logit_bias = std::move(biases);
    }
    options.frequency_penalty = source.frequency_penalty;
    options.presence_penalty = source.presence_penalty;
    options.repetition_penalty = source.repetition_penalty;
    options.min_new_tokens = source.min_new_tokens;
    options.ignore_eos = source.ignore_eos != 0;
    options.score_prompt = source.score_prompt != 0;
    options.prompt_logprob_start = source.prompt_logprob_start;
    if (source.label_token_ids.size != 0) {
        const auto labels = std::span(source.label_token_ids.data, source.label_token_ids.size);
        options.label_token_ids =
            std::make_shared<const std::vector<int>>(labels.begin(), labels.end());
    }
    if (request.text_stop != nullptr) {
        options.text_stop = [callback = request.text_stop, context = request.callback_context](
                                const int* ids, int count, bool terminal) {
            return callback(context, {ids, static_cast<std::size_t>(count)}, terminal);
        };
    }
    if (request.claim_completion != nullptr) {
        options.claim_completion = [callback = request.claim_completion,
                                    context = request.callback_context] {
            return callback(context) != 0;
        };
    }
    options.publish_prefix_checkpoints = source.publish_prefix_checkpoints != 0;
    return options;
}

BatchContext& batch_context(void* instance) {
    return *static_cast<BatchContext*>(instance);
}

const void* instance_identity(const void* context) {
    const auto* fixture = static_cast<const BatchContext*>(context);
    return fixture == nullptr ? nullptr : fixture->model.get();
}

int backend(void* model, SglangModelBackendV1* backend, SglangErrorV1* error) {
    if (model == nullptr || !batch_context(model).model) {
        return model_qwen::status(error, SGLANG_MODEL_INVALID, "Missing CPU model instance");
    }
    *backend = {};
    backend->device = 0;
    backend->tp_size = 1;
    backend->dp_size = 1;
    backend->pp_size = 1;
    backend->paired_prefill_threshold = 256;
    return SGLANG_MODEL_OK;
}

int device(void* model, int32_t ordinal, SglangModelDeviceV1* device, SglangErrorV1* error) {
    if (ordinal != 0 || model == nullptr || !batch_context(model).model) {
        return model_qwen::status(error, SGLANG_MODEL_INVALID, "Invalid CPU device request");
    }
    *device = {};
    device->ordinal = 0;
    return SGLANG_MODEL_OK;
}

int cache_identity(void* model, SglangModelByteSinkV1 sink, void* context, SglangErrorV1* error) {
    if (model == nullptr) {
        return model_qwen::status(error, SGLANG_MODEL_INVALID, "Missing CPU model instance");
    }
    const auto& fixture = batch_context(model);
    return sink(context, fixture.model->profile.checkpoint);
}

int ar_counters(void* model, SglangModelArSinkV1 sink, void* context, SglangErrorV1* error) {
    if (model == nullptr || !batch_context(model).model) {
        return model_qwen::status(error, SGLANG_MODEL_INVALID, "Missing CPU model instance");
    }
    const SglangModelArV1 counters{};
    return sink(context, &counters);
}

int cache_keys(void* model, SglangModelTokensV1 prompt, SglangStringV1 domain,
               const SglangModelMediaV1* media, const void* model_instance, int32_t world,
               int32_t rank, const SglangCacheKeysV1** result, SglangErrorV1* error) {
    if (model_instance == nullptr || model_instance != instance_identity(model)) {
        return model_qwen::status(error, SGLANG_MODEL_INVALID, "Invalid CPU model instance");
    }
    const auto& fixture = batch_context(model);
    const auto max_tokens = fixture.model->profile.context_limit;
    if (media != nullptr || world != 1 || rank != 0 || std::cmp_greater(prompt.size, max_tokens)) {
        return model_qwen::status(error, SGLANG_MODEL_INVALID, "Invalid CPU cache key request");
    }
    const auto count = static_cast<int32_t>(prompt.size);
    const SglangCacheKeysInitV1 init{
        .domain = domain,
        .world_size = world,
        .rank = rank,
        .kv_heads = 1,
        .target_layers = 1,
        .max_tokens = max_tokens,
        .tokens = prompt.data,
        .rows = nullptr,
        .row_count = prompt.size,
        .token_count = count,
        .next_position = count,
    };
    const auto& cache = *static_cast<const SglangSequenceCacheV1*>(fixture.cache.api);
    SglangCacheKeysV1* keys = nullptr;
    if (cache.create_keys(fixture.cache.context, &init, &keys, error) != SGLANG_CACHE_COMPLETE) {
        return SGLANG_MODEL_ERROR;
    }
    *result = keys;
    return SGLANG_MODEL_OK;
}

int session_create(void* model, const SglangModelBatchOptionsV1* options,
                   SglangModelBatchSessionV1** session, SglangErrorV1* error) {
    const auto& fixture = batch_context(model);
    return run(error, [&] { *session = new SglangModelBatchSessionV1{*fixture.model, *options}; });
}

void session_release(SglangModelBatchSessionV1* session) {
    const std::unique_ptr<SglangModelBatchSessionV1> owner(session);
}

int admit(SglangModelBatchSessionV1* session, int32_t slot, const SglangModelRequestV1* request,
          int32_t* cached, SglangErrorV1* error) {
    if (request->model_instance != session->model) {
        return model_qwen::status(error, SGLANG_MODEL_INVALID, "Invalid CPU model instance");
    }
    return run(error, [&] {
        const auto tokens = std::span(request->prompt.data, request->prompt.size);
        if (request->media != nullptr) {
            throw std::logic_error("The CPU decoder does not accept media");
        }
        std::vector<int> prompt(tokens.begin(), tokens.end());
        *cached = session->batch.admit(slot, std::move(prompt), options_for(*request));
    });
}

int cancel(SglangModelBatchSessionV1* session, int32_t slot, SglangErrorV1* error) {
    return run(error, [&] { session->batch.cancel(slot); });
}

int poll_prefix(SglangModelBatchSessionV1* session, int32_t slot, SglangModelPrefixUpdateV1* result,
                SglangErrorV1* error) {
    return run(error, [&] {
        const auto update = session->batch.poll_prefix(slot);
        *result = {static_cast<int32_t>(update.pending), update.restored.value_or(-1)};
    });
}

int prefix_restore_waiting(const SglangModelBatchSessionV1* session, int32_t slot) {
    return static_cast<int>(session->batch.prefix_restore_waiting(slot));
}

struct LogprobRow {
    std::vector<SglangModelLogprobV1> alternatives;
    SglangModelTokenLogprobsV1 row{};

    const SglangModelTokenLogprobsV1*
    bind(const std::shared_ptr<const DecoderTokenLogprobs>& scores);
};

const SglangModelTokenLogprobsV1*
LogprobRow::bind(const std::shared_ptr<const DecoderTokenLogprobs>& scores) {
    if (!scores) {
        return nullptr;
    }
    alternatives.reserve(scores->alternatives.size());
    for (const auto& alternative : scores->alternatives) {
        alternatives.push_back({alternative.token_id, alternative.value});
    }
    row = {
        {scores->selected.token_id, scores->selected.value},
        alternatives.data(),
        alternatives.size(),
    };
    return &row;
}

SglangModelFinishV1 finish_reason(std::optional<DecoderFinishReason> reason) {
    if (!reason) {
        return SGLANG_MODEL_FINISH_NONE;
    }
    switch (*reason) {
    case DecoderFinishReason::length:
        return SGLANG_MODEL_FINISH_LENGTH;
    case DecoderFinishReason::stop:
        return SGLANG_MODEL_FINISH_STOP;
    case DecoderFinishReason::cancelled:
        return SGLANG_MODEL_FINISH_CANCELLED;
    case DecoderFinishReason::constraint:
        return SGLANG_MODEL_FINISH_CONSTRAINT;
    case DecoderFinishReason::aborted:
        return SGLANG_MODEL_FINISH_ABORTED;
    }
    std::terminate();
}

bool send_step(const DecoderBatchStep& step, int32_t slot, SglangModelStepSinkV1 sink,
               void* context) {
    LogprobRow generated;
    std::array<LogprobRow, decoder_batch_max_mtp_steps> extra;
    std::array<const SglangModelTokenLogprobsV1*, decoder_batch_max_mtp_steps> extra_rows{};
    const auto extra_count = static_cast<std::size_t>(step.extra_token_count);
    for (std::size_t index = 0; index < extra_count; ++index) {
        extra_rows[index] = extra[index].bind(step.extra_generated_logprobs[index]);
    }
    std::vector<LogprobRow> prompts;
    std::vector<const SglangModelTokenLogprobsV1*> prompt_rows;
    if (step.prompt_logprobs) {
        prompts.resize(step.prompt_logprobs->size());
        prompt_rows.reserve(prompts.size());
        for (std::size_t index = 0; index < prompts.size(); ++index) {
            prompt_rows.push_back(prompts[index].bind((*step.prompt_logprobs)[index]));
        }
    }
    const auto labels =
        step.label_logprobs ? std::span(*step.label_logprobs) : std::span<const double>{};
    const SglangModelTokenLogprobsV1* empty_prompt = nullptr;
    const SglangModelStepV1 output{
        .token = step.token.value_or(-1),
        .finish_reason = finish_reason(step.finish_reason),
        .decode = static_cast<int32_t>(step.decode),
        .mtp_drafted_tokens = step.mtp_drafted_tokens,
        .mtp_accepted_tokens = step.mtp_accepted_tokens,
        .mtp_replayed_rows = step.mtp_replayed_rows,
        .mtp_boundary = static_cast<int32_t>(step.mtp_boundary),
        .extra_tokens = {step.extra_tokens.data(), extra_count},
        .sampling_failed = static_cast<int32_t>(step.sampling_failed),
        .constraint_failed = static_cast<int32_t>(step.constraint_failed),
        .mtp_verified_rows = step.mtp_verified_rows,
        .generated_logprobs = generated.bind(step.generated_logprobs),
        .extra_generated_logprobs = extra_rows.data(),
        .prompt_logprobs =
            step.prompt_logprobs && prompt_rows.empty() ? &empty_prompt : prompt_rows.data(),
        .prompt_logprob_count = prompt_rows.size(),
        .label_logprobs = labels.data(),
        .label_logprob_count = labels.size(),
        .prefix_pending = static_cast<int32_t>(step.prefix_pending),
    };
    return sink(context, slot, &output) == 0;
}

int advance(SglangModelBatchSessionV1* session, uint64_t lanes,
            [[maybe_unused]] const int32_t* slots, [[maybe_unused]] size_t slot_count,
            SglangModelStepSinkV1 sink, void* context, SglangModelStepStatsV1* stats,
            SglangErrorV1* error) {
    bool delivered = true;
    const auto status = run(error, [&] {
        const std::bitset<decoder_batch_max_lanes> requested(lanes);
        std::array<bool, decoder_batch_max_lanes> selected{};
        for (std::size_t slot = 0; slot < selected.size(); ++slot) {
            selected[slot] = requested[slot];
        }
        const auto output = session->batch.advance_chunked(selected);
        if (stats != nullptr) {
            std::fill_n(stats->prefill_rows, stats->prefill_row_capacity, 0);
        }
        for (std::size_t slot = 0; slot < selected.size(); ++slot) {
            if (selected[slot] &&
                !send_step(output[slot], static_cast<int32_t>(slot), sink, context)) {
                delivered = false;
                break;
            }
        }
    });
    return delivered ? status : SGLANG_MODEL_CANCELLED;
}

int request_device_bytes(const SglangModelBatchSessionV1* session, size_t* bytes,
                         SglangErrorV1* error) {
    return run(error, [&] { *bytes = session->batch.request_device_allocation_bytes(); });
}

int release_retired(SglangModelBatchSessionV1* session, SglangErrorV1* error) {
    return run(error, [&] { session->batch.release_retired_allocations(); });
}

int cache_stats(const SglangModelBatchSessionV1* session, SglangModelCacheStatsV1* stats,
                SglangErrorV1* error) {
    if (session == nullptr) {
        return model_qwen::status(error, SGLANG_MODEL_INVALID, "Missing CPU batch session");
    }
    const auto cache = session->batch.prefix_cache_stats();
    *stats = {
        cache.device_bytes,
        cache.entries,
        cache.pages,
        cache.hits,
        cache.cached_tokens,
        cache.prefill_tokens,
        cache.stores,
        cache.evictions,
        cache.draft_device_bytes,
        cache.draft_cached_rows,
        cache.draft_prefill_rows,
        cache.draft_misses,
        cache.gqa_restored_tokens,
        cache.gqa_read_only_tokens,
        cache.gqa_computed_tokens,
        cache.gqa_matched_tokens,
        cache.gdn_matched_tokens,
        cache.prefill_checkpoints_planned,
        cache.prefill_checkpoints_resident,
        cache.prefill_checkpoints_published,
        cache.prefill_checkpoints_declined,
        cache.pending_release_bytes,
        cache.failed_release_bytes,
        cache.gqa_page_capacity,
        cache.gdn_slot_capacity,
        cache.draft_pages,
        cache.pending_backups,
        cache.gqa_resident_hits,
        cache.gqa_resident_tokens,
        cache.gdn_resident_hits,
        cache.gdn_resident_tokens,
        cache.backups_started,
        cache.backups_completed,
        cache.backups_failed,
        cache.backed_evictions,
        cache.unbacked_evictions,
    };
    return SGLANG_MODEL_OK;
}

int backup_pending(const SglangModelBatchSessionV1* session) {
    return static_cast<int>(session->batch.prefix_backup_pending());
}

int reset_cache(SglangModelBatchSessionV1* session, SglangErrorV1* error) {
    return run(error, [&] { session->batch.reset_prefix_cache(); });
}

int available(const SglangModelBatchSessionV1* session) {
    return static_cast<int>(session->batch.available());
}

}

const SglangModelBatchV1& batch_api() {
    static constexpr SglangModelBatchV1 api{
        .struct_size = sizeof(SglangModelBatchV1),
        .backend = backend,
        .cache_keys = cache_keys,
        .device = device,
        .cache_identity = cache_identity,
        .ar_counters = ar_counters,
        .session_create = session_create,
        .session_release = session_release,
        .admit = admit,
        .cancel = cancel,
        .poll_prefix = poll_prefix,
        .prefix_restore_waiting = prefix_restore_waiting,
        .advance = advance,
        .request_device_allocation_bytes = request_device_bytes,
        .release_retired_allocations = release_retired,
        .prefix_cache_stats = cache_stats,
        .prefix_backup_pending = backup_pending,
        .reset_prefix_cache = reset_cache,
        .available = available,
        .instance_identity = instance_identity,
    };
    return api;
}

}
