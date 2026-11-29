#include "sglang/model_qwen_decoder/detail/plugin/model_batch.h"

#include <algorithm>
#include <array>
#include <span>

namespace sglang::model_qwen {
namespace {

int32_t finish(std::optional<DecoderFinishReason> reason) {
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
    throw std::logic_error("Invalid model finish reason");
}

struct LogprobView {
    std::array<SglangModelLogprobV1, decoder_max_generated_top_logprobs> alternatives{};
    SglangModelTokenLogprobsV1 value{};

    const SglangModelTokenLogprobsV1* make(const DecoderTokenLogprobs* score) {
        if (score == nullptr) {
            return nullptr;
        }
        const auto count = score->alternatives.size();
        if (count > alternatives.size()) {
            throw std::logic_error("Invalid model logprob alternative count");
        }
        std::ranges::transform(score->alternatives, alternatives.begin(), [](const auto& entry) {
            return SglangModelLogprobV1{entry.token_id, entry.value};
        });
        value = {{score->selected.token_id, score->selected.value}, alternatives.data(), count};
        return &value;
    }
};

struct PromptLogprobViews {
    explicit PromptLogprobViews(const DecoderPromptLogprobs* scores);

    std::vector<LogprobView> storage;
    std::vector<const SglangModelTokenLogprobsV1*> views;
    const SglangModelTokenLogprobsV1* empty = nullptr;
    const SglangModelTokenLogprobsV1* const* data = nullptr;
};

PromptLogprobViews::PromptLogprobViews(const DecoderPromptLogprobs* scores) {
    if (scores == nullptr) {
        return;
    }
    storage.resize(scores->size());
    views.reserve(scores->size());
    for (const auto& score : *scores) {
        views.push_back(storage[views.size()].make(score.get()));
    }
    data = views.empty() ? &empty : views.data();
}

int deliver_step(const DecoderBatchStep& step, int slot, SglangModelStepSinkV1 sink, void* output) {
    LogprobView selected;
    std::array<LogprobView, decoder_batch_max_mtp_steps> extra_storage{};
    std::array<const SglangModelTokenLogprobsV1*, decoder_batch_max_mtp_steps> extra{};
    for (int index = 0; index < step.extra_token_count; ++index) {
        extra[index] = extra_storage[index].make(step.extra_generated_logprobs[index].get());
    }
    const PromptLogprobViews prompt(step.prompt_logprobs.get());
    const double empty_label = 0;
    const auto* labels = step.label_logprobs.get();
    const auto* label_values = labels != nullptr ? labels->data() : nullptr;
    if (labels != nullptr && labels->empty())
        label_values = &empty_label;
    const SglangModelStepV1 result{
        .token = step.token.value_or(-1),
        .finish_reason = finish(step.finish_reason),
        .decode = static_cast<int32_t>(step.decode),
        .mtp_drafted_tokens = step.mtp_drafted_tokens,
        .mtp_accepted_tokens = step.mtp_accepted_tokens,
        .mtp_replayed_rows = step.mtp_replayed_rows,
        .mtp_boundary = static_cast<int32_t>(step.mtp_boundary),
        .extra_tokens = {step.extra_tokens.data(), static_cast<size_t>(step.extra_token_count)},
        .sampling_failed = static_cast<int32_t>(step.sampling_failed),
        .constraint_failed = static_cast<int32_t>(step.constraint_failed),
        .mtp_verified_rows = step.mtp_verified_rows,
        .generated_logprobs = selected.make(step.generated_logprobs.get()),
        .extra_generated_logprobs = extra.data(),
        .prompt_logprobs = prompt.data,
        .prompt_logprob_count = prompt.views.size(),
        .label_logprobs = label_values,
        .label_logprob_count = (labels != nullptr) ? labels->size() : 0,
        .prefix_pending = static_cast<int32_t>(step.prefix_pending),
    };
    return sink(output, slot, &result);
}

void fill_stats(SglangModelStepStatsV1& output, const DecoderBatchStepStats& result) {
    const auto count = std::min(output.prefill_row_capacity, result.prefill_rows.size());
    std::copy_n(result.prefill_rows.begin(), count, output.prefill_rows);
    output.prefill_workspace_bytes = result.prefill_workspace_bytes;
    output.graph_slots = result.graph_slots;
    output.peak_request_bytes = result.peak_request_bytes;
    output.verification_lanes = result.verification_lanes;
    output.verification_rows = result.verification_rows;
    output.sampling_workspace_bytes = result.sampling_workspace_bytes;
    output.constraint_workspace_bytes = result.constraint_workspace_bytes;
    output.target_rows = result.target_rows;
    output.verification_graph_slots = result.verification_graph_slots;
    output.layerwise_prefill_groups = result.layerwise_prefill_groups;
    output.layerwise_prefill_rows = result.layerwise_prefill_rows;
}

std::array<bool, decoder_batch_max_lanes>
select_slots(uint64_t mask, std::span<const int32_t> priority, int lanes) {
    std::array<bool, decoder_batch_max_lanes> selected{};
    uint64_t seen = 0;
    for (const int slot : priority) {
        if (slot < 0 || slot >= lanes) {
            throw std::invalid_argument("Model step priority contains an invalid slot");
        }
        const auto bit = uint64_t{1} << static_cast<unsigned int>(slot);
        if ((seen & bit) != 0) {
            throw std::invalid_argument("Model step priority contains a duplicate slot");
        }
        seen |= bit;
        selected[slot] = (mask & bit) != 0;
    }
    if ((mask & seen) != mask) {
        throw std::invalid_argument("Model step priority omits a selected slot");
    }
    return selected;
}

}

int advance(SglangModelBatchSessionV1* session, uint64_t mask, const int32_t* priority,
            size_t priority_count, SglangModelStepSinkV1 sink, void* output,
            SglangModelStepStatsV1* stats, SglangErrorV1* error) {
    try {
        if ((priority_count != 0 && priority == nullptr) ||
            priority_count > static_cast<size_t>(session->lanes)) {
            throw std::invalid_argument("Invalid model step priority");
        }
        const std::span order(priority, priority_count);
        const auto selected = select_slots(mask, order, session->lanes);
        const decoder::CudaExecutionScope execution(session->owner.providers.execution);
        const decoder::SequenceCacheScope cache(session->owner.providers.cache);
        DecoderBatchStepStats measured{};
        const auto steps = session->batch.advance_chunked(selected, order,
                                                          (stats != nullptr) ? &measured : nullptr);
        if (stats != nullptr) {
            fill_stats(*stats, measured);
        }
        for (int slot = 0; slot < session->lanes; ++slot) {
            if (selected[slot] && deliver_step(steps[slot], slot, sink, output) != 0) {
                return delivery(1, error);
            }
        }
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

}
