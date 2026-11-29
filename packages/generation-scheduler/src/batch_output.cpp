#include "sglang/generation_scheduler/detail/batch_abi.h"

#include <limits>
#include <span>

namespace sglang::server {
namespace {

template <typename Row>
std::shared_ptr<const DecoderTokenLogprobs> read_logprobs(const Row& input) {
    auto row = std::make_shared<DecoderTokenLogprobs>();
    row->selected = {input.selected.token_id, input.selected.value};
    row->alternatives.reserve(input.alternative_count);
    for (const auto& alternative : std::span(input.alternatives, input.alternative_count))
        row->alternatives.push_back({alternative.token_id, alternative.value});
    return row;
}

std::shared_ptr<const DecoderTokenLogprobs>
read_scheduler_logprobs(const SglangSchedulerLogprobsV1& input) {
    return (input.present != 0) ? read_logprobs(input) : nullptr;
}

void read_output_logprobs(const SglangSchedulerOutputV1& output, DecoderResult& result) {
    const auto generated = std::span(output.generated_logprobs, output.generated_logprob_count);
    for (const auto& row : generated)
        result.generated_logprobs.push_back(read_scheduler_logprobs(row));
    if (output.prompt_logprobs != nullptr) {
        auto prompt = std::make_shared<DecoderPromptLogprobs>();
        const auto rows = std::span(output.prompt_logprobs, output.prompt_logprob_count);
        prompt->reserve(rows.size());
        for (const auto& row : rows)
            prompt->push_back(read_scheduler_logprobs(row));
        result.prompt_logprobs = std::move(prompt);
    }
    if (output.label_logprobs != nullptr) {
        const auto labels = std::span(output.label_logprobs, output.label_logprob_count);
        result.label_logprobs =
            std::make_shared<const std::vector<double>>(labels.begin(), labels.end());
    }
}

}

DecoderFinishReason read_scheduler_finish(int reason) {
    switch (reason) {
    case SGLANG_SCHEDULER_LENGTH:
        return DecoderFinishReason::length;
    case SGLANG_SCHEDULER_STOP:
        return DecoderFinishReason::stop;
    case SGLANG_SCHEDULER_DISCONNECTED:
        return DecoderFinishReason::cancelled;
    case SGLANG_SCHEDULER_CONSTRAINT:
        return DecoderFinishReason::constraint;
    case SGLANG_SCHEDULER_ABORTED_REQUEST:
        return DecoderFinishReason::aborted;
    default:
        throw std::runtime_error("Invalid scheduler finish reason");
    }
}

int write_scheduler_finish(DecoderFinishReason reason) {
    switch (reason) {
    case DecoderFinishReason::length:
        return SGLANG_SCHEDULER_LENGTH;
    case DecoderFinishReason::stop:
        return SGLANG_SCHEDULER_STOP;
    case DecoderFinishReason::cancelled:
        return SGLANG_SCHEDULER_DISCONNECTED;
    case DecoderFinishReason::constraint:
        return SGLANG_SCHEDULER_CONSTRAINT;
    case DecoderFinishReason::aborted:
        return SGLANG_SCHEDULER_ABORTED_REQUEST;
    }
    throw std::runtime_error("Invalid decoder finish reason");
}

std::shared_ptr<const DecoderTokenLogprobs>
read_model_logprobs(const SglangModelTokenLogprobsV1* input) {
    return (input != nullptr) ? read_logprobs(*input) : nullptr;
}

void read_scheduler_output(const SglangSchedulerOutputV1& output, DecoderResult& result) {
    if (output.token_count != 0) {
        const auto tokens = std::span(output.tokens, output.token_count);
        result.output_token_ids.insert(result.output_token_ids.end(), tokens.begin(), tokens.end());
    }
    read_output_logprobs(output, result);
    result.cached_prompt_tokens = output.cached_prompt_tokens;
    result.mtp_drafted_tokens = output.mtp_drafted_tokens;
    result.mtp_accepted_tokens = output.mtp_accepted_tokens;
    result.mtp_rounds = output.mtp_rounds;
    if (output.final != 0)
        result.finish_reason = read_scheduler_finish(output.finish_reason);
    if (output.matched_text_stop != std::numeric_limits<std::size_t>::max())
        result.matched_text_stop = output.matched_text_stop;
}

std::uint64_t clock_ns(std::chrono::steady_clock::time_point time) {
    const auto nanos =
        std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch());
    return static_cast<std::uint64_t>(std::max(nanos.count(), std::int64_t{0}));
}

std::chrono::steady_clock::time_point time_from_ns(std::uint64_t nanos) {
    using Duration = std::chrono::nanoseconds;
    const auto maximum = static_cast<std::uint64_t>(Duration::max().count());
    return std::chrono::steady_clock::time_point(Duration(std::min(nanos, maximum)));
}

}
