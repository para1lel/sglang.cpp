#include "sglang/generation_scheduler/detail/scheduler_output.h"

#include <limits>
#include <span>

namespace sglang::server {
namespace {

constexpr auto no_match = std::numeric_limits<std::size_t>::max();
constexpr SglangSchedulerLogprobsV1 empty_score{};
constexpr double empty_label = 0;

void add_score(const DecoderTokenLogprobs* row, std::vector<SglangSchedulerLogprobsV1>& rows,
               std::vector<SglangSchedulerLogprobV1>& alternatives) {
    if (row == nullptr) {
        rows.push_back({});
        return;
    }
    rows.push_back({
        {row->selected.token_id, row->selected.value},
        nullptr,
        row->alternatives.size(),
        1,
    });
    for (const auto& score : row->alternatives)
        alternatives.push_back({score.token_id, score.value});
}

void set_alternatives(std::vector<SglangSchedulerLogprobsV1>& rows,
                      const std::vector<SglangSchedulerLogprobV1>& alternatives,
                      std::size_t& offset) {
    for (auto& row : rows) {
        if (row.alternative_count != 0) {
            row.alternatives = alternatives.data() + offset;
            offset += row.alternative_count;
        }
    }
}

void set_scores(OutputFrame& frame, const DecoderResult& result, OutputCursor& cursor) {
    frame.scores.clear();
    frame.prompt_scores.clear();
    frame.alternatives.clear();
    for (const auto& row : std::span(result.generated_logprobs).subspan(cursor.scores))
        add_score(row.get(), frame.scores, frame.alternatives);
    cursor.scores = result.generated_logprobs.size();
    auto& output = frame.output;
    if (result.prompt_logprobs && result.prompt_logprobs != cursor.prompt) {
        cursor.prompt = result.prompt_logprobs;
        for (const auto& row : *cursor.prompt)
            add_score(row.get(), frame.prompt_scores, frame.alternatives);
        output.prompt_logprobs =
            frame.prompt_scores.empty() ? &empty_score : frame.prompt_scores.data();
        output.prompt_logprob_count = frame.prompt_scores.size();
    }
    if (result.label_logprobs && result.label_logprobs != cursor.labels) {
        cursor.labels = result.label_logprobs;
        frame.labels = cursor.labels;
        output.label_logprobs = frame.labels->empty() ? &empty_label : frame.labels->data();
        output.label_logprob_count = frame.labels->size();
    }
    std::size_t offset = 0;
    set_alternatives(frame.scores, frame.alternatives, offset);
    set_alternatives(frame.prompt_scores, frame.alternatives, offset);
    output.generated_logprobs = frame.scores.data();
    output.generated_logprob_count = frame.scores.size();
}

}

void OutputFrame::set(std::size_t index, const DecoderResult& result, bool final,
                      OutputCursor& cursor) {
    output = {};
    output.index = index;
    if (cursor.tokens < result.output_token_ids.size()) {
        const auto delta = std::span(result.output_token_ids).subspan(cursor.tokens);
        tokens.assign(delta.begin(), delta.end());
        output.tokens = tokens.data();
        output.token_count = tokens.size();
    }
    cursor.tokens = result.output_token_ids.size();
    output.final = static_cast<int32_t>(final);
    output.finish_reason = write_scheduler_finish(result.finish_reason);
    output.cached_prompt_tokens = result.cached_prompt_tokens;
    output.matched_text_stop = result.matched_text_stop.value_or(no_match);
    output.mtp_drafted_tokens = result.mtp_drafted_tokens;
    output.mtp_accepted_tokens = result.mtp_accepted_tokens;
    output.mtp_rounds = result.mtp_rounds;
    set_scores(*this, result, cursor);
}

void OutputFrame::set_token(int token, const std::shared_ptr<const DecoderTokenLogprobs>& score) {
    output = {};
    output.matched_text_stop = no_match;
    tokens.assign(1, token);
    output.tokens = tokens.data();
    output.token_count = 1;
    if (score) {
        scores.clear();
        alternatives.clear();
        add_score(score.get(), scores, alternatives);
        std::size_t offset = 0;
        set_alternatives(scores, alternatives, offset);
        output.generated_logprobs = scores.data();
        output.generated_logprob_count = scores.size();
    }
}

}
