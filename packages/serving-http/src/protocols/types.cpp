#include "sglang/serving_http/types.h"
#include "sglang/serving_http/engine_client.h"
#include "sglang/serving_http/text_stop.h"

namespace sglang::serving_http {

bool DecoderOptions::samples() const {
    return temperature >= 1e-6 && top_k != 1;
}

bool DecoderOptions::stops_at(int token) const {
    return !ignore_eos && (stop_token_id == token || additional_stop_token_ids.count(token) != 0);
}

DecoderSamplingError::DecoderSamplingError()
    : std::runtime_error("Sampled logits must contain a finite score and no NaN or +inf") {
}

DecoderConstraintError::DecoderConstraintError()
    : std::runtime_error("Constrained selection did not produce a valid token") {
}

DecoderCapacityError::DecoderCapacityError(const char* message, bool retryable)
    : std::runtime_error(message), retryable_(retryable) {
}

DecoderCapacityError::DecoderCapacityError(const DecoderCapacityError&) = default;
DecoderCapacityError::DecoderCapacityError(DecoderCapacityError&&) noexcept = default;
DecoderCapacityError::~DecoderCapacityError() = default;

bool DecoderCapacityError::retryable() const noexcept {
    return retryable_;
}

BatchRequestId::BatchRequestId(std::string v) : value(std::move(v)) {
}

bool BatchRequestId::dispatch() {
    auto e = State::waiting;
    return state_.compare_exchange_strong(e, State::dispatched);
}

bool BatchRequestId::abort(bool dispatched_only) {
    auto e = state_.load();
    while (e == State::dispatched || (!dispatched_only && e == State::waiting)) {
        if (state_.compare_exchange_weak(e, e == State::waiting ? State::aborted_waiting
                                                                : State::aborted_running))
            return true;
    }
    return false;
}

bool BatchRequestId::claim_completion() {
    auto e = State::dispatched;
    return state_.compare_exchange_strong(e, State::finishing);
}

bool BatchRequestId::finish() {
    auto e = state_.load();
    while (e == State::dispatched || e == State::finishing) {
        if (state_.compare_exchange_weak(e, State::finished))
            return true;
    }
    return false;
}

void BatchRequestId::finish_abort() {
    state_.store(state_.load() == State::aborted_waiting ? State::finished_waiting_abort
                                                         : State::finished_running_abort);
}

bool BatchRequestId::finished() const {
    const auto s = state_.load();
    return s == State::finished || s == State::finished_waiting_abort ||
           s == State::finished_running_abort;
}

bool BatchRequestId::aborted() const {
    const auto s = state_.load();
    return s == State::aborted_waiting || s == State::aborted_running ||
           s == State::finished_waiting_abort || s == State::finished_running_abort;
}

bool BatchRequestId::aborted_waiting() const {
    const auto s = state_.load();
    return s == State::aborted_waiting || s == State::finished_waiting_abort;
}

std::size_t BatchPrompt::prompt_tokens() const {
    return model_media ? expanded_tokens : prompt.size();
}

TextStopFactory make_native_text_stop(std::shared_ptr<const NativeTextStops> stops) {
    if (!stops)
        return {};
    return [stops = std::move(stops)] {
        const std::shared_ptr<const TextStops> pat(stops, &stops->stops);
        return [stops, stop = TokenTextStop(pat)](const int* tok, int n, bool term,
                                                  std::optional<std::size_t>& m) mutable {
            return stop.match_native(*stops->tokenizer, tok, n, term, m);
        };
    };
}

}
