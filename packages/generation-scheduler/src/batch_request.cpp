#include "sglang/server/batch_request.h"

#include <utility>

namespace sglang::server {

int BatchTopology::device_count() const noexcept {
    return dp_size * tp_size * pp_size;
}

BatchRequestId::BatchRequestId(std::string value) : value(std::move(value)) {
}

BatchRequestId::BatchRequestId(void* context, int (*control)(void*, int32_t))
    : context_(context), control_(control) {
}

bool BatchRequestId::dispatch() {
    if (control_ != nullptr)
        return control_(context_, SGLANG_SCHEDULER_DISPATCH) != 0;
    auto expected = State::waiting;
    return state_.compare_exchange_strong(expected, State::dispatched);
}

bool BatchRequestId::abort(bool dispatched_only) {
    auto expected = state_.load();
    while (expected == State::dispatched || (!dispatched_only && expected == State::waiting)) {
        const auto target =
            expected == State::waiting ? State::aborted_waiting : State::aborted_running;
        if (state_.compare_exchange_weak(expected, target)) {
            return true;
        }
    }
    return false;
}

bool BatchRequestId::claim_completion() {
    if (control_ != nullptr)
        return control_(context_, SGLANG_SCHEDULER_CLAIM_COMPLETION) != 0;
    auto expected = State::dispatched;
    return state_.compare_exchange_strong(expected, State::finishing);
}

bool BatchRequestId::finish() {
    if (control_ != nullptr)
        return control_(context_, SGLANG_SCHEDULER_FINISH) != 0;
    auto expected = state_.load();
    while (expected == State::dispatched || expected == State::finishing) {
        if (state_.compare_exchange_weak(expected, State::finished))
            return true;
    }
    return false;
}

void BatchRequestId::finish_abort() {
    if (control_ != nullptr) {
        control_(context_, SGLANG_SCHEDULER_FINISH_ABORT);
        return;
    }
    const auto state = state_.load();
    state_.store(state == State::aborted_waiting ? State::finished_waiting_abort
                                                 : State::finished_running_abort);
}

bool BatchRequestId::finished() const {
    const auto state = state_.load();
    return state == State::finished || state == State::finished_waiting_abort ||
           state == State::finished_running_abort;
}

bool BatchRequestId::aborted() const {
    if (control_ != nullptr)
        return control_(context_, SGLANG_SCHEDULER_ABORTED) != 0;
    const auto state = state_.load();
    return state == State::aborted_waiting || state == State::aborted_running ||
           state == State::finished_waiting_abort || state == State::finished_running_abort;
}

bool BatchRequestId::aborted_waiting() const {
    if (control_ != nullptr)
        return control_(context_, SGLANG_SCHEDULER_ABORTED_WAITING) != 0;
    const auto state = state_.load();
    return state == State::aborted_waiting || state == State::finished_waiting_abort;
}

int BatchRequestId::control(void* context, int32_t operation) noexcept {
    auto& id = *static_cast<BatchRequestId*>(context);
    switch (operation) {
    case SGLANG_SCHEDULER_DISPATCH:
        return static_cast<int>(id.dispatch());
    case SGLANG_SCHEDULER_CLAIM_COMPLETION:
        return static_cast<int>(id.claim_completion());
    case SGLANG_SCHEDULER_FINISH:
        return static_cast<int>(id.finish());
    case SGLANG_SCHEDULER_FINISH_ABORT:
        id.finish_abort();
        return 1;
    case SGLANG_SCHEDULER_ABORTED:
        return static_cast<int>(id.aborted());
    case SGLANG_SCHEDULER_ABORTED_WAITING:
        return static_cast<int>(id.aborted_waiting());
    default:
        return 0;
    }
}

std::size_t BatchPrompt::prompt_tokens() const {
    return legacy_media || model_media ? expanded_tokens : prompt.size();
}

}
