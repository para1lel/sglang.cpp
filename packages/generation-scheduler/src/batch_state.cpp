#include "sglang/server/detail/batch_service_state.h"

#include <algorithm>
#include <utility>

namespace sglang::server {

void IndexedAdmission::wait(int owner, SlotMask slots) {
    auto& entry = waiting_[owner];
    if (entry.ticket == 0) {
        entry.ticket = ++last_ticket_;
    }
    entry.slots = static_cast<std::uint32_t>(slots);
    entry.eligible_until = Clock::time_point::max();
}

bool IndexedAdmission::can_claim(int owner, Lane slot, Clock::time_point now) const {
    const auto ticket = waiting_[owner].ticket;
    const auto bit = std::uint32_t{1} << static_cast<unsigned>(slot);
    return std::ranges::none_of(waiting_, [&](const auto& entry) {
        return (entry.slots & bit) != 0 && entry.ticket < ticket && now < entry.eligible_until;
    });
}

void IndexedAdmission::claimed(int owner, Lane slot) {
    auto& entry = waiting_[owner];
    entry.slots &= ~(std::uint32_t{1} << static_cast<unsigned>(slot));
    entry.ticket = ++last_ticket_;
}

void IndexedAdmission::poll(int owner, Clock::time_point deadline) {
    waiting_[owner].eligible_until = deadline;
}

void IndexedAdmission::pause(int owner) {
    waiting_[owner].slots = 0;
}

void IndexedAdmission::finish(int owner) {
    waiting_[owner] = Entry{};
}

bool OutputMailbox::empty() const {
    return size == 0;
}

bool OutputMailbox::full() const {
    return size == steps.size();
}

const DecoderBatchStep& OutputMailbox::front() const {
    return steps[head];
}

void OutputMailbox::push(const DecoderBatchStep& step) {
    steps[(head + size) % steps.size()] = step;
    ++size;
}

void OutputMailbox::pop() {
    head = (head + 1) % steps.size();
    --size;
}

bool emit_step(const DecoderBatchStep& step, const DecoderCallbacks& callbacks,
               DecoderResult& result) {
    if (step.prompt_logprobs) {
        result.prompt_logprobs = step.prompt_logprobs;
    }
    if (step.label_logprobs) {
        result.label_logprobs = step.label_logprobs;
    }
    if (!step.token)
        return true;
    result.mtp_rounds += static_cast<std::size_t>(step.mtp_drafted_tokens != 0);
    result.mtp_drafted_tokens += step.mtp_drafted_tokens;
    const auto emit = [&](int token, const auto& logprobs, bool accepted) {
        result.output_token_ids.push_back(token);
        if (logprobs) {
            result.generated_logprobs.push_back(logprobs);
        }
        result.mtp_accepted_tokens += accepted;
        if (logprobs && callbacks.on_scored_token) {
            return callbacks.on_scored_token(token, logprobs);
        }
        return !callbacks.on_token || callbacks.on_token(token);
    };
    if (!emit(*step.token, step.generated_logprobs, step.mtp_accepted_tokens > 0)) {
        return false;
    }
    for (int index = 0; index < step.extra_token_count; ++index) {
        if (callbacks.is_cancelled && callbacks.is_cancelled()) {
            return false;
        }
        if (!emit(step.extra_tokens[index], step.extra_generated_logprobs[index],
                  index + 1 < step.mtp_accepted_tokens)) {
            return false;
        }
    }
    return true;
}

namespace batch_service_detail {

Job::Job() = default;

Job::~Job() {
    if (restore_join)
        restore_join->fail();
}

void Job::set_text_stop(const TextStopFactory& factory) {
    if (!factory)
        return;
    text_stop = factory();
    options.text_stop = [this](const int* ids, int count, bool terminal) {
        return text_stop(ids, count, terminal, matched_text_stop);
    };
}

bool Job::aborted() const {
    return (request_id != nullptr) && request_id->aborted();
}

bool Job::discard_deferred_store() const {
    return admitted && prefix_pending && !prefix_operation.valid() && (cancelled || aborted());
}

bool Job::has_output() const {
    return !pending.empty() && !(output_overlapped && aborted());
}

bool Job::awaiting_capacity() const {
    return admission_retry_at != Clock::time_point{} && !cancelled && !aborted();
}

bool Job::can_overlap_mtp_output() const {
    return options.mtp_steps > 0 && buffer_decode_output && output_started;
}

bool Job::ready(bool buffered, bool capacity_blocked) const {
    return !prefix_pending &&
           (cancelled || aborted() ||
            ((!capacity_blocked || admitted) && !cache_reading &&
             (admission_retry_at == Clock::time_point{} || Clock::now() >= admission_retry_at) &&
             (buffered || can_overlap_mtp_output() ? !pending.full() : pending.empty())));
}

bool Job::can_buffer(bool per_token) const {
    const bool eligible =
        options.mtp_steps > 0
            ? per_token && !options.requires_target_only() && !options.label_token_ids &&
                  !options.score_prompt && options.generated_top_logprobs < 0
            : prompt.size() >= decoder_batch_max_step_tokens && !options.samples();
    return eligible && media.empty() && !model_media && !options.constraint && !model_constraint &&
           !options.eager && options.top_logits == 0;
}

bool BatchService::State::decode_cohort_ready(bool buffered, bool require_all) const {
    if (!cuda_graphs || mtp_steps != 0 || max_active < mailbox_min_lanes)
        return false;
    int live = 0;
    int ready = 0;
    for (const auto& job : jobs) {
        if (!job)
            continue;
        if (job->cancelled || job->aborted() || !job->prefill_completed ||
            (buffered && (!job->buffer_decode_output || !job->output_started)))
            return false;
        ++live;
        ready += static_cast<int>(job->ready(buffered));
    }
    if (live == decoder_batch_max_lanes)
        return ready >= wide_decode_min_ready;
    return buffered && live >= mailbox_min_lanes && ready >= (require_all ? live : 1);
}

bool BatchService::State::prefix_ready(const Job& job) const {
    if (!job.prefix_pending)
        return false;
    if (job.prefix_restore_retry_at != Clock::time_point{}) {
        return job.cancelled || job.aborted() || Clock::now() >= job.prefix_restore_retry_at;
    }
    if (!job.prefix_operation.valid()) {
        return job.discard_deferred_store() || (lmcache && lmcache->store_capacity());
    }
    return job.prefix_operation.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

bool BatchService::State::poll_batch_connection(std::unique_lock<std::mutex>& lock, int owner,
                                                const BatchCallbacks& callbacks, bool announced) {
    const bool poll_stream = announced && callbacks.on_stream_poll;
    if (!callbacks.is_cancelled && !poll_stream)
        return true;
    indexed_admission.poll(owner, Clock::now() + disconnect_poll);
    lock.unlock();
    const bool connected = (!callbacks.is_cancelled || !callbacks.is_cancelled()) &&
                           (!poll_stream || callbacks.on_stream_poll());
    lock.lock();
    return connected;
}

bool BatchService::State::announce_batch(std::unique_lock<std::mutex>& lock, int owner,
                                         const std::vector<BatchPrompt>& prompts,
                                         const BatchCallbacks& callbacks, const BatchJobs& active,
                                         bool& announced) {
    if (announced || !callbacks.on_admitted)
        return true;
    bool admitted = false;
    for (const auto& item : active) {
        if (item.job && item.job->error)
            std::rethrow_exception(item.job->error);
        admitted = admitted || (item.job && item.job->admitted);
    }
    const auto all_aborted = [&] {
        return std::ranges::all_of(prompts, [](const auto& prompt) {
            return prompt.request_id != nullptr && prompt.request_id->aborted();
        });
    };
    if (!admitted && !all_aborted())
        return true;
    indexed_admission.pause(owner);
    lock.unlock();
    announced = callbacks.on_admitted();
    lock.lock();
    return announced;
}

bool BatchService::State::write_batch_output(std::unique_lock<std::mutex>& lock, int owner,
                                             const BatchCallbacks& callbacks, std::size_t index,
                                             const DecoderResult& result, bool terminal) {
    if (!callbacks.on_output)
        return true;
    indexed_admission.pause(owner);
    lock.unlock();
    const bool written = callbacks.on_output(index, result, terminal);
    lock.lock();
    return written;
}
}
}
