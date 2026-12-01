#include "sglang/generation_scheduler/detail/dep_state.h"

#include "sglang/server/detail/output_mailbox.h"

#include <algorithm>
#include <utility>

namespace sglang::server {
namespace {

constexpr auto disconnect_poll = std::chrono::milliseconds(10);

bool connected(const std::function<bool()>& cancelled, const std::function<bool()>& stream_poll,
               bool announced) {
    return (!cancelled || !cancelled()) && (!announced || !stream_poll || stream_poll());
}

bool collect_step(const DepStep& step, const DecoderCallbacks& callbacks, DecoderResult& result) {
    return emit_step(step.output, callbacks, result) && emit_step(step.overflow, callbacks, result);
}

void complete_output(const DepService::Job& job, DecoderFinishReason finish,
                     DecoderResult& result) {
    result.finish_reason = finish;
    if (finish == DecoderFinishReason::stop)
        result.matched_text_stop = job.matched_stop;
}

enum class Delivery { waiting, progressed, complete, cancelled };

Delivery deliver(DepService::Job& job, DecoderResult& result, bool delivered, std::size_t index,
                 const BatchCallbacks& callbacks, std::unique_lock<std::mutex>& lock,
                 std::condition_variable& changed) {
    if (job.error)
        std::rethrow_exception(job.error);
    const auto finish = job.finish;
    if (finish == DecoderFinishReason::cancelled)
        return Delivery::cancelled;
    if (delivered || (!job.pending && !finish))
        return Delivery::waiting;
    auto step = std::exchange(job.pending, std::nullopt);
    result.cached_prompt_tokens = job.hit;
    if (finish)
        complete_output(job, *finish, result);
    changed.notify_all();
    lock.unlock();
    const DecoderCallbacks collect_only;
    if (step)
        collect_step(*step, collect_only, result);
    const bool keep =
        !callbacks.on_output || callbacks.on_output(index, result, finish.has_value());
    lock.lock();
    if (!keep)
        return Delivery::cancelled;
    return finish ? Delivery::complete : Delivery::progressed;
}

}

DecoderResult DepService::consume(const Ticket& ticket, const DecoderCallbacks& callbacks) {
    auto& state = *state_;
    auto& job = *ticket.front();
    DecoderResult result;
    const auto& announce = callbacks.on_prompt_admitted;
    bool announced = !announce && !callbacks.on_admitted;
    std::unique_lock lock(state.mutex);
    while (true) {
        const bool should_announce = !announced && job.admitted && !job.error;
        result.cached_prompt_tokens = job.hit;
        lock.unlock();
        if (!connected(callbacks.is_cancelled, callbacks.on_stream_poll, announced) ||
            (should_announce &&
             !(announce ? announce(result.cached_prompt_tokens) : callbacks.on_admitted()))) {
            result.finish_reason = DecoderFinishReason::cancelled;
            return result;
        }
        announced = announced || should_announce;
        lock.lock();
        if (job.error)
            std::rethrow_exception(job.error);
        if (!announced && job.admitted)
            continue;
        if (job.pending) {
            const auto step = std::move(*job.pending);
            job.pending.reset();
            state.changed.notify_all();
            lock.unlock();
            if (!collect_step(step, callbacks, result)) {
                result.finish_reason = DecoderFinishReason::cancelled;
                return result;
            }
            lock.lock();
            continue;
        }
        if (const auto finish = job.finish) {
            complete_output(job, *finish, result);
            return result;
        }
        state.changed.wait_for(lock, disconnect_poll);
    }
}

bool DepService::consume_batch(const Ticket& ticket, const BatchCallbacks& callbacks) {
    auto& state = *state_;
    std::vector<DecoderResult> results(ticket.size());
    std::vector<bool> delivered(ticket.size());
    std::size_t completed = 0;
    bool announced = !callbacks.on_admitted;
    std::unique_lock lock(state.mutex);
    while (completed != ticket.size()) {
        for (const auto& job : ticket) {
            if (job->error)
                std::rethrow_exception(job->error);
        }
        const bool should_announce =
            !announced &&
            (std::ranges::any_of(ticket, [](const auto& job) { return job->admitted; }) ||
             std::ranges::all_of(ticket, [](const auto& job) { return job->finish.has_value(); }));
        lock.unlock();
        if (!connected(callbacks.is_cancelled, callbacks.on_stream_poll, announced) ||
            (should_announce && !callbacks.on_admitted()))
            return false;
        announced = announced || should_announce;
        lock.lock();
        bool progressed = false;
        for (std::size_t index = 0; announced && index < ticket.size(); ++index) {
            const auto status = deliver(*ticket[index], results[index], delivered[index], index,
                                        callbacks, lock, state.changed);
            if (status == Delivery::cancelled)
                return false;
            progressed |= status != Delivery::waiting;
            if (status == Delivery::complete) {
                delivered[index] = true;
                ++completed;
            }
        }
        if (!progressed)
            state.changed.wait_for(lock, disconnect_poll);
    }
    return true;
}

}
