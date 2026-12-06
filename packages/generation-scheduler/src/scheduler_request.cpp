#include "sglang/generation_scheduler/detail/scheduler_service.h"

#include "sglang/generation_scheduler/detail/scheduler_output.h"

#include <limits>
#include <span>
#include <thread>
#include <utility>

namespace sglang::server {
namespace {

constexpr std::uint32_t request_flags = SGLANG_SCHEDULER_INDEXED | SGLANG_SCHEDULER_STREAM |
                                        SGLANG_SCHEDULER_BUFFER_DECODE |
                                        SGLANG_SCHEDULER_ADMISSION_EVENT;
constexpr auto no_match = std::numeric_limits<std::size_t>::max();

struct RequestItem {
    RequestItem(const SglangSchedulerItemV1& source, const SchedulerService& service);

    BatchPrompt prompt;
    std::unique_ptr<BatchRequestId> control;
};

TextStopFactory text_stop_factory(const SglangSchedulerItemV1& source) {
    if (source.text_stop == nullptr)
        return {};
    return [callback = source.text_stop, context = source.text_stop_context] {
        return [callback, context](const int* tokens, int count, bool terminal,
                                   std::optional<std::size_t>& match) {
            std::size_t matched = no_match;
            const int result = callback(context, tokens, count, terminal, &matched);
            if (matched != no_match)
                match = matched;
            return result;
        };
    };
}

RequestItem::RequestItem(const SglangSchedulerItemV1& source, const SchedulerService& service) {
    if (source.options == nullptr || source.tokens == nullptr || source.token_count == 0)
        throw std::invalid_argument("Expected model options and prompt tokens");
    const std::span tokens(source.tokens, source.token_count);
    prompt.prompt.assign(tokens.begin(), tokens.end());
    prompt.options = read_model_options(*source.options);
    if (source.control != nullptr) {
        control = std::make_unique<BatchRequestId>(source.control_context, source.control);
        prompt.request_id = control.get();
    }
    prompt.model_constraint = {std::shared_ptr<void>{}, source.options->constraint};
    prompt.model_media = {std::shared_ptr<void>{}, source.media};
    prompt.expanded_tokens = source.expanded_tokens;
    prompt.native_text_stop = text_stop_factory(source);
    prompt.model_cache_keys = service.cache_keys(source.media);
}

bool has_flag(std::uint32_t flags, std::uint32_t flag) {
    return (flags & flag) != 0;
}

struct RequestEvents {
    void cancel() noexcept;
    bool cancelled() const noexcept;
    bool admitted(std::size_t cached);
    bool output(std::size_t index, const DecoderResult& result, bool final, OutputCursor& cursor);
    bool token(int token, const std::shared_ptr<const DecoderTokenLogprobs>& score);
    bool publish(std::unique_lock<std::mutex>& lock, SglangSchedulerEventV1 event);
    void finish(int status, SglangErrorV1 error) noexcept;
    SglangSchedulerEventV1 poll(std::uint32_t timeout_ms);

    std::atomic_bool interrupted{false};
    std::mutex mutex;
    std::condition_variable changed;
    OutputFrame frame;
    SglangSchedulerEventV1 pending{};
    SglangSchedulerEventV1 done{};
    SglangErrorV1 failure{};
    bool delivered = false;
};

void RequestEvents::cancel() noexcept {
    const std::scoped_lock lock(mutex);
    interrupted = true;
    changed.notify_all();
}

bool RequestEvents::cancelled() const noexcept {
    return interrupted.load();
}

bool RequestEvents::admitted(std::size_t cached) {
    std::unique_lock lock(mutex);
    return publish(lock,
                   {SGLANG_SCHEDULER_ADMITTED, SGLANG_SCHEDULER_OK, cached, nullptr, nullptr});
}

bool RequestEvents::output(std::size_t index, const DecoderResult& result, bool final,
                           OutputCursor& cursor) {
    std::unique_lock lock(mutex);
    if (cancelled())
        return false;
    frame.set(index, result, final, cursor);
    return publish(lock, {SGLANG_SCHEDULER_OUTPUT, SGLANG_SCHEDULER_OK, 0, &frame.output, nullptr});
}

bool RequestEvents::token(int token, const std::shared_ptr<const DecoderTokenLogprobs>& score) {
    std::unique_lock lock(mutex);
    if (cancelled())
        return false;
    frame.set_token(token, score);
    return publish(lock, {SGLANG_SCHEDULER_OUTPUT, SGLANG_SCHEDULER_OK, 0, &frame.output, nullptr});
}

bool RequestEvents::publish(std::unique_lock<std::mutex>& lock, SglangSchedulerEventV1 event) {
    if (cancelled())
        return false;
    pending = event;
    changed.notify_all();
    changed.wait(lock, [this] { return cancelled() || pending.kind == SGLANG_SCHEDULER_TIMEOUT; });
    return !cancelled();
}

void RequestEvents::finish(int status, SglangErrorV1 error) noexcept {
    const std::scoped_lock lock(mutex);
    failure = error;
    done = {SGLANG_SCHEDULER_DONE, status, 0, nullptr, &failure};
    changed.notify_all();
}

SglangSchedulerEventV1 RequestEvents::poll(std::uint32_t timeout_ms) {
    std::unique_lock lock(mutex);
    if (delivered) {
        pending = {};
        delivered = false;
        changed.notify_all();
    }
    changed.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this] {
        return done.kind != SGLANG_SCHEDULER_TIMEOUT ||
               (!cancelled() && pending.kind != SGLANG_SCHEDULER_TIMEOUT);
    });
    if (!cancelled() && pending.kind != SGLANG_SCHEDULER_TIMEOUT) {
        delivered = true;
        return pending;
    }
    return done;
}

}
}

namespace {

struct SchedulerSubmission {
    int slot;
    std::uint32_t flags;
};

}

struct SglangSchedulerRequestV1 {
    SglangSchedulerRequestV1(sglang::server::SchedulerService& owner, SchedulerSubmission input);
    void start(std::span<const SglangSchedulerItemV1> items, const SglangSchedulerRouteV1* route);
    void run() noexcept;
    void cancel() noexcept;
    bool scalar();
    bool indexed();

    sglang::server::SchedulerService& owner;
    int slot;
    std::uint32_t flags;
    std::vector<sglang::server::BatchPrompt> prompts;
    sglang::server::DepService::Ticket dep_ticket;
    std::vector<std::unique_ptr<sglang::server::BatchRequestId>> controls;
    sglang::server::RequestEvents events;
    std::mutex lifecycle;
    bool completed = false;
    std::jthread worker;
};

using namespace sglang::server;

SglangSchedulerRequestV1::SglangSchedulerRequestV1(SchedulerService& owner,
                                                   SchedulerSubmission input)
    : owner(owner), slot(input.slot), flags(input.flags) {
}

void SglangSchedulerRequestV1::start(std::span<const SglangSchedulerItemV1> items,
                                     const SglangSchedulerRouteV1* route) {
    prompts.reserve(items.size());
    controls.reserve(items.size());
    for (const auto& input : items) {
        RequestItem item(input, owner);
        if (route != nullptr && owner.dep() != nullptr) {
            item.prompt.data_parallel_rank = route->data_parallel_rank;
            if (route->session_id.size != 0)
                item.prompt.session_id.assign(route->session_id.data, route->session_id.size);
            if (route->cache_salt.data != nullptr)
                item.prompt.options.prefix_cache_salt.assign(route->cache_salt.data,
                                                             route->cache_salt.size);
        }
        prompts.push_back(std::move(item.prompt));
        controls.push_back(std::move(item.control));
    }
    auto* dep = owner.dep();
    if (dep != nullptr)
        dep_ticket = dep->submit(std::move(prompts));
    try {
        worker = std::jthread([this] { run(); });
    } catch (...) {
        if (dep != nullptr) {
            dep->cancel(dep_ticket);
            dep->drain(dep_ticket);
        }
        throw;
    }
}

void SglangSchedulerRequestV1::run() noexcept {
    int status = SGLANG_SCHEDULER_CANCELLED;
    SglangErrorV1 error{};
    try {
        if (!events.cancelled()) {
            const bool completed = has_flag(flags, SGLANG_SCHEDULER_INDEXED) ? indexed() : scalar();
            status = completed ? SGLANG_SCHEDULER_OK : SGLANG_SCHEDULER_CANCELLED;
        }
    } catch (...) {
        status = batch_exception(std::current_exception(), &error);
    }
    if (auto* dep = owner.dep()) {
        if (status != SGLANG_SCHEDULER_OK)
            dep->cancel(dep_ticket);
        dep->drain(dep_ticket);
    }
    {
        const std::scoped_lock lock(lifecycle);
        completed = true;
        owner.complete(slot);
    }
    events.finish(status, error);
}

void SglangSchedulerRequestV1::cancel() noexcept {
    events.cancel();
    const std::scoped_lock lock(lifecycle);
    if (!completed) {
        if (auto* dep = owner.dep())
            dep->cancel(dep_ticket);
    }
}

bool SglangSchedulerRequestV1::scalar() {
    sglang::DecoderCallbacks callbacks;
    OutputCursor cursor;
    callbacks.is_cancelled = [this] { return events.cancelled(); };
    callbacks.buffer_decode_output = has_flag(flags, SGLANG_SCHEDULER_BUFFER_DECODE);
    if (has_flag(flags, SGLANG_SCHEDULER_ADMISSION_EVENT))
        callbacks.on_prompt_admitted = [this](std::size_t cached) {
            return events.admitted(cached);
        };
    if (has_flag(flags, SGLANG_SCHEDULER_STREAM)) {
        callbacks.on_token = [this, &cursor](int token) {
            ++cursor.tokens;
            return events.token(token, nullptr);
        };
        callbacks.on_scored_token = [this, &cursor](int token, const auto& score) {
            ++cursor.tokens;
            ++cursor.scores;
            return events.token(token, score);
        };
    }
    const auto result = [&, dep = owner.dep()] {
        if (dep)
            return dep->consume(dep_ticket, callbacks);
        const auto& input = prompts.front();
        return owner.engine().generate(slot, input.prompt, input.options, callbacks, {},
                                       input.expanded_tokens, input.request_id, &input);
    }();
    if (result.finish_reason == sglang::DecoderFinishReason::cancelled)
        return false;
    return events.output(0, result, true, cursor);
}

bool SglangSchedulerRequestV1::indexed() {
    BatchCallbacks callbacks;
    auto* dep = owner.dep();
    std::vector<OutputCursor> cursors(dep != nullptr ? dep_ticket.size() : prompts.size());
    callbacks.is_cancelled = [this] { return events.cancelled(); };
    callbacks.buffer_decode_output = has_flag(flags, SGLANG_SCHEDULER_BUFFER_DECODE);
    if (has_flag(flags, SGLANG_SCHEDULER_ADMISSION_EVENT))
        callbacks.on_admitted = [this] { return events.admitted(0); };
    callbacks.on_output = [this, &cursors](std::size_t index, const sglang::DecoderResult& result,
                                           bool final) {
        if (!final && !has_flag(flags, SGLANG_SCHEDULER_STREAM))
            return true;
        return events.output(index, result, final, cursors[index]);
    };
    if (dep != nullptr)
        return dep->consume_batch(dep_ticket, callbacks);
    return owner.engine().generate_batch(slot, prompts, callbacks).has_value();
}

namespace sglang::server {

namespace {

void validate_model_items(const SchedulerService& owner,
                          std::span<const SglangSchedulerItemV1> items) {
    for (const auto& item : items) {
        const bool opaque = item.media != nullptr ||
                            (item.options != nullptr && item.options->constraint != nullptr);
        if ((opaque || item.model_instance != nullptr) &&
            item.model_instance != owner.model_instance()) {
            throw std::invalid_argument("Opaque request handles belong to another model instance");
        }
    }
}

}

int submit_scheduler_request(void* context, int32_t slot, const SglangSchedulerItemV1* items,
                             std::size_t count, std::uint32_t flags,
                             SglangSchedulerRequestV1** receipt, SglangErrorV1* error) noexcept {
    return submit_routed_scheduler_request(context, slot, items, count, flags, nullptr, receipt,
                                           error);
}

int submit_routed_scheduler_request(void* context, int32_t slot, const SglangSchedulerItemV1* items,
                                    std::size_t count, std::uint32_t flags,
                                    const SglangSchedulerRouteV1* route,
                                    SglangSchedulerRequestV1** receipt,
                                    SglangErrorV1* error) noexcept {
    if (context == nullptr || items == nullptr || receipt == nullptr || count == 0 ||
        count > decoder_batch_max_lanes || (flags & ~request_flags) != 0 ||
        (!has_flag(flags, SGLANG_SCHEDULER_INDEXED) && count != 1)) {
        set_batch_error(error, "Invalid generation scheduler submission");
        return SGLANG_SCHEDULER_INVALID;
    }
    *receipt = nullptr;
    auto& owner = *static_cast<SchedulerService*>(context);
    try {
        const std::span inputs(items, count);
        validate_model_items(owner, inputs);
        if (owner.dep() != nullptr && route != nullptr &&
            ((route->session_id.size != 0 && route->session_id.data == nullptr) ||
             (route->cache_salt.size != 0 && route->cache_salt.data == nullptr) ||
             route->cache_salt.size > decoder_prefix_max_salt_bytes))
            throw std::invalid_argument("Invalid DEP route strings");
        auto request =
            std::make_unique<SglangSchedulerRequestV1>(owner, SchedulerSubmission{slot, flags});
        owner.begin(slot);
        try {
            request->start(inputs, route);
        } catch (...) {
            owner.complete(slot);
            throw;
        }
        *receipt = request.release();
        return SGLANG_SCHEDULER_OK;
    } catch (const CacheResetUnavailable& unavailable) {
        set_batch_error(error, unavailable.what());
        return SGLANG_SCHEDULER_UNAVAILABLE;
    } catch (...) {
        return batch_exception(std::current_exception(), error);
    }
}

int poll_scheduler_request(SglangSchedulerRequestV1* receipt, std::uint32_t timeout_ms,
                           SglangSchedulerEventV1* event, SglangErrorV1* error) noexcept {
    if (receipt == nullptr || event == nullptr) {
        set_batch_error(error, "Invalid generation scheduler poll");
        return SGLANG_SCHEDULER_INVALID;
    }
    try {
        *event = receipt->events.poll(timeout_ms);
        return SGLANG_SCHEDULER_OK;
    } catch (...) {
        return batch_exception(std::current_exception(), error);
    }
}

void cancel_scheduler_request(SglangSchedulerRequestV1* receipt) noexcept {
    if (receipt != nullptr)
        receipt->cancel();
}

void release_scheduler_request(SglangSchedulerRequestV1* receipt) noexcept {
    const std::unique_ptr<SglangSchedulerRequestV1> request(receipt);
    cancel_scheduler_request(receipt);
}

}
