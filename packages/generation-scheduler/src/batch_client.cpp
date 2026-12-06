#include "sglang/server/batch_client.h"

#include "sglang/generation_scheduler/detail/batch_abi.h"

#include <cstddef>
#include <limits>
#include <span>
#include <utility>

namespace sglang::server {
namespace {

constexpr auto no_match = std::numeric_limits<std::size_t>::max();
constexpr std::uint32_t disconnect_poll_ms = 10;

int dispatch_text_stop(void* context, const int32_t* tokens, int32_t count, int32_t terminal,
                       std::size_t* matched) noexcept;

struct ItemView {
    ItemView(const BatchPrompt& prompt, const void* model_instance);

    ModelOptionView options;
    TextStopMatch text_stop;
    std::exception_ptr failure;
    SglangSchedulerItemV1 item{};
};

ItemView::ItemView(const BatchPrompt& prompt, const void* model_instance)
    : options(prompt.options, prompt.model_constraint.get()) {
    if (prompt.legacy_media)
        throw std::invalid_argument("Expected opaque model media for scheduled generation");
    const auto factory = prompt.native_text_stop ? prompt.native_text_stop
                                                 : make_native_text_stop(prompt.text_stops);
    if (factory) {
        text_stop = factory();
    } else if (prompt.options.text_stop) {
        text_stop = [stop = prompt.options.text_stop](const int* tokens, int count, bool terminal,
                                                      std::optional<std::size_t>&) {
            return stop(tokens, count, terminal);
        };
    }
    item = {
        prompt.prompt.data(),
        prompt.prompt.size(),
        &options.value,
        prompt.model_media.get(),
        prompt.expanded_tokens,
        prompt.request_id,
        (prompt.request_id != nullptr) ? BatchRequestId::control : nullptr,
        this,
        text_stop ? dispatch_text_stop : nullptr,
        model_instance,
    };
}

int dispatch_text_stop(void* context, const int32_t* tokens, int32_t count, int32_t terminal,
                       std::size_t* matched) noexcept {
    auto& item = *static_cast<ItemView*>(context);
    try {
        std::optional<std::size_t> match;
        const int consumed = item.text_stop(tokens, count, terminal != 0, match);
        *matched = match.value_or(no_match);
        return consumed;
    } catch (...) {
        item.failure = std::current_exception();
        return -1;
    }
}

struct ReadCallbacks {
    const std::function<bool()>* cancelled;
    const std::function<bool()>* stream_poll;
    std::function<bool(std::size_t)> admitted;
    std::function<bool(const SglangSchedulerOutputV1&)> output;
    bool buffered;
    bool indexed;
};

struct RequestRelease {
    void (*release)(SglangSchedulerRequestV1*);
    void operator()(SglangSchedulerRequestV1* request) const noexcept;
};

void RequestRelease::operator()(SglangSchedulerRequestV1* request) const noexcept {
    release(request);
}

std::uint32_t request_flags(const ReadCallbacks& callbacks) {
    std::uint32_t flags = 0;
    if (callbacks.indexed)
        flags |= SGLANG_SCHEDULER_INDEXED;
    if (callbacks.output)
        flags |= SGLANG_SCHEDULER_STREAM;
    if (callbacks.admitted)
        flags |= SGLANG_SCHEDULER_ADMISSION_EVENT;
    if (callbacks.buffered)
        flags |= SGLANG_SCHEDULER_BUFFER_DECODE;
    return flags;
}

struct ReadRequest {
    using Receipt = std::unique_ptr<SglangSchedulerRequestV1, RequestRelease>;
    ReadRequest(SglangCapabilityV1 capability, const void* model_instance, int slot,
                std::span<const BatchPrompt> prompts, const ReadCallbacks& callbacks);
    bool run(const ReadCallbacks& callbacks);
    bool dispatch(const SglangSchedulerEventV1& event, const ReadCallbacks& callbacks);

    const SglangGenerationSchedulerV1* api;
    std::vector<ItemView> views;
    Receipt receipt;
    bool announced = false;
};

ReadRequest::ReadRequest(SglangCapabilityV1 capability, const void* model_instance, int slot,
                         std::span<const BatchPrompt> prompts, const ReadCallbacks& callbacks)
    : api(static_cast<const SglangGenerationSchedulerV1*>(capability.api)),
      receipt(nullptr, RequestRelease{api->release}) {
    views.reserve(prompts.size());
    std::vector<SglangSchedulerItemV1> items;
    items.reserve(prompts.size());
    for (const auto& prompt : prompts)
        items.push_back(views.emplace_back(prompt, model_instance).item);
    SglangErrorV1 error{};
    SglangSchedulerRequestV1* handle = nullptr;
    const auto flags = request_flags(callbacks);
    const bool routed = api->struct_size >= offsetof(SglangGenerationSchedulerV1, dep_metrics) &&
                        api->submit_routed != nullptr;
    int status = SGLANG_SCHEDULER_OK;
    if (routed && !prompts.empty()) {
        const auto& first = prompts.front();
        const SglangSchedulerRouteV1 route{
            first.data_parallel_rank,
            {first.session_id.data(), first.session_id.size()},
            {},
        };
        status = api->submit_routed(capability.context, slot, items.data(), items.size(), flags,
                                    &route, &handle, &error);
    } else {
        status = api->submit(capability.context, slot, items.data(), items.size(), flags, &handle,
                             &error);
    }
    check_scheduler_status(status, error);
    if (handle == nullptr)
        throw std::runtime_error("Scheduler returned no request");
    receipt.reset(handle);
}

bool ReadRequest::dispatch(const SglangSchedulerEventV1& event, const ReadCallbacks& callbacks) {
    switch (event.kind) {
    case SGLANG_SCHEDULER_TIMEOUT:
        return true;
    case SGLANG_SCHEDULER_ADMITTED:
        announced = true;
        return !callbacks.admitted || callbacks.admitted(event.cached_prompt_tokens);
    case SGLANG_SCHEDULER_OUTPUT:
        if (event.output == nullptr)
            throw std::runtime_error("Scheduler output event has no output");
        return callbacks.output(*event.output);
    default:
        throw std::runtime_error("Invalid scheduler event kind");
    }
}

bool ReadRequest::run(const ReadCallbacks& callbacks) {
    while ((!*callbacks.cancelled || !(*callbacks.cancelled)()) &&
           (!announced || !*callbacks.stream_poll || (*callbacks.stream_poll)())) {
        SglangErrorV1 error{};
        SglangSchedulerEventV1 event{};
        check_scheduler_status(api->poll(receipt.get(), disconnect_poll_ms, &event, &error), error);
        if (event.kind == SGLANG_SCHEDULER_DONE) {
            for (const auto& view : views) {
                if (view.failure)
                    std::rethrow_exception(view.failure);
            }
            if (event.status == SGLANG_SCHEDULER_CANCELLED)
                return false;
            check_scheduler_status(event.status, (event.error != nullptr) ? *event.error : error);
            return true;
        }
        if (!dispatch(event, callbacks))
            break;
    }
    api->cancel(receipt.get());
    return false;
}

bool forward_tokens(const SglangSchedulerOutputV1& output, const DecoderCallbacks& callbacks,
                    DecoderResult& result) {
    const auto first_score = result.generated_logprobs.size();
    read_scheduler_output(output, result);
    for (std::size_t index = 0; index < output.token_count; ++index) {
        const int token = output.tokens[index];
        const auto score_index = first_score + index;
        const bool scored = score_index < result.generated_logprobs.size() &&
                            result.generated_logprobs[score_index] && callbacks.on_scored_token;
        const bool accepted =
            scored ? callbacks.on_scored_token(token, result.generated_logprobs[score_index])
                   : !callbacks.on_token || callbacks.on_token(token);
        if (!accepted)
            return false;
    }
    return true;
}

ReadCallbacks scalar_callbacks(const DecoderCallbacks& callbacks, DecoderResult& result) {
    ReadCallbacks read{
        &callbacks.is_cancelled,
        &callbacks.on_stream_poll,
        {},
        {},
        callbacks.buffer_decode_output,
        false,
    };
    if (callbacks.on_prompt_admitted || callbacks.on_admitted) {
        read.admitted = [&](std::size_t cached) {
            return callbacks.on_prompt_admitted ? callbacks.on_prompt_admitted(cached)
                                                : callbacks.on_admitted();
        };
    }
    read.output = [&](const SglangSchedulerOutputV1& output) {
        return forward_tokens(output, callbacks, result);
    };
    return read;
}

ReadCallbacks indexed_callbacks(const BatchCallbacks& callbacks,
                                std::vector<DecoderResult>& results) {
    ReadCallbacks read{
        &callbacks.is_cancelled,
        &callbacks.on_stream_poll,
        {},
        {},
        callbacks.buffer_decode_output,
        true,
    };
    if (callbacks.on_admitted)
        read.admitted = [&](std::size_t) { return callbacks.on_admitted(); };
    read.output = [&](const SglangSchedulerOutputV1& output) {
        auto& result = results.at(output.index);
        read_scheduler_output(output, result);
        return !callbacks.on_output || callbacks.on_output(output.index, result, output.final != 0);
    };
    return read;
}

}

BatchService::BatchService(SglangCapabilityV1 capability, const void* model_instance)
    : capability_(capability),
      api_(static_cast<const SglangGenerationSchedulerV1*>(capability.api)),
      model_instance_(model_instance) {
    constexpr auto minimum_size = offsetof(SglangGenerationSchedulerV1, submit_routed);
    if (api_ == nullptr || api_->struct_size < minimum_size || (api_->config == nullptr))
        throw std::invalid_argument("Missing generation scheduler capability");
    config_ = api_->config(capability.context);
    if (config_ == nullptr)
        throw std::invalid_argument("Missing generation scheduler configuration");
}

DecoderResult BatchService::generate(int slot, const std::vector<int>& prompt,
                                     const DecoderOptions& options,
                                     const DecoderCallbacks& callbacks,
                                     std::shared_ptr<const SglangModelMediaV1> media,
                                     std::size_t expanded_tokens, BatchRequestId* request_id,
                                     std::shared_ptr<const SglangModelConstraintV1> constraint,
                                     const TextStopFactory& text_stop, int data_parallel_rank,
                                     std::string_view session_id) const {
    BatchPrompt input;
    input.prompt = prompt;
    input.options = options;
    input.request_id = request_id;
    input.expanded_tokens = expanded_tokens;
    input.model_constraint = std::move(constraint);
    input.model_media = std::move(media);
    input.native_text_stop = text_stop;
    input.data_parallel_rank = data_parallel_rank;
    input.session_id = session_id;
    DecoderResult result;
    const auto read = scalar_callbacks(callbacks, result);
    ReadRequest request(capability_, model_instance_, slot, std::span(&input, 1), read);
    if (!request.run(read))
        result.finish_reason = DecoderFinishReason::cancelled;
    return result;
}

std::optional<std::vector<DecoderResult>>
BatchService::generate_batch(int slot, const std::vector<BatchPrompt>& prompts,
                             const BatchCallbacks& callbacks) const {
    std::vector<DecoderResult> results(prompts.size());
    const auto read = indexed_callbacks(callbacks, results);
    ReadRequest request(capability_, model_instance_, slot, prompts, read);
    if (!request.run(read))
        return std::nullopt;
    return results;
}

const SglangSchedulerConfigV1& BatchService::config() const noexcept {
    return *config_;
}

bool BatchService::uses_mtp() const noexcept {
    return config_->mtp_steps > 0;
}

BatchTopology BatchService::topology() const noexcept {
    return {config_->dp_size, config_->tp_size, config_->pp_size};
}

}
