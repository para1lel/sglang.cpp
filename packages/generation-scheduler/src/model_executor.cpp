#include "sglang/generation_scheduler/detail/model_executor.h"

#include "sglang/generation_scheduler/detail/batch_abi.h"
#include "sglang/generation_scheduler/detail/dep_model.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/sequence_cache_api.h"

#include <algorithm>
#include <bitset>
#include <cstddef>
#include <future>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>

namespace sglang::server {
namespace {

struct ModelRequestCallbacks {
    const DecoderOptions* options = nullptr;
    const void* model_instance = nullptr;
};

struct ModelRequestView {
    ModelRequestView(const std::vector<int>& prompt, const SglangModelConstraintV1* constraint,
                     const SglangModelMediaV1* media, const ModelRequestCallbacks& callbacks);

    ModelOptionView options;
    std::vector<const SglangCacheKeysV1*> cache_keys;
    SglangModelRequestV1 value{};
};

int32_t text_stop(const void* context, SglangModelTokensV1 tokens, int32_t terminal) noexcept {
    try {
        const auto& options = *static_cast<const ModelRequestCallbacks*>(context)->options;
        return options.text_stop(tokens.data, static_cast<int>(tokens.size), terminal != 0);
    } catch (...) {
        return -1;
    }
}

int32_t claim_completion(const void* context) noexcept {
    try {
        const auto& options = *static_cast<const ModelRequestCallbacks*>(context)->options;
        return static_cast<int32_t>(options.claim_completion());
    } catch (...) {
        return 0;
    }
}

ModelRequestView::ModelRequestView(const std::vector<int>& prompt,
                                   const SglangModelConstraintV1* constraint,
                                   const SglangModelMediaV1* media,
                                   const ModelRequestCallbacks& callbacks)
    : options(*callbacks.options, constraint) {
    const auto& options_in = *callbacks.options;
    value.prompt = {prompt.data(), prompt.size()};
    value.options = options.value;
    value.media = media;
    value.callback_context = &callbacks;
    value.text_stop = options_in.text_stop ? text_stop : nullptr;
    value.claim_completion = options_in.claim_completion ? claim_completion : nullptr;
    value.model_instance = callbacks.model_instance;
    cache_keys.reserve(options_in.prefix_cache_keys.size());
    for (const auto& key : options_in.prefix_cache_keys)
        cache_keys.push_back(key->handle());
    value.cache_keys = cache_keys.data();
    value.cache_key_count = cache_keys.size();
}

void read_step_scores(const SglangModelStepV1& input, DecoderBatchStep& output) {
    output.generated_logprobs = read_model_logprobs(input.generated_logprobs);
    if (input.extra_generated_logprobs != nullptr) {
        for (std::size_t index = 0; index < input.extra_tokens.size; ++index)
            output.extra_generated_logprobs[index] =
                read_model_logprobs(input.extra_generated_logprobs[index]);
    }
    if (input.prompt_logprobs != nullptr) {
        auto prompt = std::make_shared<DecoderPromptLogprobs>();
        prompt->reserve(input.prompt_logprob_count);
        for (const auto* score : std::span(input.prompt_logprobs, input.prompt_logprob_count))
            prompt->push_back(read_model_logprobs(score));
        output.prompt_logprobs = std::move(prompt);
    }
    if (input.label_logprobs != nullptr) {
        const auto scores = std::span(input.label_logprobs, input.label_logprob_count);
        output.label_logprobs =
            std::make_shared<const std::vector<double>>(scores.begin(), scores.end());
    }
}

void read_model_step(const SglangModelStepV1& input, DecoderBatchStep& output) {
    if (input.extra_tokens.size > decoder_batch_max_mtp_steps)
        throw std::runtime_error("Model returned too many output tokens");
    if (input.token >= 0)
        output.token = input.token;
    output.finish_reason = read_model_finish(input.finish_reason);
    output.decode = input.decode != 0;
    output.mtp_drafted_tokens = input.mtp_drafted_tokens;
    output.mtp_accepted_tokens = input.mtp_accepted_tokens;
    output.mtp_replayed_rows = input.mtp_replayed_rows;
    output.mtp_boundary = input.mtp_boundary != 0;
    output.extra_token_count = static_cast<int>(input.extra_tokens.size);
    if (input.extra_tokens.size != 0) {
        std::ranges::copy(std::span(input.extra_tokens.data, input.extra_tokens.size),
                          output.extra_tokens.begin());
        output.extra_token = output.extra_tokens.front();
    }
    output.sampling_failed = input.sampling_failed != 0;
    output.constraint_failed = input.constraint_failed != 0;
    output.mtp_verified_rows = input.mtp_verified_rows;
    read_step_scores(input, output);
}

int read_step(void* context, int32_t slot, const SglangModelStepV1* input) noexcept {
    try {
        read_model_step(*input, static_cast<BatchSession::Steps*>(context)->at(slot));
        return SGLANG_MODEL_OK;
    } catch (...) {
        return SGLANG_MODEL_ERROR;
    }
}

void read_step_stats(const SglangModelStepStatsV1& input, DecoderBatchStepStats& result) {
    result.prefill_workspace_bytes = input.prefill_workspace_bytes;
    result.graph_slots = input.graph_slots;
    result.peak_request_bytes = input.peak_request_bytes;
    result.verification_lanes = input.verification_lanes;
    result.verification_rows = input.verification_rows;
    result.sampling_workspace_bytes = input.sampling_workspace_bytes;
    result.constraint_workspace_bytes = input.constraint_workspace_bytes;
    result.target_rows = input.target_rows;
    result.verification_graph_slots = input.verification_graph_slots;
    result.layerwise_prefill_groups = input.layerwise_prefill_groups;
    result.layerwise_prefill_rows = input.layerwise_prefill_rows;
}

class ModelSession final : public BatchSession {
  public:
    ModelSession(const SchedulerProviders& providers, const BatchExecutor::Options& options);
    int admit(int slot, std::vector<int>&& prompt, const DecoderOptions& options) override;
    int admit_multimodal(int slot, std::vector<int>&& prompt, const DecoderOptions& options,
                         const std::vector<DecoderMedia>& media) override;
    int admit_model(int slot, std::vector<int>&& prompt, const DecoderOptions& options,
                    const SglangModelConstraintV1* constraint,
                    const SglangModelMediaV1* media) override;
    void cancel(int slot) override;
    Steps advance_chunked(const Selection& selected, std::span<const int> order,
                          DecoderBatchStepStats* stats) override;
    bool available() const override;
    DecoderPrefixCacheStats prefix_cache_stats() const override;
    void reset_prefix_cache() override;
    std::size_t request_device_allocation_bytes() const override;
    void release_retired_allocations() override;

  private:
    int admit_request(int slot, std::vector<int>&& prompt, const DecoderOptions& options,
                      const SglangModelConstraintV1* constraint, const SglangModelMediaV1* media);
    std::array<ModelRequestCallbacks, decoder_batch_max_lanes> callbacks_{};
    const SglangModelBatchV1& api_;
    const void* model_instance_;
    std::unique_ptr<SglangModelBatchSessionV1, void (*)(SglangModelBatchSessionV1*)> session_;
};

ModelSession::ModelSession(const SchedulerProviders& providers,
                           const BatchExecutor::Options& options)
    : api_(*static_cast<const SglangModelBatchV1*>(providers.model.api)),
      model_instance_(providers.model_instance), session_(nullptr, api_.session_release) {
    const SglangModelBatchOptionsV1 input{
        static_cast<int32_t>(options.cuda_graphs),
        options.max_active,
        options.max_num_batched_tokens,
        static_cast<int32_t>(options.tp_verification_graphs),
        static_cast<int32_t>(options.resident_prefix_cache),
        options.prefix_gqa_pages,
        options.prefix_gdn_slots,
    };
    SglangModelBatchSessionV1* handle = nullptr;
    SglangErrorV1 error{};
    check_model_status(api_.session_create(providers.model.context, &input, &handle, &error),
                       error);
    if (handle == nullptr)
        throw std::runtime_error("Model batch provider returned no session");
    session_.reset(handle);
}

int ModelSession::admit(int slot, std::vector<int>&& prompt, const DecoderOptions& options) {
    return admit_request(slot, std::move(prompt), options, nullptr, nullptr);
}

int ModelSession::admit_multimodal([[maybe_unused]] int slot, std::vector<int>&& prompt,
                                   [[maybe_unused]] const DecoderOptions& options,
                                   [[maybe_unused]] const std::vector<DecoderMedia>& media) {
    [[maybe_unused]] const auto consumed = std::move(prompt);
    throw std::invalid_argument("Expected opaque model media for scheduled generation");
}

int ModelSession::admit_model(int slot, std::vector<int>&& prompt, const DecoderOptions& options,
                              const SglangModelConstraintV1* constraint,
                              const SglangModelMediaV1* media) {
    return admit_request(slot, std::move(prompt), options, constraint, media);
}

int ModelSession::admit_request(int slot, std::vector<int>&& prompt, const DecoderOptions& options,
                                const SglangModelConstraintV1* constraint,
                                const SglangModelMediaV1* media) {
    auto& callbacks = callbacks_.at(slot);
    callbacks = {&options, model_instance_};
    const ModelRequestView input(prompt, constraint, media, callbacks);
    SglangErrorV1 error{};
    int cached = 0;
    check_model_status(api_.admit(session_.get(), slot, &input.value, &cached, &error), error);
    [[maybe_unused]] const auto consumed = std::move(prompt);
    return cached;
}

void ModelSession::cancel(int slot) {
    SglangErrorV1 error{};
    check_model_status(api_.cancel(session_.get(), slot, &error), error);
}

BatchSession::Steps ModelSession::advance_chunked(const Selection& selected,
                                                  std::span<const int> order,
                                                  DecoderBatchStepStats* stats) {
    std::bitset<decoder_batch_max_lanes> lanes;
    for (std::size_t slot = 0; slot < selected.size(); ++slot)
        lanes.set(slot, selected[slot]);
    Steps steps{};
    SglangModelStepStatsV1 output{};
    if (stats != nullptr) {
        output.prefill_rows = stats->prefill_rows.data();
        output.prefill_row_capacity = stats->prefill_rows.size();
    }
    SglangErrorV1 error{};
    check_model_status(api_.advance(session_.get(), lanes.to_ullong(), order.data(), order.size(),
                                    read_step, &steps, (stats != nullptr) ? &output : nullptr,
                                    &error),
                       error);
    if (stats != nullptr)
        read_step_stats(output, *stats);
    return steps;
}

bool ModelSession::available() const {
    return api_.available(session_.get()) != 0;
}

DecoderPrefixCacheStats ModelSession::prefix_cache_stats() const {
    SglangModelCacheStatsV1 stats{};
    SglangErrorV1 error{};
    check_model_status(api_.prefix_cache_stats(session_.get(), &stats, &error), error);
    return read_model_cache_stats(stats);
}

void ModelSession::reset_prefix_cache() {
    SglangErrorV1 error{};
    check_model_status(api_.reset_prefix_cache(session_.get(), &error), error);
}

std::size_t ModelSession::request_device_allocation_bytes() const {
    std::size_t bytes = 0;
    SglangErrorV1 error{};
    check_model_status(api_.request_device_allocation_bytes(session_.get(), &bytes, &error), error);
    return bytes;
}

void ModelSession::release_retired_allocations() {
    SglangErrorV1 error{};
    check_model_status(api_.release_retired_allocations(session_.get(), &error), error);
}

int read_ar(void* context, const SglangModelArV1* counters) noexcept {
    try {
        *static_cast<decoder::TpArCounters*>(context) = read_model_ar(*counters);
        return SGLANG_MODEL_OK;
    } catch (...) {
        return SGLANG_MODEL_ERROR;
    }
}

class ModelExecutor final : public BatchExecutor {
  public:
    ModelExecutor(SchedulerProviders providers, BatchTopology topology, Options options);
    BatchTopology topology() const noexcept override;
    bool tp_ar_counters(decoder::TpArCounters& counters) const override;
    void start(Ready ready, Process process) override;
    void join() noexcept override;

  private:
    const SchedulerProviders providers_;
    const BatchTopology topology_;
    std::jthread worker_;
};

ModelExecutor::ModelExecutor(SchedulerProviders providers, BatchTopology topology, Options options)
    : BatchExecutor(options), providers_(providers), topology_(topology) {
}

BatchTopology ModelExecutor::topology() const noexcept {
    return topology_;
}

bool ModelExecutor::tp_ar_counters(decoder::TpArCounters& counters) const {
    const auto model = providers_.model;
    const auto& api = *static_cast<const SglangModelBatchV1*>(model.api);
    if (topology_.tp_size <= 1 || (api.ar_counters == nullptr))
        return false;
    SglangErrorV1 error{};
    check_model_status(api.ar_counters(model.context, read_ar, &counters, &error), error);
    return true;
}

void ModelExecutor::start(Ready ready, Process process) {
    std::promise<void> startup;
    auto complete = startup.get_future();
    worker_ = std::jthread(
        [this, ready = std::move(ready),
         process = std::move(process)](std::promise<void> launched) {
            try {
                ModelSession session(providers_, options());
                ready(session);
                launched.set_value();
                process(session);
            } catch (...) {
                const auto failure = std::current_exception();
                try {
                    launched.set_exception(failure);
                } catch (const std::future_error&) {
                    std::terminate();
                }
            }
        },
        std::move(startup));
    complete.get();
}

void ModelExecutor::join() noexcept {
    if (worker_.joinable())
        worker_.join();
}

int read_identity(void* context, SglangStringV1 identity) noexcept {
    try {
        static_cast<std::string*>(context)->assign(identity.data, identity.size);
        return SGLANG_MODEL_OK;
    } catch (...) {
        return SGLANG_MODEL_ERROR;
    }
}

}

struct DepModel::State {
    State(SchedulerProviders providers, SglangModelDepOptionsV1& options);

    const SglangModelDepBatchV1* api;
    const void* model_instance;
    std::array<std::array<ModelRequestCallbacks, decoder_batch_max_lanes>, SGLANG_MODEL_DEP_RANKS>
        callbacks{};
    std::unique_ptr<SglangModelBatchSessionV1, void (*)(SglangModelBatchSessionV1*)> session;
};

DepModel::State::State(SchedulerProviders providers, SglangModelDepOptionsV1& options)
    : api(static_cast<const SglangModelDepBatchV1*>(providers.model.api)),
      model_instance(providers.model_instance), session(nullptr, api->base.session_release) {
    SglangModelBatchSessionV1* handle = nullptr;
    SglangErrorV1 error{};
    constexpr auto planned_end = offsetof(SglangModelDepBatchV1, session_create_dep_planned) +
                                 sizeof(SglangModelDepBatchV1::session_create_dep_planned);
    auto resolved = options;
    const bool has_planner =
        api->base.struct_size >= planned_end && api->session_create_dep_planned != nullptr;
    if (!has_planner && resolved.page_capacity == 0)
        throw std::invalid_argument("Model DEP batch provider requires --dep-cache-pages");
    const int status =
        has_planner
            ? api->session_create_dep_planned(providers.model.context, &resolved, &handle, &error)
            : api->session_create_dep(providers.model.context, &resolved, &handle, &error);
    session.reset(handle);
    check_model_status(status, error);
    if (handle == nullptr)
        throw std::runtime_error("Model DEP batch provider returned no session");
    if (resolved.page_capacity <= 0 || resolved.page_capacity > SGLANG_MODEL_DEP_MAX_PAGES ||
        (options.page_capacity != 0 && resolved.page_capacity != options.page_capacity))
        throw std::runtime_error("Model DEP batch provider returned an invalid cache capacity");
    options.page_capacity = resolved.page_capacity;
}

DepModel::DepModel(SchedulerProviders providers, SglangModelDepOptionsV1& options)
    : state_(std::make_unique<State>(providers, options)) {
}

DepModel::~DepModel() = default;

void DepModel::admit(int rank, int lane, const BatchPrompt& prompt, int hit, int replay_begin,
                     const SglangModelDepMediaReplayV1* media) {
    auto& callbacks = state_->callbacks[rank][lane];
    callbacks = {&prompt.options, state_->model_instance};
    const ModelRequestView input(prompt.prompt, prompt.model_constraint.get(),
                                 prompt.model_media.get(), callbacks);
    SglangErrorV1 error{};
    const auto status =
        media == nullptr
            ? state_->api->admit_rank(state_->session.get(), rank, lane, &input.value, hit,
                                      replay_begin, &error)
            : state_->api->admit_media_rank(state_->session.get(), rank, lane, &input.value, hit,
                                            replay_begin, media, &error);
    check_model_status(status, error);
}

void DepModel::retire(int rank, int lane) {
    SglangErrorV1 error{};
    check_model_status(state_->api->cancel_rank(state_->session.get(), rank, lane, &error), error);
    state_->callbacks[rank][lane] = {};
}

namespace {

void read_dep_output(const SglangModelStepV1& input, DepStep& result) {
    if (input.extra_tokens.size <= decoder_batch_max_mtp_steps) {
        read_model_step(input, result.output);
        return;
    }
    if (input.extra_tokens.size != decoder_batch_max_mtp_steps + 1 || input.token < 0)
        throw std::runtime_error("Model DEP provider returned too many output tokens");
    auto first = input;
    first.extra_tokens.size = decoder_batch_max_mtp_steps;
    first.finish_reason = SGLANG_MODEL_FINISH_NONE;
    first.mtp_accepted_tokens =
        std::min(input.mtp_accepted_tokens, decoder_batch_max_mtp_steps + 1);
    read_model_step(first, result.output);
    auto& tail = result.overflow;
    tail.token = input.extra_tokens.data[decoder_batch_max_mtp_steps];
    tail.finish_reason = read_model_finish(input.finish_reason);
    tail.mtp_accepted_tokens = input.mtp_accepted_tokens - first.mtp_accepted_tokens;
    if (input.extra_generated_logprobs != nullptr)
        tail.generated_logprobs =
            read_model_logprobs(input.extra_generated_logprobs[decoder_batch_max_mtp_steps]);
}

int receive_dep_step(void* context, int32_t rank, int32_t lane,
                     const SglangModelDepStepV1* input) noexcept {
    try {
        auto& result = static_cast<DepSteps*>(context)->at(rank).at(lane);
        if (input == nullptr || result.committed_end != -1 || input->committed_end < 0)
            return SGLANG_MODEL_ERROR;
        result.committed_end = input->committed_end;
        result.draft_rows = input->draft_rows;
        if (input->output != nullptr)
            read_dep_output(*input->output, result);
        return SGLANG_MODEL_OK;
    } catch (...) {
        return SGLANG_MODEL_ERROR;
    }
}

}

void DepModel::advance(std::uint64_t sequence, const DepPlans& plans, DepSteps& steps) {
    SglangErrorV1 error{};
    check_model_status(state_->api->advance_wave(state_->session.get(), sequence, plans.data(),
                                                 plans.size(), receive_dep_step, &steps, &error),
                       error);
}

std::unique_ptr<BatchService> make_model_batch_service(SchedulerProviders providers,
                                                       SglangSchedulerConfigV1& config) {
    const auto model = providers.model;
    const auto& api = *static_cast<const SglangModelBatchV1*>(model.api);
    SglangModelBackendV1 backend{};
    SglangErrorV1 error{};
    check_model_status(api.backend(model.context, &backend, &error), error);
    config.dp_size = backend.dp_size;
    config.tp_size = backend.tp_size;
    config.pp_size = backend.pp_size;
    const BatchTopology topology{backend.dp_size, backend.tp_size, backend.pp_size};
    const bool caching = config.prefix_cache_enabled != 0;
    const BatchExecutor::Options options{
        config.eager == 0,
        config.max_active,
        config.max_num_batched_tokens,
        config.eager == 0,
        caching,
        config.prefix_gqa_pages,
        config.prefix_gdn_slots,
    };
    auto executor = std::make_unique<ModelExecutor>(providers, topology, options);
    const bool trace = config.trace_batches != 0;
    if (!caching)
        return std::make_unique<BatchService>(std::move(executor), trace, config.mtp_steps);
    if ((api.cache_keys == nullptr) || (api.cache_identity == nullptr))
        throw std::invalid_argument("Model batch provider does not export prefix cache support");
    std::string identity;
    check_model_status(api.cache_identity(model.context, read_identity, &identity, &error), error);
    return std::make_unique<BatchService>(std::move(executor), trace, config.mtp_steps,
                                          std::move(identity));
}

ModelCacheKeys make_model_cache_keys(SchedulerProviders providers,
                                     const SglangModelMediaV1* media) {
    return [providers, media](const std::vector<int>& tokens, std::string_view domain, int world,
                              int rank) {
        const auto [model, cache, model_instance] = providers;
        const auto& api = *static_cast<const SglangModelBatchV1*>(model.api);
        const auto& cache_api = *static_cast<const SglangSequenceCacheV1*>(cache.api);
        const SglangCacheKeysV1* keys = nullptr;
        SglangErrorV1 error{};
        check_model_status(api.cache_keys(model.context, {tokens.data(), tokens.size()},
                                          {domain.data(), domain.size()}, media, model_instance,
                                          world, rank, &keys, &error),
                           error);
        if (keys == nullptr)
            throw std::runtime_error("Model batch provider returned no cache keys");
        const std::unique_ptr<const SglangCacheKeysV1, decltype(cache_api.release_keys)> owned(
            keys, cache_api.release_keys);
        return std::make_shared<decoder::PrefixCacheKeys>(keys, cache);
    };
}

}
