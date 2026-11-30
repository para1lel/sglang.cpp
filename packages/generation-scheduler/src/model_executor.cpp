#include "sglang/generation_scheduler/detail/model_executor.h"

#include "sglang/generation_scheduler/detail/batch_abi.h"
#include "sglang/runtime/cache/lmcache_group.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/sequence_cache_api.h"

#include <algorithm>
#include <bitset>
#include <future>
#include <span>
#include <thread>
#include <utility>

namespace sglang::server {
namespace {

struct RestoreReceipt {
    std::shared_future<bool> ready;
    std::shared_ptr<const bool> attention_only;
};

int poll_restore_receipt(const void* context, SglangModelPrefixResultV1* result,
                         SglangErrorV1* error) noexcept {
    try {
        const auto& receipt = *static_cast<const RestoreReceipt*>(context);
        result->ready = static_cast<int32_t>(receipt.ready.wait_for(std::chrono::seconds(0)) ==
                                             std::future_status::ready);
        if (result->ready != 0) {
            result->restored = static_cast<int32_t>(receipt.ready.get());
            result->attention_only =
                static_cast<int32_t>(receipt.attention_only && *receipt.attention_only);
        }
        return SGLANG_MODEL_OK;
    } catch (const std::exception& failure) {
        set_batch_error(error, failure.what());
        return SGLANG_MODEL_ERROR;
    }
}

struct ModelRequestCallbacks {
    const DecoderOptions* options = nullptr;
    const void* model_instance = nullptr;
};

void release_restore(void* context) noexcept {
    delete static_cast<RestoreReceipt*>(context);
}

int restore_model_prefix(const void* context, const SglangCacheTransferV1* transfer,
                         SglangModelPrefixCompletionV1* completion, SglangErrorV1* error) noexcept {
    try {
        const auto& options = *static_cast<const ModelRequestCallbacks*>(context)->options;
        const auto view = decoder::import_sequence_cache_transfer(*transfer);
        auto receipt = std::make_unique<RestoreReceipt>();
        receipt->attention_only = view.attention_only_restore;
        receipt->ready = options.restore_prefix(view);
        *completion = {receipt.release(), poll_restore_receipt, release_restore};
        return SGLANG_MODEL_OK;
    } catch (const std::exception& failure) {
        set_batch_error(error, failure.what());
        return SGLANG_MODEL_ERROR;
    }
}

struct ModelRequestView {
    ModelRequestView(const std::vector<int>& prompt, const SglangModelConstraintV1* constraint,
                     const SglangModelMediaV1* media, const ModelRequestCallbacks& callbacks);
    void set_cache(const DecoderOptions& options);

    ModelOptionView options;
    std::vector<const SglangCacheKeysV1*> cache_keys;
    std::vector<SglangCacheEndpointV1> endpoints;
    SglangCacheReadV1 cache_read{};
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
    value.restore_prefix = options_in.restore_prefix ? restore_model_prefix : nullptr;
    value.model_instance = callbacks.model_instance;
    set_cache(options_in);
}

void ModelRequestView::set_cache(const DecoderOptions& options_in) {
    cache_keys.reserve(options_in.prefix_cache_keys.size());
    for (const auto& key : options_in.prefix_cache_keys)
        cache_keys.push_back(key->handle());
    value.cache_keys = cache_keys.data();
    value.cache_key_count = cache_keys.size();
    if (options_in.prefix_cache_backing)
        value.cache_group = options_in.prefix_cache_backing->handle();
    if (!options_in.prefix_cache_read)
        return;
    const auto& read = *options_in.prefix_cache_read;
    endpoints.reserve(read.matched_gdn_endpoints.size());
    for (const int endpoint : read.matched_gdn_endpoints) {
        const auto& ready = read.draft_ready_gdn_endpoints;
        endpoints.push_back(
            {endpoint, static_cast<int32_t>(std::ranges::find(ready, endpoint) != ready.end())});
    }
    cache_read = {
        read.matched_gqa,  read.matched_gdn,   read.usable_gqa,  read.usable_gdn,
        read.usable_draft, read.matched_draft, endpoints.data(), endpoints.size(),
    };
    value.prefix_read = &cache_read;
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

int read_step(void* context, int32_t slot, const SglangModelStepV1* input) noexcept {
    try {
        if (input->extra_tokens.size > decoder_batch_max_mtp_steps)
            return SGLANG_MODEL_ERROR;
        auto& output = static_cast<BatchSession::Steps*>(context)->at(slot);
        if (input->token >= 0)
            output.token = input->token;
        output.finish_reason = read_model_finish(input->finish_reason);
        output.decode = input->decode != 0;
        output.mtp_drafted_tokens = input->mtp_drafted_tokens;
        output.mtp_accepted_tokens = input->mtp_accepted_tokens;
        output.mtp_replayed_rows = input->mtp_replayed_rows;
        output.mtp_boundary = input->mtp_boundary != 0;
        output.extra_token_count = static_cast<int>(input->extra_tokens.size);
        if (input->extra_tokens.size != 0) {
            std::ranges::copy(std::span(input->extra_tokens.data, input->extra_tokens.size),
                              output.extra_tokens.begin());
            output.extra_token = output.extra_tokens.front();
        }
        output.sampling_failed = input->sampling_failed != 0;
        output.constraint_failed = input->constraint_failed != 0;
        output.mtp_verified_rows = input->mtp_verified_rows;
        output.prefix_pending = input->prefix_pending != 0;
        read_step_scores(*input, output);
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
    DecoderBatchPrefixUpdate poll_prefix(int slot) override;
    Steps advance_chunked(const Selection& selected, std::span<const int> order,
                          DecoderBatchStepStats* stats) override;
    bool available() const override;
    DecoderPrefixCacheStats prefix_cache_stats() const override;
    bool prefix_backup_pending() const override;
    void reset_prefix_cache() override;
    std::size_t request_device_allocation_bytes() const override;
    void release_retired_allocations() override;
    bool prefix_restore_waiting(int slot) const override;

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

DecoderBatchPrefixUpdate ModelSession::poll_prefix(int slot) {
    SglangModelPrefixUpdateV1 update{};
    SglangErrorV1 error{};
    check_model_status(api_.poll_prefix(session_.get(), slot, &update, &error), error);
    return {
        update.pending != 0,
        update.restored >= 0 ? std::optional(update.restored) : std::nullopt,
    };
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

bool ModelSession::prefix_backup_pending() const {
    return api_.prefix_backup_pending(session_.get()) != 0;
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

bool ModelSession::prefix_restore_waiting(int slot) const {
    return api_.prefix_restore_waiting(session_.get(), slot) != 0;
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

std::vector<std::array<std::uint8_t, 16>> model_devices(SglangCapabilityV1 model, int ranks) {
    const auto& api = *static_cast<const SglangModelBatchV1*>(model.api);
    std::vector<std::array<std::uint8_t, 16>> result(static_cast<std::size_t>(ranks));
    if (ranks == 1) {
        result.clear();
        return result;
    }
    for (int rank = 0; rank < ranks; ++rank) {
        SglangModelDeviceV1 device{};
        SglangErrorV1 error{};
        check_model_status(api.device(model.context, rank, &device, &error), error);
        std::ranges::copy(device.uuid, result[rank].begin());
    }
    return result;
}

}

std::unique_ptr<BatchService>
make_model_batch_service(SchedulerProviders providers, SglangSchedulerConfigV1& config,
                         const std::optional<decoder::LmCacheConfig>& lmcache) {
    const auto model = providers.model;
    const auto& api = *static_cast<const SglangModelBatchV1*>(model.api);
    SglangModelBackendV1 backend{};
    SglangErrorV1 error{};
    check_model_status(api.backend(model.context, &backend, &error), error);
    config.dp_size = backend.dp_size;
    config.tp_size = backend.tp_size;
    config.pp_size = backend.pp_size;
    const BatchTopology topology{backend.dp_size, backend.tp_size, backend.pp_size};
    const bool caching = config.lmcache_enabled != 0;
    const BatchExecutor::Options options{
        config.eager == 0,
        config.max_active,
        0,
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
    if ((api.cache_keys == nullptr) || (api.cache_identity == nullptr) || (api.device == nullptr))
        throw std::invalid_argument("Model batch provider does not export prefix cache support");
    std::string identity;
    check_model_status(api.cache_identity(model.context, read_identity, &identity, &error), error);
    if (!lmcache) {
        return std::make_unique<BatchService>(std::move(executor), trace, config.mtp_steps, nullptr,
                                              std::move(identity), providers.cache);
    }
    auto devices = model_devices(model, topology.tp_size);
    return std::make_unique<BatchService>(std::move(executor), trace, config.mtp_steps, *lmcache,
                                          std::move(devices), std::move(identity), providers.cache);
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
