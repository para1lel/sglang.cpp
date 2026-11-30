#include "sglang/runtime/execution/decoder_batch_state.h"
#include "sglang/decoder_media_internal.h"
#include "sglang/decoder_prefill.h"
#include "sglang/decoder_sampling.h"
#include "sglang/prefill_fp8.h"
#include "sglang/parallel/client.h"
#include "sglang/runtime/execution/tp_verify_graph.h"
#include "sglang/text/decoder_logprobs.h"
#include <algorithm>
#include <chrono>
#include <thread>
#include <utility>
namespace sglang {

DecoderBatch::DecoderBatch(const Decoder& decoder) : DecoderBatch(decoder, {}) {
}
DecoderBatch::DecoderBatch(const Decoder& decoder, DecoderBatchOptions options)
    : state_(std::make_unique<State>(*decoder.model_, options, decoder.tp_.get())) {
}
void DecoderBatch::State::retire(std::optional<Lane>& lane, bool publish_generated_pages) const {
    if (!lane)
        return;
    lane->prefix.reset();
    lane->peer_prefix.reset();
    if (prefix_pool && lane->request) {
        synchronize_cuda(execution.stream(), "Fence resident decoder lane retirement");
    }
    if (tp_driver)
        tp_driver->drain_peer(*lane);
    if (publish_generated_pages)
        publish_resident_decode_pages(*lane);
    if (lane->request)
        lane->request->memory.recycle_after_completion();
    if (lane->draft && (lane->resident_bytes[0] != 0 || lane->checkpoints())) {
        lane->draft->recycle_after_completion();
    }
    lane.reset();
    if (prefix_pool)
        prefix_pool->notify_released();
}

DecoderBatch::~DecoderBatch() {
    auto* tp = state_->tp;
    const auto* stream = state_->execution.stream();
    if (tp == nullptr || stream == nullptr || tp->verification_capture_stream != stream)
        return;
    if (!tp_verify_graph::close(tp->verification_capture, *tp->group))
        return;
    tp->verification_capture_stream = nullptr;
    tp->verification_capture_disabled = false;
}
int DecoderBatch::admit(int slot, const std::vector<int>& prompt, const DecoderOptions& options) {
    auto owned = prompt;
    return admit_impl(slot, std::move(owned), options, nullptr);
}
int DecoderBatch::admit(int slot, std::vector<int>&& prompt, const DecoderOptions& options) {
    return admit_impl(slot, std::move(prompt), options, nullptr);
}
int DecoderBatch::admit_multimodal(int slot, const std::vector<int>& prompt,
                                   const DecoderOptions& options,
                                   const std::vector<DecoderMedia>& media) {
    auto owned = prompt;
    return admit_impl(slot, std::move(owned), options, &media);
}
int DecoderBatch::admit_multimodal(int slot, std::vector<int>&& prompt,
                                   const DecoderOptions& options,
                                   const std::vector<DecoderMedia>& media) {
    return admit_impl(slot, std::move(prompt), options, &media);
}

void DecoderBatch::State::initialize(Lane& lane, int slot, ResidentPrefixRead& reuse) {
    const auto& opts = lane.options;
    auto* const stream = execution.stream();
    const int prompt = lane.prompt_size;
    const auto [request_capacity, resident_limit] = KvResidencyPolicy::request_storage(
        prompt, lane.capacity(), opts.incremental_kv && !prefix_pool);
    PrefixPages target_pages;
    PrefixPages draft_pages;
    if (prefix_pool) {
        try {
            target_pages = prefix_pool->reserve_pages(reuse, request_capacity, false);
            if (opts.mtp_steps != 0) {
                draft_pages = prefix_pool->reserve_pages(reuse, request_capacity, true);
            }
        } catch (const PrefixCapacityError& error) {
            throw DecoderCapacityError(error.what(), error.retryable);
        }
    }
    if (opts.mtp_steps != 0) {
        auto* cache = request_cache(opts);
        const auto* draft_slab = prefix_pool ? prefix_pool->draft().get() : nullptr;
        lane.draft = std::make_unique<MtpDraftRequest>(
            model.mtp_weights, lane.capacity(), cache,
            MtpDraftRequest::PrefixStorage{draft_slab, std::move(draft_pages), &reuse});
    }
    const auto* slab = prefix_pool ? prefix_pool->target().get() : nullptr;
    const int heads = tp != nullptr ? gqa_rank_geometry.kv_heads : mxfp8_kv_heads;
    lane.request->initialize(
        request_capacity, stream,
        RequestKvStorage{resident_limit, heads, slab, 0, std::move(target_pages), &reuse});
    if (opts.adjusts_logits(0)) {
        adjusted_workspace.prepare(execution, *lane.request, opts, stream);
    }
    if (lane.media) {
        lane.media_prefill = upload_media_positions(*lane.request, *lane.media, stream);
    }
    lane.request->prefix_checkpoint_outputs = lane.checkpoints();
    lane.request->reset(stream);
    if (tp_driver) {
        tp_driver->initialize_peer(lane, request_capacity, resident_limit, slab, reuse,
                                   prefix_pool ? prefix_pool->draft().get() : nullptr,
                                   peer_request_cache(lane));
    }
    lane.prefill_lookup = std::exchange(lane.options.prefix_cache_read, {});
    if (lane.resident_bytes[0] != 0)
        initialize_request_workspace(lane, slot);
    check(cudaStreamSynchronize(stream), "Initialize decoder batch slot");
    initialize_prefix(lane, reuse);
}

void DecoderBatch::State::initialize_request_workspace(Lane& lane, int slot) {
    const auto& opts = lane.options;
    if (const int rows = reserved_verification_rows(opts.max_new_tokens, opts.mtp_steps)) {
        const auto& winners = storage->verification_winners;
        const auto offset = static_cast<std::size_t>(slot) * target_verify_max_rows;
        auto* const readback = winners ? winners.get() + offset : nullptr;
        lane.verification = std::make_unique<TargetVerification>(
            *lane.request, lane.capacity(), lane.prompt_size, rows, false, execution.stream(),
            std::shared_ptr<TextLogitCandidate>(winners, readback), opts.generated_top_logprobs,
            tp != nullptr);
        if (tp_driver)
            tp_driver->prepare_peer_verification(lane, lane.prompt_size, rows);
    }
    if (lane.sampling && !opts.requires_target_only() && sampling_workspace == nullptr) {
        sampling_workspace = execution.allocate<std::byte>(sampling_workspace_bytes());
    }
    if (opts.constraint && !opts.requires_target_only()) {
        constraint_workspace.allocate(execution, opts.constraint->uses_wide_mask());
    }
}

void DecoderBatch::State::initialize_prefix(Lane& lane, ResidentPrefixRead& reuse) {
    const auto& opts = lane.options;
    auto read = lane.prefill_lookup;
    if (lane.resident_prefix) {
        lane.restore_fallback = std::move(reuse);
        initialize_resident_prefix(lane);
        return;
    }
    if (read && read->usable_gqa > 0 && opts.has_prefix_restore()) {
        PrefixSnapshots snapshots;
        if (prefix_pool && read->usable_gdn > 0) {
            snapshots = prefix_pool->reserve_checkpoint();
            if (!snapshots.front()) {
                auto attention = std::make_shared<PrefixCacheRead>(*read);
                attention->usable_gdn = 0;
                attention->usable_draft = 0;
                read = std::move(attention);
            }
        }
        register_prefix_restore(lane, *read, snapshots);
    }
}

void DecoderBatch::State::finish_restore(Lane& lane, int restored) {
    lane.progress.advance(restored);
    lane.restored_prompt = lane.remaining_prompt() == 0;
    const int gqa = lane.request->cached_gqa_tokens;
    const int draft = lane.draft ? lane.draft->valid_prefix() : 0;
    prefix_stats.hits += static_cast<std::uint64_t>(restored != 0);
    prefix_stats.cached_tokens += restored;
    prefix_stats.gqa_restored_tokens += gqa;
    prefix_stats.gqa_read_only_tokens += gqa - restored;
    prefix_stats.draft_cached_rows += draft;
    prefix_stats.draft_misses += static_cast<std::uint64_t>(lane.draft && restored == 0);
}

static void align_prefix_cache_read(DecoderOptions& options) {
    const auto& read = options.prefix_cache_read;
    const auto unaligned = [](int end) {
        return end <= 0 || end % prefix_gdn_checkpoint_tokens != 0;
    };
    if (!read || ((read->matched_gdn == 0 || !unaligned(read->matched_gdn)) &&
                  (read->usable_gdn == 0 || !unaligned(read->usable_gdn)) &&
                  std::ranges::none_of(read->matched_gdn_endpoints, unaligned) &&
                  std::ranges::none_of(read->draft_ready_gdn_endpoints, unaligned))) {
        return;
    }
    auto aligned = std::make_shared<PrefixCacheRead>(*read);
    std::erase_if(aligned->matched_gdn_endpoints, unaligned);
    std::erase_if(aligned->draft_ready_gdn_endpoints, unaligned);
    if (unaligned(aligned->usable_gdn)) {
        aligned->usable_gdn = 0;
        const int maximum = std::min(read->usable_gqa, read->usable_gdn);
        const auto& candidates = options.mtp_steps != 0 ? aligned->draft_ready_gdn_endpoints
                                                        : aligned->matched_gdn_endpoints;
        for (const int end : candidates) {
            if (end <= maximum)
                aligned->usable_gdn = std::max(aligned->usable_gdn, end);
        }
        aligned->usable_draft = options.mtp_steps != 0 ? std::max(0, aligned->usable_gdn - 1) : 0;
    }
    if (unaligned(aligned->matched_gdn)) {
        aligned->matched_gdn = aligned->usable_gdn;
        for (const int end : aligned->matched_gdn_endpoints)
            aligned->matched_gdn = std::max(aligned->matched_gdn, end);
    }
    options.prefix_cache_read = std::move(aligned);
}

static void validate_admission_scores(const DecoderOptions& options, bool serial_output) {
    const int top = options.generated_top_logprobs;
    if (const auto& labels = options.label_token_ids;
        labels && (options.max_new_tokens != 0 || options.score_prompt || top != -1 ||
                   options.top_logits != 0 || labels->empty() ||
                   std::any_of(labels->begin(), labels->end(),
                               [](int label) { return label < 0 || label >= vocab_size; }))) {
        throw std::invalid_argument("Label scoring requires prefill and valid label IDs");
    }
    if ((options.score_prompt && top < 0) || top < -1 || top > decoder_max_generated_top_logprobs ||
        (top >= 0 &&
         (options.samples() || options.constraint || options.top_logits != 0 || serial_output))) {
        throw std::invalid_argument(
            "Generated logprobs require unconstrained greedy batch decoding");
    }
}
void DecoderBatch::State::validate_admission(DecoderOptions& options,
                                             const std::vector<int>& prompt,
                                             bool multimodal) const {
    validate_request(prompt, options, true);
    if (options.requires_target_only() || options.label_token_ids)
        options.mtp_steps = 0;
    align_prefix_cache_read(options);
    validate_admission_scores(options, output != nullptr);
    if (options.prefix_cache_salt.size() > decoder_prefix_max_salt_bytes) {
        throw std::invalid_argument("Prefix cache salt exceeds 256 bytes");
    }
    if (options.mtp_steps != 0 && !model.mtp_weights) {
        throw std::invalid_argument("Decoder batch requires draft weights for MTP");
    }
    if (multimodal && tp != nullptr) {
        throw std::invalid_argument(
            "Multimodal requests are not supported under tensor parallelism");
    }
}
void DecoderBatch::State::prepare_admission(Lane& lane, int slot) {
    lane.resident_prefix = options.resident_prefix_cache && !lane.options.prefix_cache_keys.empty();
    configure_checkpoint_loans(lane);
    auto reuse = prepare_resident_read(lane);
    if (tp_driver)
        tp_driver->create_peer_request(lane, peer_request_cache(lane));
    if (lane.options.top_logits > 0 || lane.options.label_token_ids) {
        lane.request->memory.transfers().logits.resize(vocab_size);
    }
    if (lane.options.samples())
        lane.sampling = request_sampling(lane.options);
    initialize(lane, slot, reuse);
}

[[noreturn]] void DecoderBatch::State::fail_admission(const CudaError& error,
                                                      std::optional<Lane>& lane) {
    const bool out_of_memory = error.status == cudaErrorMemoryAllocation;
    const auto pending = out_of_memory ? cudaGetLastError() : error.status;
    if (CudaError::terminal(pending)) {
        disable();
        if (!out_of_memory)
            throw;
        check(pending, "Check CUDA error after failed decoder admission");
    }
    drain("Drain failed decoder admission", &lane);
    if (!out_of_memory)
        throw;
    if (pending != cudaErrorMemoryAllocation) {
        check(pending, "Check CUDA error after failed decoder admission");
    }
    throw DecoderCapacityError("CUDA memory became unavailable during admission. Retry later.",
                               true);
}

int DecoderBatch::admit_impl(int slot, std::vector<int>&& original, const DecoderOptions& requested,
                             const std::vector<DecoderMedia>* media) {
    state_->require_ready();
    auto& lane = state_->slot_at(slot);
    if (lane || (requested.top_logits != 0 && state_->output == nullptr)) {
        throw std::invalid_argument("Decoder batch requires an empty slot and no top logits");
    }
    auto options = requested;
    auto input = media != nullptr ? prepare_input(original, *media, state_->model.memory) : nullptr;
    auto&& prompt = input ? std::move(input->prompt.token_ids) : std::move(original);
    state_->validate_admission(options, prompt, media != nullptr);
    if (options.max_new_tokens == 0 && !options.score_prompt && !options.label_token_ids) {
        lane.emplace(Lane{
            .request = nullptr,
            .prompt = std::move(prompt),
            .options = std::move(options),
            .prompt_logprobs = {},
        });
        if (input)
            original.clear();
        return 0;
    }
    try {
        DeviceScope device(state_->model.device);
        if (options.generated_top_logprobs >= 0 && state_->logprob_workspace == nullptr) {
            state_->logprob_readback =
                static_cast<GeneratedLogprobReadback*>(state_->execution.prepare_pinned_readback(
                    decoder_batch_max_lanes * sizeof(GeneratedLogprobReadback),
                    {
                        .allocate = "Allocate generated logprob readback",
                        .release = "Free generated logprob readback",
                    }));
            state_->logprob_workspace =
                state_->execution.allocate<std::byte>(generated_logprob_workspace_bytes());
        }
        if (input)
            validate_feature_device(*input, state_->model.device);
        reclaim_prefill_workspaces(state_->model.device);
        const auto resident = state_->reserve(
            static_cast<int>(prompt.size()), options,
            logit_adjustment_bytes(options) +
                (input ? input->prompt.positions.size() * sizeof(MropePosition) : 0));
        if (options.max_new_tokens != requested.max_new_tokens) {
            validate_request(prompt, options, true);
        }
        auto request =
            std::make_unique<Request>(state_->model.device, false, state_->request_cache(options));
        lane.emplace(Lane{
            .request = std::move(request),
            .prompt = std::move(prompt),
            .options = std::move(options),
            .prompt_logprobs = {},
        });
        lane->media = std::move(input);
        lane->resident_bytes = resident;
        state_->prepare_admission(*lane, slot);
        device.restore();
        state_->rotate_native_priority(slot);
        if (media != nullptr)
            original.clear();
        return lane->progress.position;
    } catch (const CheckpointLoanError&) {
        if (lane && media == nullptr)
            original = std::move(lane->prompt);
        state_->disable(true);
        throw;
    } catch (const CudaError& error) {
        if (lane && media == nullptr)
            original = std::move(lane->prompt);
        state_->fail_admission(error, lane);
    } catch (...) {
        if (lane && media == nullptr)
            original = std::move(lane->prompt);
        if (lane)
            state_->drain("Drain failed decoder admission", &lane);
        throw;
    }
}

void DecoderBatch::cancel(int slot) {
    state_->require_ready();
    auto& lane = state_->slot_at(slot);
    try {
        const DeviceScope device(state_->model.device);
        state_->retire(lane);
    } catch (...) {
        state_->disable();
        throw;
    }
}

std::size_t DecoderBatch::request_device_allocation_bytes() const {
    return request_bytes(*state_->storage);
}
bool DecoderBatch::available() const {
    return !state_->failed;
}

void DecoderBatch::generate_mtp(const std::vector<int>& prompt, const DecoderOptions& options,
                                SerialOutput& output, DecoderResult& result,
                                const std::vector<DecoderMedia>* media) {
    state_->output = &output;
    if (media != nullptr) {
        admit_multimodal(0, prompt, options, *media);
    } else {
        admit(0, prompt, options);
    }
    result.output_token_ids.reserve(options.max_new_tokens);
    const auto model_bytes = result.peak_device_allocation_bytes;
    const auto& lane = state_->storage->slots[0];
    bool prefix_pending = lane && (lane->prefix || lane->waiting_for_restore_slot);
    bool completion_claimed = false;
    while (completion_claimed || !state_->cancelled()) {
        if (prefix_pending) {
            const auto update = poll_prefix(0);
            if (update.pending) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            if (update.restored)
                result.cached_prompt_tokens = *update.restored;
            if (!lane)
                return;
        }
        DecoderBatchStepStats stats;
        const auto step = advance_chunked({true}, &stats).front();
        if (step.sampling_failed)
            throw DecoderSamplingError();
        if (step.constraint_failed)
            throw DecoderConstraintError();
        result.peak_device_allocation_bytes =
            std::max(result.peak_device_allocation_bytes, model_bytes + stats.peak_request_bytes +
                                                              stats.sampling_workspace_bytes +
                                                              stats.constraint_workspace_bytes);
        result.mtp_rounds += static_cast<std::size_t>(step.mtp_drafted_tokens > 0);
        result.mtp_accepted_tokens += step.mtp_accepted_tokens;
        result.mtp_drafted_tokens += step.mtp_drafted_tokens;
        prefix_pending = step.prefix_pending;
        if (!step.finish_reason)
            continue;
        result.finish_reason = *step.finish_reason;
        if (!prefix_pending)
            return;
        completion_claimed = static_cast<bool>(options.claim_completion);
    }
    cancel(0);
    result.finish_reason = DecoderFinishReason::cancelled;
}
Steps DecoderBatch::advance(const Selection& selected) {
    const std::span priority(state_->storage->native_priority.data(), state_->options.max_lanes);
    return state_->advance(selected, priority, false, nullptr);
}
Steps DecoderBatch::advance_chunked(const Selection& selected, DecoderBatchStepStats* stats) {
    const std::span priority(state_->storage->native_priority.data(), state_->options.max_lanes);
    return advance_chunked(selected, priority, stats);
}

Steps DecoderBatch::advance_chunked(const Selection& selected, std::span<const int> priority,
                                    DecoderBatchStepStats* stats) {
    return state_->advance(selected, priority, true, stats);
}
}
