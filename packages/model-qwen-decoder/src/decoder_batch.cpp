#include "sglang/decoder_media_internal.h"
#include "sglang/decoder_prefill.h"
#include "sglang/model_qwen_sampling/detail/sampling_kernels.h"
#include "sglang/parallel/client.h"
#include "sglang/prefill_fp8.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/runtime/cache/prefix_cache_layout.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/runtime/execution/decoder_batch_state.h"
#include "sglang/runtime/execution/tp_verify_graph.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace sglang {
namespace decoder {

int Lane::remaining_prompt() const {
    return progress.remaining_prompt(prompt_size);
}
int Lane::remaining_output() const {
    return progress.remaining_output(options);
}
int Lane::capacity() const {
    return RequestProgress::capacity(prompt_size, options);
}
int Lane::proposals() const {
    return std::min(options.mtp_steps, remaining_output() - 1);
}

int Lane::prefill_rows() const {
    if (!resident_prefix)
        return remaining_prompt();
    constexpr int grant_rows = 8192;
    return std::min(remaining_prompt(), grant_rows - (progress.position % grant_rows));
}

ForwardLane Lane::input() const {
    const int pos = progress.position;
    if (remaining_prompt() != 0)
        return {
            request.get(),
            prompt[pos],
            pos,
            TextGdnMode::prefill,
            media ? media_prefill.feature(pos) : nullptr,
            media ? media_prefill.positions + pos : nullptr,
        };
    const int rot = media ? pos + media->prompt.next_position - prompt_size : -1;
    return {request.get(), progress.last_token, pos, TextGdnMode::decode, nullptr, nullptr, rot};
}

void Lane::record_decode_input(cudaStream_t stream) {
    prompt.push_back(progress.last_token);
    if (!draft || peer_draft || draft->valid_prefix() >= progress.position)
        return;
    MtpRound tail{};
    tail.draft = draft.get();
    tail.media = media ? &media_prefill : nullptr;
    auto in =
        tail.draft_input(progress.position - 1, progress.last_token, request->work.normalized);
    MtpDraftRequest::enqueue_wave(&in, 1, false, stream);
}

void Lane::finish_round(MtpRound& round, DecoderBatchStep& result, cudaStream_t stream,
                        const MtpRound::Cancel& cancel, MtpDraftInput* repair) {
    result.mtp_drafted_tokens = round.drafted;
    result.mtp_verified_rows = round.rows();
    try {
        const bool scored = round.target->needs_generated_logprobs();
        const int stop = options.text_stop && (!cancel || !cancel())
                             ? round.text_stop_after(options, progress)
                             : 0;
        const bool ok = round.commit(
            [&](int token, const Bf16*, bool accepted, int row) {
                if (!result.token) {
                    result.token = token;
                    if (scored)
                        result.generated_logprobs = round.target->generated_logprobs(row);
                } else {
                    const int i = result.extra_token_count++;
                    result.extra_tokens[i] = token;
                    if (scored)
                        result.extra_generated_logprobs[i] = round.target->generated_logprobs(row);
                }
                result.mtp_accepted_tokens += accepted;
                result.finish_reason = progress.commit_single(options, token, false);
                if (row + 1 == stop && result.finish_reason != DecoderFinishReason::cancelled)
                    result.finish_reason = DecoderFinishReason::stop;
                return !result.finish_reason;
            },
            stream, cancel, repair);
        if (!ok)
            result.finish_reason = DecoderFinishReason::cancelled;
    } catch (const DecoderSamplingError&) {
        round.target->commit(round.consumed);
        result.sampling_failed = true;
        return;
    } catch (const DecoderConstraintError&) {
        round.target->commit(round.consumed);
        result.constraint_failed = true;
        return;
    }
    if (result.extra_token_count != 0)
        result.extra_token = result.extra_tokens.front();
    progress.advance(round.consumed);
    if (resident_prefix)
        prompt.insert(prompt.end(), round.tokens.begin(), round.tokens.begin() + round.consumed);
}

namespace batch_detail {

BatchStorage::BatchStorage(int device, std::shared_ptr<const Allocations> memory, bool resident)
    : weights(std::move(memory)), retired(device, resident) {
}

std::size_t request_bytes(const BatchStorage& storage) {
    std::size_t bytes = 0;
    for (const auto& lane : storage.slots) {
        if (lane && lane->request) {
            bytes += lane->request->memory.bytes();
            if (lane->draft)
                bytes += lane->draft->device_allocation_bytes();
        }
    }
    return bytes;
}
}
}

namespace {

constexpr int first_prefill_checkpoint_distance = 1 << 10;
static_assert(first_prefill_checkpoint_distance % prefix_gdn_checkpoint_tokens == 0);

int aligned_checkpoint(int end) {
    return end / prefix_gdn_checkpoint_tokens * prefix_gdn_checkpoint_tokens;
}

int max_resident_restore(const Lane& lane) {
    return lane.options.score_prompt
               ? std::min(lane.options.prompt_logprob_start, lane.prompt_size - 1)
               : lane.prompt_size;
}

CacheLoanRestoreRank checkpoint_dest(Request& req, cudaStream_t s) {
    return {
        {
            req.states.front().history,
            req.states.front().recurrent,
            req.work.hidden,
            req.work.residual,
        },
        s,
    };
}

int cacheable_draft_rows(const Lane& lane, int end) {
    if (!lane.draft)
        return 0;
    const int loc = std::min(end - 1, lane.draft->valid_prefix());
    if (!lane.peer_request)
        return loc;
    return lane.peer_draft ? std::min(loc, lane.peer_draft->valid_prefix()) : 0;
}

void publish_resident_pages(const DecoderBatch::State& st, Lane& lane, int target_rows,
                            int draft_rows, bool include_tail) {
    const auto& keys = lane.options.prefix_cache_keys;
    const auto pub = [&](const PrefixPages& pages, int& full, int rows, bool draft) {
        rows = std::min(rows, keys.front()->cacheable_tokens() - static_cast<int>(draft));
        const auto store = [&](int b, int e) {
            st.prefix_pool->publish_pages(keys, {pages.data() + (b / mxfp8_page_size), b, e},
                                          draft);
        };
        while (full + prefix_gqa_chunk_tokens <= rows) {
            store(full, full + prefix_gqa_chunk_tokens);
            full += prefix_gqa_chunk_tokens;
        }
        if (include_tail && rows > 0 && rows % prefix_gqa_chunk_tokens != 0)
            store(rows / prefix_gqa_chunk_tokens * prefix_gqa_chunk_tokens, rows);
    };
    pub(lane.request->shared_prefix_pages, lane.resident_target_end, target_rows, false);
    if (lane.draft)
        pub(lane.draft->resident_prefix_pages(), lane.resident_draft_end, draft_rows, true);
}

void apply_resident_read(DecoderBatch::State& st, Lane& lane, const ResidentPrefixRead& hit) {
    int restored = 0;
    if (st.checkpoint_loans.value_or(false)) {
        const int lim = std::min({
            max_resident_restore(lane),
            hit.gqa_tokens,
            hit.matched_gdn,
            lane.draft ? hit.draft_rows + 1 : hit.gqa_tokens,
        });
        if (lim > hit.gdn_tokens) {
            std::array<CacheLoanRestoreRank, SGLANG_SEQUENCE_CACHE_MAX_RANKS> dst{
                checkpoint_dest(*lane.request, st.execution.stream()),
            };
            if (lane.peer_request)
                dst[1] = checkpoint_dest(*lane.peer_request, st.tp->peer_stream);
            restored = st.prefix_pool->restore_checkpoint(lane.options.prefix_cache_keys, lim,
                                                          hit.gdn_tokens, dst);
        }
    }
    lane.request->cached_gqa_tokens = hit.gqa_tokens;
    if (lane.peer_request)
        lane.peer_request->cached_gqa_tokens = hit.gqa_tokens;
    lane.resident_target_end = hit.gqa_tokens / prefix_gqa_chunk_tokens * prefix_gqa_chunk_tokens;
    lane.resident_draft_end = hit.draft_rows / prefix_gqa_chunk_tokens * prefix_gqa_chunk_tokens;
    if (lane.draft)
        lane.draft->commit_restored_prefix(hit.draft_rows);
    if (lane.peer_draft)
        lane.peer_draft->commit_restored_prefix(hit.draft_rows);
    if (restored == 0) {
        if (hit.gdn[0]) {
            restore_prefill_snapshot(*lane.request, *hit.gdn[0], st.execution.stream());
            synchronize_cuda(st.execution.stream(), "Complete resident decoder checkpoint restore");
        }
        if (lane.peer_request && hit.gdn[1]) {
            const DeviceScope dev(st.tp->peer_device);
            restore_prefill_snapshot(*lane.peer_request, *hit.gdn[1], st.tp->peer_stream);
            synchronize_cuda(st.tp->peer_stream, "Complete resident peer checkpoint restore");
        }
    }
    const int done = restored != 0 ? restored : hit.gdn_tokens;
    lane.progress.advance(done);
    lane.restored_prompt = lane.remaining_prompt() == 0;
    auto& ps = st.prefix_stats;
    ps.gqa_matched_tokens += hit.gqa_tokens;
    ps.gdn_matched_tokens += hit.matched_gdn;
    ps.hits += static_cast<std::uint64_t>(done != 0);
    ps.cached_tokens += done;
    ps.gqa_restored_tokens += lane.request->cached_gqa_tokens;
    ps.gqa_read_only_tokens += lane.request->cached_gqa_tokens - done;
    ps.draft_cached_rows += lane.draft ? lane.draft->valid_prefix() : 0;
    ps.draft_misses += static_cast<std::uint64_t>(lane.draft && done == 0);
    st.prefix_pool->commit_lookup(hit, lane.options.prefix_cache_keys,
                                  restored == 0 ? hit.gdn_tokens : 0);
}

void validate_admission(const DecoderBatch::State& st, DecoderOptions& opt,
                        const std::vector<int>& prompt, bool mm) {
    validate_request(prompt, opt, true);
    if (opt.requires_target_only() || opt.label_token_ids)
        opt.mtp_steps = 0;
    const int top = opt.generated_top_logprobs;
    if (const auto& l = opt.label_token_ids;
        l && (opt.max_new_tokens != 0 || opt.score_prompt || top != -1 || opt.top_logits != 0 ||
              l->empty() ||
              std::any_of(l->begin(), l->end(), [](int id) { return id < 0 || id >= vocab_size; })))
        throw std::invalid_argument("Label scoring requires prefill and valid label IDs");
    if ((opt.score_prompt && top < 0) || top < -1 || top > decoder_max_generated_top_logprobs ||
        (top >= 0 && (opt.samples() || opt.constraint || opt.top_logits != 0)))
        throw std::invalid_argument(
            "Generated logprobs require unconstrained greedy batch decoding");
    if (opt.prefix_cache_salt.size() > decoder_prefix_max_salt_bytes)
        throw std::invalid_argument("Prefix cache salt exceeds 256 bytes");
    if (opt.mtp_steps != 0 && !st.model.mtp_weights)
        throw std::invalid_argument("Decoder batch requires draft weights for MTP");
    if (mm && st.tp != nullptr)
        throw std::invalid_argument(
            "Multimodal requests are not supported under tensor parallelism");
}

std::array<std::size_t, 2> reserve_memory(const DecoderBatch::State& st, int prompt,
                                          DecoderOptions& req, std::size_t extra) {
    if (!st.residency.resident())
        return {};
    std::array<std::size_t, 2> charged{};
    for (const auto& lane : st.storage->slots)
        if (lane) {
            charged[0] += lane->resident_bytes[0];
            charged[1] += lane->resident_bytes[1];
        }
    const int heads = st.tp != nullptr ? gqa_rank_geometry.kv_heads : mxfp8_kv_heads;
    std::array<RequestMemoryBudget, 2> ranks{
        RequestMemoryBudget{
            &st.storage->retired,
            st.residency.capacity(),
            charged[0],
            extra,
            st.model.device,
            heads,
        },
        {},
    };
    if (st.peer_residency) {
        auto* ret = st.storage->peer_retired ? &*st.storage->peer_retired : nullptr;
        ranks[1] = {ret, st.peer_residency->capacity(), charged[1], 0, st.tp->peer_device, heads};
    }
    return reserve_request_memory(req, prompt, ranks, st.tp != nullptr ? 2 : 1,
                                  st.prefix_pool != nullptr);
}

void prepare_lane_verification(DecoderBatch::State& st, Lane& lane, int slot, cudaStream_t s) {
    const auto& opts = lane.options;
    if (lane.resident_bytes[0] == 0)
        return;
    if (const int rows = reserved_verification_rows(opts.max_new_tokens, opts.mtp_steps);
        rows != 0) {
        const auto& win = st.storage->verification_winners;
        auto* rb =
            win ? win.get() + (static_cast<std::size_t>(slot) * target_verify_max_rows) : nullptr;
        lane.verification = std::make_unique<TargetVerification>(
            *lane.request, lane.capacity(), lane.prompt_size, rows, s,
            std::shared_ptr<TextLogitCandidate>(win, rb), opts.generated_top_logprobs,
            st.tp != nullptr);
        if (st.tp_driver)
            st.tp_driver->prepare_peer_verification(lane, lane.prompt_size, rows);
    }
    if (lane.sampling && !opts.requires_target_only() && (st.sampling_workspace == nullptr))
        st.sampling_workspace = st.execution.allocate<std::byte>(sampling_workspace_bytes());
    if (opts.constraint && !opts.requires_target_only())
        st.constraint_workspace.allocate(st.execution, opts.constraint->uses_wide_mask());
}

std::pair<PrefixPages, PrefixPages> reserve_lane_prefix(DecoderBatch::State& st,
                                                        const ResidentPrefixRead& reuse,
                                                        int req_cap, bool mtp) {
    if (!st.prefix_pool)
        return {};
    try {
        PrefixPages target = st.prefix_pool->reserve_pages(reuse, req_cap, false);
        PrefixPages draft =
            mtp ? st.prefix_pool->reserve_pages(reuse, req_cap, true) : PrefixPages{};
        return {std::move(target), std::move(draft)};
    } catch (const PrefixCapacityError& e) {
        throw DecoderCapacityError(e.what(), e.retryable);
    }
}

ResidentPrefixRead lookup_resident_prefix(DecoderBatch::State& st, const Lane& lane) {
    if (!lane.resident_prefix)
        return {};
    if (st.options.prefix_gdn_slots == 0 && !st.checkpoint_loans) {
        const int devs[] = {
            st.model.device,
            (st.tp != nullptr) ? st.tp->peer_device : st.model.device,
        };
        st.checkpoint_loans =
            st.prefix_pool->enable_checkpoint_loans({devs, (st.tp != nullptr) ? 2U : 1U});
    }
    return st.prefix_pool->lookup(lane.options.prefix_cache_keys, max_resident_restore(lane),
                                  lane.options.mtp_steps != 0);
}

RequestBlockCache* peer_block_cache(const DecoderBatch::State& st, const Lane& lane) {
    if (st.tp == nullptr || !lane.resident_prefix)
        return nullptr;
    if (!st.storage->peer_retired)
        st.storage->peer_retired.emplace(st.tp->peer_device);
    return &*st.storage->peer_retired;
}

void prepare_admission(DecoderBatch::State& st, Lane& lane, int slot) {
    auto* const s = st.execution.stream();
    const auto& opts = lane.options;
    lane.resident_prefix = st.options.resident_prefix_cache && !opts.prefix_cache_keys.empty();
    auto const reuse = lookup_resident_prefix(st, lane);
    auto* const peer_cache = peer_block_cache(st, lane);
    if (st.tp_driver)
        st.tp_driver->create_peer_request(lane, peer_cache);
    if (opts.top_logits > 0 || opts.label_token_ids)
        lane.request->memory.transfers().logits.resize(vocab_size);
    if (opts.samples())
        lane.sampling = request_sampling(opts);
    const auto [req_cap, res_lim] = KvResidencyPolicy::request_storage(
        lane.prompt_size, lane.capacity(), opts.incremental_kv && !st.prefix_pool);
    auto [target_pages, draft_pages] = reserve_lane_prefix(st, reuse, req_cap, opts.mtp_steps != 0);
    auto* rcache = st.residency.resident() ? &st.storage->retired : nullptr;
    if (opts.mtp_steps != 0) {
        const auto* dslab = st.prefix_pool ? st.prefix_pool->draft().get() : nullptr;
        lane.draft = std::make_unique<MtpDraftRequest>(
            st.model.mtp_weights, lane.capacity(), rcache,
            MtpDraftRequest::PrefixStorage{dslab, std::move(draft_pages), &reuse});
    }
    const auto* slab = st.prefix_pool ? st.prefix_pool->target().get() : nullptr;
    const int heads = (st.tp != nullptr) ? gqa_rank_geometry.kv_heads : mxfp8_kv_heads;
    lane.request->initialize(
        req_cap, s, RequestKvStorage{res_lim, heads, slab, 0, std::move(target_pages), &reuse});
    if (opts.adjusts_logits(0))
        st.adjusted_workspace.prepare(st.execution, *lane.request, opts, s);
    if (lane.media)
        lane.media_prefill = upload_media_positions(*lane.request, *lane.media, s);
    lane.request->prefix_checkpoint_outputs = lane.resident_prefix;
    lane.request->reset(s);
    if (st.tp_driver)
        st.tp_driver->initialize_peer(lane, req_cap, res_lim, slab, reuse,
                                      st.prefix_pool ? st.prefix_pool->draft().get() : nullptr,
                                      peer_cache);
    prepare_lane_verification(st, lane, slot, s);
    check(cudaStreamSynchronize(s), "Initialize decoder batch slot");
    if (lane.resident_prefix)
        apply_resident_read(st, lane, reuse);
}

[[noreturn]] void fail_admission(DecoderBatch::State& st, const CudaError& err,
                                 std::optional<Lane>& lane) {
    const bool oom = err.status == cudaErrorMemoryAllocation;
    const auto pend = oom ? cudaGetLastError() : err.status;
    if (CudaError::terminal(pend)) {
        st.disable();
        if (!oom)
            throw;
        check(pend, "Check CUDA error after failed decoder admission");
    }
    st.drain("Drain failed decoder admission", &lane);
    if (!oom)
        throw;
    if (pend != cudaErrorMemoryAllocation)
        check(pend, "Check CUDA error after failed decoder admission");
    throw DecoderCapacityError("CUDA memory became unavailable during admission. Retry later.",
                               true);
}
}

DecoderBatch::State::State(const Decoder::Model& owner, DecoderBatchOptions opts,
                           Decoder::TpRuntime* parallel)
    : model(owner), options(opts),
      residency(KvResidencyPolicy::Options{opts.resident_memory_limit}),
      storage(std::make_shared<BatchStorage>(owner.device, owner.memory, residency.resident())),
      execution(model.device), tp(parallel),
      tp_driver((parallel != nullptr) ? std::make_unique<TpDriver>(owner, *parallel) : nullptr) {
    validate_batch_options(options);
    if (!options.scheduler_priority)
        std::iota(storage->native_priority.begin(),
                  storage->native_priority.begin() + options.max_lanes, 0);
    DeviceScope dev(model.device);
    if (residency.resident() || options.resident_prefix_cache || options.prefix_gqa_pages != 0 ||
        options.prefix_gdn_slots != 0) {
        std::vector<int> devs{model.device};
        if (tp != nullptr)
            devs.push_back(tp->peer_device);
        prefix_pool = std::make_unique<PrefixResidency>(devs, options.resident_prefix_cache,
                                                        model.mtp_weights != nullptr,
                                                        PrefixResidencyCapacity{
                                                            options.max_lanes,
                                                            options.prefix_gqa_pages,
                                                            options.prefix_gdn_slots,
                                                        });
    }
    if (options.cuda_graphs && (tp == nullptr))
        storage->verification_graph.emplace(execution);
    if (residency.resident() && model.mtp_weights)
        storage->verification_winners = prepare_verification_winners(options.max_lanes);
    execution.open_stream(storage);
    storage->tc_vocab =
        model.tc_vocab
            ? prepare_tc_vocab_scratch(execution, options.max_lanes >= 4, residency.resident(),
                                       (tp != nullptr) && options.max_lanes >= 2)
            : nullptr;
    if (options.max_lanes >= wide_mtp_lanes && options.max_num_batched_tokens >= wide_mtp_rows &&
        model.mtp_weights && storage->tc_vocab) {
        wide_mtp_limit =
            (tp != nullptr) ? std::min(max_wide_mtp_lanes, wide_mtp_lanes * 2) : max_wide_mtp_lanes;
        if ((tp != nullptr) && std::getenv("SGLANG_DISABLE_TP2_WIDE_VERIFY") != nullptr)
            wide_mtp_limit = 0;
    }
    if (options.resident_memory_limit) {
        residency.measure_available(available_device_bytes());
        if (tp != nullptr) {
            peer_residency.emplace(KvResidencyPolicy::Options{options.resident_memory_limit});
            peer_residency->measure_available(
                DeviceArena::current(tp->peer_device)->available_bytes());
        }
    }
    dev.restore();
}

DecoderBatch::State::~State() {
    if (prefix_pool)
        disable();
}

void DecoderBatch::State::retire(std::optional<Lane>& lane, bool pub_gen) const {
    if (!lane)
        return;
    if (prefix_pool && lane->request)
        synchronize_cuda(execution.stream(), "Fence resident decoder lane retirement");
    if (tp_driver)
        tp_driver->drain_peer(*lane);
    if (pub_gen)
        publish_resident_decode_pages(*lane);
    if (lane->request)
        lane->request->memory.recycle_after_completion();
    if (lane->draft && (lane->resident_bytes[0] != 0 || lane->resident_prefix))
        lane->draft->recycle_after_completion();
    lane.reset();
}

void DecoderBatch::State::drain(const char* op, std::optional<Lane>* lane) {
    try {
        const DeviceScope dev(model.device);
        check(cudaStreamSynchronize(execution.stream()), op);
        if (lane != nullptr)
            retire(*lane);
    } catch (...) {
        disable();
        throw;
    }
}

void DecoderBatch::State::fail_step(bool recoverable) {
    if (failed)
        return;
    if (!recoverable || execution.verification_graph_failed()) {
        disable();
        return;
    }
    drain("Drain failed decoder batch step");
    for (auto& lane : storage->slots)
        retire(lane);
}

void DecoderBatch::State::require_ready() {
    if (failed)
        throw std::runtime_error("Decoder batch is unavailable");
    try {
        storage->retired.check_releases();
        if (storage->peer_retired)
            storage->peer_retired->check_releases();
    } catch (const CudaError&) {
        disable();
        throw;
    }
}

void DecoderBatch::State::disable(bool retain_unfenced) noexcept {
    if (failed)
        return;
    failed = true;
    const bool fenced = !tp_driver || tp_driver->sync_peer_stream();
    if (!fenced && prefix_pool)
        prefix_pool->quarantine();
    try {
        const DeviceScope dev(model.device);
        execution.close();
    } catch (...) {
        if (prefix_pool)
            prefix_pool->quarantine();
        return;
    }
    if (retain_unfenced && !fenced)
        return;
    storage->slots = {};
    storage->decode_graphs = {};
    storage->verification_graph.reset();
}

void DecoderBatch::State::plan_prefill_checkpoints(Lane& lane) {
    static_assert(text_gdn_max_prefill_checkpoints == prefix_prefill_retention_limit);
    lane.prefill_endpoint_count = 0;
    const int primary = aligned_checkpoint(lane.prompt_size);
    const int retained = aligned_checkpoint(lane.options.prompt_retention_end);
    const auto& keys = lane.options.prefix_cache_keys;
    const bool keep =
        retained > primary - first_prefill_checkpoint_distance && retained > 0 &&
        retained < primary && !lane.media && lane.resident_prefix &&
        lane.options.publish_prefix_checkpoints && !keys.empty() &&
        std::ranges::all_of(
            keys, [&](const auto& k) { return k && k->cacheable_tokens() >= retained; });
    for (int d = 0;; d = d == 0 ? first_prefill_checkpoint_distance : d * 2) {
        const int end = d == first_prefill_checkpoint_distance && keep ? retained : primary - d;
        if (end <= lane.progress.position)
            break;
        ++prefix_stats.prefill_checkpoints_planned;
        lane.prefill_endpoints[lane.prefill_endpoint_count++] = end;
    }
    std::reverse(lane.prefill_endpoints.begin(),
                 lane.prefill_endpoints.begin() + lane.prefill_endpoint_count);
}

DecoderBatch::State::PrefillCheckpointBatch
DecoderBatch::State::prepare_prefill_checkpoints(PrefillRows& rows) {
    PrefillCheckpointBatch batch;
    for (int slot = 0; slot < options.max_lanes; ++slot) {
        const auto& lane = storage->slots[slot];
        if (rows[slot] <= 0 || !lane || lane->prefill_endpoint_count <= 0)
            continue;
        const int beg = lane->progress.position;
        const auto* endp = lane->prefill_endpoints.begin() + lane->prefill_endpoint_count;
        const auto* first = std::upper_bound(lane->prefill_endpoints.begin(), endp, beg);
        const auto* last = std::upper_bound(first, endp, beg + rows[slot]);
        for (const auto* ep = first; ep != last; ++ep) {
            if (auto ex = prefix_pool->find_checkpoint(lane->options.prefix_cache_keys, *ep);
                ex.front()) {
                auto& pts = batch.local[slot];
                pts[pts.size() - ++batch.retained[slot]] = {*ep, std::move(ex.front())};
                continue;
            }
            auto snaps = prefix_pool->reserve_checkpoint();
            if (!snaps.front()) {
                const auto nz = [](int c) { return c != 0; };
                if (std::any_of(batch.counts.begin(), batch.counts.end(), nz) ||
                    std::any_of(batch.retained.begin(), batch.retained.end(), nz)) {
                    rows[slot] = *ep - beg - 1;
                    break;
                }
                ++prefix_stats.prefill_checkpoints_declined;
                continue;
            }
            const int i = batch.counts[slot]++;
            batch.local[slot][i] = {*ep, std::move(snaps[0])};
            batch.peer[slot][i] = {*ep, std::move(snaps[1])};
        }
    }
    return batch;
}

void DecoderBatch::State::publish_resident_prefill(const PrefillRows& rows,
                                                   PrefillCheckpointBatch& entries) {
    if (!prefix_pool || !options.resident_prefix_cache)
        return;
    bool any = false;
    for (int s = 0; s < options.max_lanes; ++s)
        any |= rows[s] > 0 && storage->slots[s] && storage->slots[s]->resident_prefix;
    if (!any)
        return;
    synchronize_cuda(execution.stream(), "Fence resident prefill publication");
    if (tp != nullptr) {
        const DeviceScope dev(tp->peer_device);
        synchronize_cuda(tp->peer_stream, "Fence resident peer prefill publication");
    }
    for (int s = 0; s < options.max_lanes; ++s) {
        if (rows[s] == 0 || !storage->slots[s] || !storage->slots[s]->resident_prefix)
            continue;
        auto& lane = *storage->slots[s];
        const int end = lane.progress.position + rows[s];
        auto& pts = entries.local[s];
        const auto pub = [&](PrefillCheckpoint& pt) {
            publish_resident_pages(*this, lane, pt.end, cacheable_draft_rows(lane, pt.end), true);
            ++prefix_stats.prefill_checkpoints_resident;
        };
        const int cap = entries.counts[s];
        auto reused = pts.rbegin();
        const auto rend = reused + entries.retained[s];
        for (int i = 0; i <= cap; ++i) {
            while (reused != rend && (i == cap || reused->end < pts[i].end)) {
                pub(*reused);
                (reused++)->snapshot.reset();
            }
            if (i == cap)
                break;
            pub(pts[i]);
            prefix_pool->publish_checkpoint(lane.options.prefix_cache_keys, pts[i].end,
                                            {pts[i].snapshot, entries.peer[s][i].snapshot});
            pts[i].snapshot.reset();
            entries.peer[s][i].snapshot.reset();
            ++prefix_stats.prefill_checkpoints_published;
        }
        publish_resident_pages(*this, lane, end, cacheable_draft_rows(lane, end),
                               end == lane.prompt_size);
    }
}

void DecoderBatch::State::publish_resident_decode_pages(Lane& lane) const {
    const int end = lane.progress.position;
    if (end <= lane.prompt_size)
        return;
    for (auto& key : lane.options.prefix_cache_keys) {
        key = std::make_shared<PrefixCacheKeys>(key);
        while (key->tokens() < end)
            key->append(lane.prompt.at(key->tokens()));
    }
    publish_resident_pages(*this, lane, end, cacheable_draft_rows(lane, end), true);
}

DecoderBatch::DecoderBatch(const Decoder& decoder, DecoderBatchOptions options)
    : state_(std::make_unique<State>(*decoder.model_, options, decoder.tp_.get())) {
}

DecoderBatch::~DecoderBatch() {
    auto* tp = state_->tp;
    const auto* s = state_->execution.stream();
    if ((tp == nullptr) || (s == nullptr) || tp->verification_capture_stream != s)
        return;
    if (!tp_verify_graph::close(tp->verification_capture, *tp->group))
        return;
    tp->verification_capture_stream = nullptr;
    tp->verification_capture_disabled = false;
}

int DecoderBatch::admit(int slot, std::vector<int>&& prompt, const DecoderOptions& options) {
    return admit_impl(slot, std::move(prompt), options, nullptr);
}

int DecoderBatch::admit_multimodal(int slot, std::vector<int>&& prompt,
                                   const DecoderOptions& options,
                                   const std::vector<DecoderMedia>& media) {
    return admit_impl(slot, std::move(prompt), options, &media);
}

namespace {

void ensure_logprob_workspace(DecoderBatch::State& st, const DecoderOptions& opt) {
    if (opt.generated_top_logprobs < 0 || (st.logprob_workspace != nullptr))
        return;
    st.logprob_readback =
        static_cast<GeneratedLogprobReadback*>(st.execution.prepare_pinned_readback(
            decoder_batch_max_lanes * sizeof(GeneratedLogprobReadback),
            {
                .allocate = "Allocate generated logprob readback",
                .release = "Free generated logprob readback",
            }));
    st.logprob_workspace = st.execution.allocate<std::byte>(generated_logprob_workspace_bytes());
}

Lane make_lane(std::unique_ptr<Request> req, std::vector<int> prompt, DecoderOptions opt) {
    Lane out;
    out.request = std::move(req);
    out.prompt = std::move(prompt);
    out.options = std::move(opt);
    return out;
}

void restore_prompt_on_error(std::optional<Lane>& lane, std::vector<int>& orig, bool has_media) {
    if (lane && !has_media)
        orig = std::move(lane->prompt);
}

void rotate_native_priority(const DecoderBatch::State& st, int slot) {
    if (st.options.scheduler_priority)
        return;
    auto& ord = st.storage->native_priority;
    auto* end = ord.begin() + st.options.max_lanes;
    auto* prev = std::find(ord.begin(), end, slot);
    std::rotate(prev, prev + 1, end);
}
}

int DecoderBatch::admit_impl(int slot, std::vector<int>&& orig, const DecoderOptions& requested,
                             const std::vector<DecoderMedia>* media) {
    state_->require_ready();
    if (slot < 0 || slot >= state_->options.max_lanes)
        throw std::out_of_range("Invalid decoder batch slot");
    auto& lane = state_->storage->slots[slot];
    if (lane || requested.top_logits != 0)
        throw std::invalid_argument("Decoder batch requires an empty slot and no top logits");
    auto opt = requested;
    auto input = (media != nullptr) ? prepare_input(orig, *media, state_->model.memory) : nullptr;
    auto&& prompt = input ? std::move(input->prompt.token_ids) : std::move(orig);
    validate_admission(*state_, opt, prompt, media != nullptr);
    if (opt.max_new_tokens == 0 && !opt.score_prompt && !opt.label_token_ids) {
        lane.emplace(make_lane(nullptr, std::move(prompt), std::move(opt)));
        if (input)
            orig.clear();
        return 0;
    }
    try {
        DeviceScope dev(state_->model.device);
        ensure_logprob_workspace(*state_, opt);
        if (input)
            validate_feature_device(*input, state_->model.device);
        reclaim_prefill_workspaces(state_->model.device);
        const auto res = reserve_memory(
            *state_, static_cast<int>(prompt.size()), opt,
            logit_adjustment_bytes(opt) +
                (input ? input->prompt.positions.size() * sizeof(MropePosition) : 0));
        if (opt.max_new_tokens != requested.max_new_tokens)
            validate_request(prompt, opt, true);
        auto* rcache = state_->residency.resident() ? &state_->storage->retired : nullptr;
        lane.emplace(make_lane(std::make_unique<Request>(state_->model.device, rcache),
                               std::move(prompt), std::move(opt)));
        lane->media = std::move(input);
        lane->resident_bytes = res;
        prepare_admission(*state_, *lane, slot);
        dev.restore();
        rotate_native_priority(*state_, slot);
        if (media != nullptr)
            orig.clear();
        return lane->progress.position;
    } catch (const CheckpointLoanError&) {
        restore_prompt_on_error(lane, orig, media != nullptr);
        state_->disable(true);
        throw;
    } catch (const CudaError& err) {
        restore_prompt_on_error(lane, orig, media != nullptr);
        fail_admission(*state_, err, lane);
    } catch (...) {
        restore_prompt_on_error(lane, orig, media != nullptr);
        if (lane)
            state_->drain("Drain failed decoder admission", &lane);
        throw;
    }
}

void DecoderBatch::cancel(int slot) {
    state_->require_ready();
    if (slot < 0 || slot >= state_->options.max_lanes)
        throw std::out_of_range("Invalid decoder batch slot");
    try {
        const DeviceScope dev(state_->model.device);
        state_->retire(state_->storage->slots[slot]);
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

void DecoderBatch::release_retired_allocations() try {
    auto& st = *state_->storage;
    std::exception_ptr err;
    try {
        st.retired.clear();
    } catch (...) {
        err = std::current_exception();
    }
    if (st.peer_retired)
        st.peer_retired->clear();
    if (err)
        std::rethrow_exception(err);
} catch (...) {
    state_->disable();
    throw;
}

DecoderPrefixCacheStats DecoderBatch::prefix_cache_stats() const {
    auto s = state_->prefix_stats;
    const auto& st = *state_->storage;
    s.pending_release_bytes = st.retired.pending_bytes();
    s.failed_release_bytes = st.retired.failed_release_bytes();
    if (st.peer_retired) {
        s.pending_release_bytes += st.peer_retired->pending_bytes();
        s.failed_release_bytes += st.peer_retired->failed_release_bytes();
    }
    if (state_->prefix_pool) {
        const auto r = state_->prefix_pool->stats();
        s.device_bytes = r.device_bytes;
        s.draft_device_bytes = r.draft_device_bytes;
        s.entries = r.entries;
        s.pages = r.pages;
        s.draft_pages = r.draft_pages;
        s.gqa_page_capacity = r.gqa_page_capacity;
        s.gdn_slot_capacity = r.gdn_slot_capacity;
        s.evictions = r.evictions;
        s.gqa_resident_hits = r.gqa_resident_hits;
        s.gqa_resident_tokens = r.gqa_resident_tokens;
        s.gdn_resident_hits = r.gdn_resident_hits;
        s.gdn_resident_tokens = r.gdn_resident_tokens;
    }
    return s;
}

void DecoderBatch::reset_prefix_cache() {
    state_->require_ready();
    auto& slots = state_->storage->slots;
    if (std::any_of(slots.begin(), slots.end(), [](const auto& s) { return s.has_value(); }))
        throw std::logic_error("Cannot reset prefix cache with active decoder slots");
    if (state_->prefix_pool)
        (*state_->prefix_pool).reset();
}

Steps DecoderBatch::advance_chunked(const Selection& selected, std::span<const int> priority,
                                    DecoderBatchStepStats* stats) {
    return state_->advance(selected, priority, true, stats);
}

void collect_label_score(const std::vector<__nv_bfloat16>& logits, const std::vector<int>& labels,
                         DecoderBatchStep& step) {
    try {
        double max_v = -std::numeric_limits<double>::infinity();
        for (const auto x : logits) {
            const auto v = static_cast<float>(x);
            if (std::isnan(v) || v == std::numeric_limits<float>::infinity())
                throw DecoderSamplingError();
            max_v = std::max(max_v, static_cast<double>(v));
        }
        if (!std::isfinite(max_v))
            throw DecoderSamplingError();
        double mass = 0;
        for (const auto x : logits)
            mass += std::exp(static_cast<float>(x) - max_v);
        const double log_m = std::log(mass);
        auto out = std::make_shared<std::vector<double>>();
        out->reserve(labels.size());
        for (const int id : labels)
            out->push_back(std::max(-static_cast<double>(std::numeric_limits<float>::max()),
                                    (static_cast<float>(logits[id]) - max_v) - log_m));
        step.label_logprobs = std::move(out);
        step.finish_reason = DecoderFinishReason::length;
    } catch (const DecoderSamplingError&) {
        step.sampling_failed = true;
    }
}
}
