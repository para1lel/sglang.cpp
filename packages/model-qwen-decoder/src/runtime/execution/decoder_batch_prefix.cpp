#include "sglang/runtime/execution/decoder_batch_state.h"

#include "sglang/decoder_prefix_cache.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/runtime/cache/prefix_cache_layout.h"
#include <algorithm>
#include <utility>

namespace sglang {

using namespace decoder;
using namespace decoder::batch_detail;

namespace {

constexpr int first_prefill_checkpoint_distance = 1 << 10;
static_assert(first_prefill_checkpoint_distance % prefix_gdn_checkpoint_tokens == 0);

int aligned_checkpoint(int end) {
    return end / prefix_gdn_checkpoint_tokens * prefix_gdn_checkpoint_tokens;
}

int retention_checkpoint(const Lane& lane, int primary) {
    const int retained = aligned_checkpoint(lane.options.prompt_retention_end);
    const int ordinary = primary - first_prefill_checkpoint_distance;
    if (retained <= ordinary || retained <= 0 || retained >= primary || lane.media ||
        !lane.resident_prefix || !lane.options.publish_prefix_checkpoints) {
        return 0;
    }
    const auto& keys = lane.options.prefix_cache_keys;
    const auto covered = std::ranges::all_of(
        keys, [&](const auto& key) { return key && key->cacheable_tokens() >= retained; });
    return !keys.empty() && covered ? retained : 0;
}

int maximum_resident_restore(const Lane& lane) {
    return lane.options.score_prompt
               ? std::min(lane.options.prompt_logprob_start, lane.prompt_size - 1)
               : lane.prompt_size;
}

CacheLoanRestoreRank checkpoint_destination(Request& request, cudaStream_t stream) {
    return {
        .planes =
            {
                request.states.front().history,
                request.states.front().recurrent,
                request.work.hidden,
                request.work.residual,
            },
        .stream = stream,
    };
}

int cacheable_draft_rows(const Lane& lane, int endpoint) {
    if (!lane.draft)
        return 0;
    const int local = std::min(endpoint - 1, lane.draft->valid_prefix());
    if (!lane.peer_request)
        return local;
    return lane.peer_draft ? std::min(local, lane.peer_draft->valid_prefix()) : 0;
}

struct ResidentPrefixRows {
    int gqa;
    int draft;
};

void commit_resident_prefix(Lane& lane, const ResidentPrefixRead& hit, ResidentPrefixRows rows) {
    lane.request->cached_gqa_tokens = rows.gqa;
    if (lane.peer_request)
        lane.peer_request->cached_gqa_tokens = rows.gqa;
    lane.resident_target_end = hit.gqa_tokens / prefix_gqa_chunk_tokens * prefix_gqa_chunk_tokens;
    lane.resident_draft_end = hit.draft_rows / prefix_gqa_chunk_tokens * prefix_gqa_chunk_tokens;
    if (lane.draft)
        lane.draft->commit_restored_prefix(rows.draft);
    if (lane.peer_draft)
        lane.peer_draft->commit_restored_prefix(rows.draft);
}

bool attention_only(const PrefixDeviceTransfer& transfer) {
    return transfer.attention_only_restore && *transfer.attention_only_restore;
}

bool prefix_transferred(const PendingBatchPrefix& prefix, const PendingBatchPrefix* peer) {
    try {
        const bool restored = prefix.restored();
        return peer != nullptr ? peer->restored() && restored : restored;
    } catch (const CudaError&) {
        throw;
    } catch (...) {
        return false;
    }
}

}

void DecoderBatch::release_retired_allocations() try {
    auto& storage = *state_->storage;
    std::exception_ptr local_failure;
    try {
        storage.retired.clear();
    } catch (...) {
        local_failure = std::current_exception();
    }
    if (storage.peer_retired)
        storage.peer_retired->clear();
    if (local_failure)
        std::rethrow_exception(local_failure);
} catch (...) {
    state_->disable();
    throw;
}

DecoderPrefixCacheStats DecoderBatch::prefix_cache_stats() const {
    auto stats = state_->prefix_stats;
    if (state_->acknowledged_stores)
        stats.stores = state_->acknowledged_stores->load();
    const auto& storage = *state_->storage;
    stats.pending_release_bytes = storage.retired.pending_bytes();
    stats.failed_release_bytes = storage.retired.failed_release_bytes();
    if (storage.peer_retired) {
        stats.pending_release_bytes += storage.peer_retired->pending_bytes();
        stats.failed_release_bytes += storage.peer_retired->failed_release_bytes();
    }
    if (state_->prefix_pool) {
        const auto resident = state_->prefix_pool->stats();
        stats.device_bytes = resident.device_bytes;
        stats.draft_device_bytes = resident.draft_device_bytes;
        stats.entries = resident.entries;
        stats.pages = resident.pages;
        stats.draft_pages = resident.draft_pages;
        stats.gqa_page_capacity = resident.gqa_page_capacity;
        stats.gdn_slot_capacity = resident.gdn_slot_capacity;
        stats.pending_backups = resident.pending_backups;
        stats.gqa_resident_hits = resident.gqa_resident_hits;
        stats.gqa_resident_tokens = resident.gqa_resident_tokens;
        stats.gdn_resident_hits = resident.gdn_resident_hits;
        stats.gdn_resident_tokens = resident.gdn_resident_tokens;
        stats.backups_started = resident.backups_started;
        stats.backups_completed = resident.backups_completed;
        stats.backups_failed = resident.backups_failed;
        stats.backed_evictions = resident.backed_evictions;
        stats.unbacked_evictions = resident.unbacked_evictions;
    }
    return stats;
}

bool DecoderBatch::prefix_backup_pending() const {
    return state_->prefix_pool != nullptr && state_->prefix_pool->backup_pending();
}

void DecoderBatch::reset_prefix_cache() {
    state_->require_ready();
    auto& storage = *state_->storage;
    if (std::any_of(storage.slots.begin(), storage.slots.end(),
                    [](const auto& slot) { return slot.has_value(); })) {
        throw std::logic_error("Cannot reset prefix cache with active decoder slots");
    }
    if (auto* pool = state_->prefix_pool.get(); pool != nullptr)
        pool->reset();
}

bool DecoderBatch::prefix_restore_waiting(int slot) const {
    const auto& lane = state_->slot_at(slot);
    return lane && lane->waiting_for_restore_slot;
}

DecoderBatchPrefixUpdate DecoderBatch::poll_prefix(int slot) {
    state_->require_ready();
    auto& lane = state_->slot_at(slot);
    if (!lane)
        return {};
    try {
        const DeviceScope device(state_->model.device);
        if (lane->prefix_store) {
            if (!state_->submit_decode_pages(*lane, *lane->prefix_store))
                return {true, {}};
            state_->retire(lane);
            return {};
        }
        if (lane->waiting_for_restore_slot) {
            state_->initialize_resident_prefix(*lane);
            if (lane->waiting_for_restore_slot)
                return {true, {}};
            if (!lane->prefix)
                return {false, lane->progress.position};
        }
        if (!lane->prefix)
            return {};
        auto& prefix = *lane->prefix;
        if (!prefix.ready() || (lane->peer_prefix && !lane->peer_prefix->ready())) {
            return {true, {}};
        }
        if (prefix.discard) {
            state_->retire(lane);
            return {};
        }
        const bool transferred = prefix_transferred(prefix, lane->peer_prefix.get());
        state_->complete_prefix_restore(*lane, prefix.command, transferred);
        lane->prefix.reset();
        lane->peer_prefix.reset();
        if (state_->prefix_pool)
            state_->prefix_pool->notify_released();
        return {false, lane->progress.position};
    } catch (const CudaError& error) {
        if (CudaError::terminal(error.status))
            state_->disable();
        throw;
    }
}

void DecoderBatch::State::complete_prefix_restore(Lane& lane, const PrefixDeviceTransfer& command,
                                                  bool transferred) {
    if (lane.resident_prefix) {
        finish_resident_restore(lane, transferred);
        return;
    }
    auto* const stream = execution.stream();
    if (!transferred) {
        lane.prefill_lookup.reset();
        lane.request->reset(stream);
        check(cudaStreamSynchronize(stream), "Reset decoder after failed prefix restore");
        if (tp_driver)
            tp_driver->reset_peer_cold(lane);
        return;
    }
    if (attention_only(command) ||
        (lane.peer_prefix && attention_only(lane.peer_prefix->command))) {
        if (command.attention_only_restore)
            *command.attention_only_restore = true;
        if (lane.peer_prefix && lane.peer_prefix->command.attention_only_restore)
            *lane.peer_prefix->command.attention_only_restore = true;
        lane.request->reset(stream);
        lane.prefill_lookup.reset();
    }
    const int restored = commit_restored_prefix(*lane.request, command, lane.draft.get(), stream);
    if (tp_driver)
        tp_driver->finish_peer_restore(lane);
    finish_restore(lane, restored);
}

void DecoderBatch::State::publish_decode_pages(Lane& lane, DecoderBatchStep& result,
                                               bool& publishing) {
    if (!lane.request || !result.finish_reason ||
        result.finish_reason == DecoderFinishReason::cancelled)
        return;
    if (lane.options.claim_completion && !lane.options.claim_completion()) {
        result.finish_reason = DecoderFinishReason::cancelled;
        return;
    }
    if (lane.progress.position <= lane.prompt_size)
        return;
    auto& reservation = lane.prefix_store.emplace();
    publishing = true;
    result.prefix_pending = !submit_decode_pages(lane, reservation);
    publishing = false;
}

bool DecoderBatch::State::submit_decode_pages(Lane& lane, std::shared_ptr<void>& reservation) {
    const auto& opts = lane.options;
    if (opts.reserve_prefix_store && !opts.reserve_prefix_store(reservation)) {
        return false;
    }
    store_prefix(lane, lane.progress.position, std::move(reservation));
    lane.prefix_store.reset();
    return true;
}

void DecoderBatch::State::plan_prefill_checkpoints(Lane& lane) {
    static_assert(text_gdn_max_prefill_checkpoints == prefix_prefill_retention_limit);
    lane.prefill_endpoint_count = 0;
    const auto read = std::exchange(lane.prefill_lookup, {});
    const int primary = aligned_checkpoint(lane.prompt_size);
    const int retention = retention_checkpoint(lane, primary);
    for (int distance = 0;;
         distance = distance == 0 ? first_prefill_checkpoint_distance : distance * 2) {
        const int end = distance == first_prefill_checkpoint_distance && retention != 0
                            ? retention
                            : primary - distance;
        if (end <= lane.progress.position)
            break;
        ++prefix_stats.prefill_checkpoints_planned;
        const bool resident = !lane.resident_prefix && read && read->usable_gqa >= end &&
                              (end % prefix_gqa_chunk_tokens == 0 || read->usable_gqa == end) &&
                              std::binary_search(read->matched_gdn_endpoints.begin(),
                                                 read->matched_gdn_endpoints.end(), end);
        const bool draft_ready =
            !lane.draft || (read && std::binary_search(read->draft_ready_gdn_endpoints.begin(),
                                                       read->draft_ready_gdn_endpoints.end(), end));
        if (resident && draft_ready) {
            ++prefix_stats.prefill_checkpoints_resident;
        } else {
            lane.prefill_endpoints[lane.prefill_endpoint_count++] = end;
        }
    }
    std::reverse(lane.prefill_endpoints.begin(),
                 lane.prefill_endpoints.begin() + lane.prefill_endpoint_count);
}

bool DecoderBatch::State::PrefillCheckpointBatch::require(const PrefixPrefillPool& pool,
                                                          std::size_t capacity, std::size_t count) {
    if (pool.available(capacity) >= count)
        return true;
    blocked_pool = &pool;
    blocked_capacity = capacity;
    blocked_count = count;
    return false;
}

DecoderBatch::State::PrefillCheckpointBatch
DecoderBatch::State::prepare_prefill_checkpoints(PrefillRows& rows) {
    PrefillCheckpointBatch batch;
    for (int slot = 0; slot < options.max_lanes; ++slot) {
        const auto& lane = storage->slots[slot];
        if (rows[slot] > 0 && lane && lane->prefill_endpoint_count > 0 &&
            !prepare_lane_checkpoints(*lane, slot, batch, rows[slot])) {
            rows[slot] = 0;
        }
    }
    return batch;
}

bool DecoderBatch::State::prepare_lane_checkpoints(const Lane& lane, int slot,
                                                   PrefillCheckpointBatch& batch, int& rows) {
    const auto capacity =
        static_cast<std::size_t>(options.max_lanes) * text_gdn_max_prefill_checkpoints;
    const auto limit = capacity - options.max_lanes;
    const int begin = lane.progress.position;
    const int end = begin + rows;
    const auto* const first =
        std::upper_bound(lane.prefill_endpoints.begin(),
                         lane.prefill_endpoints.begin() + lane.prefill_endpoint_count, begin);
    const auto* const last =
        std::upper_bound(first, lane.prefill_endpoints.begin() + lane.prefill_endpoint_count, end);
    if (first == last)
        return true;
    if (lane.resident_prefix) {
        for (const auto* endpoint = first; endpoint != last; ++endpoint) {
            auto existing = prefix_pool->find_checkpoint(lane.options.prefix_cache_keys, *endpoint);
            if (existing.front()) {
                auto& points = batch.local[slot];
                points[points.size() - ++batch.retained[slot]] = {
                    *endpoint,
                    std::move(existing.front()),
                };
                continue;
            }
            bool transfer_pending = false;
            auto snapshots = prefix_pool->reserve_checkpoint(&transfer_pending);
            if (!snapshots.front()) {
                const auto pending = [](int count) { return count != 0; };
                const bool capture_pending =
                    std::any_of(batch.counts.begin(), batch.counts.end(), pending) ||
                    std::any_of(batch.retained.begin(), batch.retained.end(), pending);
                if (transfer_pending || capture_pending) {
                    rows = *endpoint - begin - 1;
                    batch.blocked_resident |= transfer_pending;
                    break;
                }
                ++prefix_stats.prefill_checkpoints_declined;
                continue;
            }
            const int index = batch.counts[slot]++;
            batch.local[slot][index] = {*endpoint, std::move(snapshots[0])};
            batch.peer[slot][index] = {*endpoint, std::move(snapshots[1])};
        }
        return true;
    }
    const auto required = static_cast<std::size_t>(last - first);
    const int primary = aligned_checkpoint(lane.prompt_size);
    const auto before_primary = *std::prev(last) == primary ? required - 1 : required;
    const auto fits = [&](const PrefixPrefillPool& pool) {
        return batch.require(pool, limit, before_primary) &&
               batch.require(pool, capacity, required);
    };
    if (!fits(prefill_checkpoints) || (tp != nullptr && !fits(peer_prefill_checkpoints))) {
        return false;
    }
    for (const auto* endpoint = first; endpoint != last; ++endpoint) {
        const auto bound = *endpoint == primary ? capacity : limit;
        acquire_prefill_checkpoint(batch, slot, *endpoint, bound);
    }
    return true;
}

void DecoderBatch::State::acquire_prefill_checkpoint(PrefillCheckpointBatch& batch, int slot,
                                                     int end, std::size_t capacity) {
    const auto* layouts = tp != nullptr ? decoder::tp2_prefix_layouts() : nullptr;
    auto local = prefill_checkpoints.acquire(capacity, layouts);
    std::shared_ptr<PrefixPrefillSnapshot> peer;
    if (local && tp != nullptr) {
        const DeviceScope device(tp->peer_device);
        peer = peer_prefill_checkpoints.acquire(capacity, &layouts[1]);
    }
    if (!local || (tp != nullptr && !peer)) {
        ++prefix_stats.prefill_checkpoints_declined;
        return;
    }
    const auto at = batch.counts[slot]++;
    ++prefix_stats.prefill_checkpoints_resident;
    batch.local[slot][at] = {end, std::move(local)};
    batch.peer[slot][at] = {end, std::move(peer)};
}

void DecoderBatch::State::publish_prefill_tails(const PrefillRows& rows) {
    for (int slot = 0; slot < options.max_lanes; ++slot) {
        auto& slot_lane = storage->slots[slot];
        if (rows[slot] == 0 || !slot_lane)
            continue;
        auto& lane = *slot_lane;
        if (!lane.resident_prefix && lane.checkpoints() && rows[slot] == lane.remaining_prompt() &&
            lane.prompt_size % prefix_gdn_checkpoint_tokens != 0) {
            store_prefix(lane, lane.prompt_size, {});
        }
    }
}

void DecoderBatch::State::publish_prefill_checkpoint_at(Lane& lane,
                                                        const PrefillCheckpointBatch& batch,
                                                        int slot, int end) {
    if (lane.resident_prefix)
        return;
    for (int index = 0; index < batch.counts[slot]; ++index) {
        const auto& local = batch.local[slot][index];
        if (local.end == end) {
            publish_prefill_checkpoint(lane, local, tp_driver ? &batch.peer[slot][index] : nullptr);
            return;
        }
    }
}

void DecoderBatch::State::publish_prefill_checkpoint(Lane& lane, const PrefillCheckpoint& local,
                                                     const PrefillCheckpoint* peer) {
    store_prefix(lane, local.end, {}, &local, peer);
    lane.prefill_captures[lane.prefill_capture_count++] = local.end;
    ++prefix_stats.prefill_checkpoints_published;
}

void DecoderBatch::State::store_prefix(Lane& lane, int end, std::shared_ptr<void> reservation,
                                       const PrefillCheckpoint* local,
                                       const PrefillCheckpoint* peer) {
    const bool attention_only = local == nullptr;
    const auto peer_reservation = tp_driver ? reservation : nullptr;
    const int count = attention_only ? end - lane.prompt_size : 0;
    const auto* generated = count > 0 ? lane.prompt.data() + lane.prompt_size : nullptr;
    const auto* draft = lane.draft.get();
    if ((count == 0 || tp_driver) && cacheable_draft_rows(lane, end) != end - 1)
        draft = nullptr;
    const auto* layouts = tp_driver ? decoder::tp2_prefix_layouts() : nullptr;
    auto view = export_prefix_view(*lane.request, 0, 0, end, execution.stream(), draft, nullptr,
                                   attention_only, tp_driver ? &layouts[0] : nullptr,
                                   local != nullptr ? local->snapshot : nullptr);
    if (!attention_only) {
        view.retention_endpoints = lane.prefill_captures;
        view.retention_endpoint_count = lane.prefill_capture_count;
        view.retention_requires_draft = lane.prefill_capture_count != 0 && lane.draft != nullptr;
    }
    if (!acknowledged_stores)
        acknowledged_stores = std::make_shared<std::atomic_uint64_t>(0);
    PrefixDeviceTransfer peer_view;
    if (tp_driver && lane.peer_request) {
        const DeviceScope device(tp->peer_device);
        peer_view = export_prefix_view(*lane.peer_request, 0, 0, end, tp->peer_stream,
                                       draft != nullptr ? lane.peer_draft.get() : nullptr, nullptr,
                                       attention_only, &layouts[1],
                                       peer != nullptr ? peer->snapshot : nullptr);
        peer_view.retention_endpoints = view.retention_endpoints;
        peer_view.retention_endpoint_count = view.retention_endpoint_count;
        peer_view.retention_requires_draft = view.retention_requires_draft;
    }
    lane.options.store_prefix(std::move(view), generated, count, std::move(reservation),
                              acknowledged_stores);
    if (tp_driver && lane.peer_request) {
        const DeviceScope device(tp->peer_device);
        lane.options.store_prefix(std::move(peer_view), generated, count, peer_reservation,
                                  acknowledged_stores);
    }
}

void DecoderBatch::State::configure_checkpoint_loans(const Lane& lane) {
    if (!options.resident_prefix_cache || options.prefix_gdn_slots != 0 ||
        checkpoint_loans == false)
        return;
    const auto& request = lane.options;
    if (request.prefix_cache_backing || request.prefix_cache_read || request.has_prefix_restore() ||
        request.reserve_prefix_store || request.store_prefix) {
        if (checkpoint_loans.value_or(false))
            prefix_pool->disable_checkpoint_loans();
        checkpoint_loans = false;
    } else if (lane.resident_prefix && !checkpoint_loans.has_value()) {
        const int devices[] = {model.device, tp != nullptr ? tp->peer_device : model.device};
        checkpoint_loans = prefix_pool->enable_checkpoint_loans({devices, tp != nullptr ? 2U : 1U});
    }
}

ResidentPrefixRead DecoderBatch::State::prepare_resident_read(const Lane& lane) const {
    if (!lane.resident_prefix)
        return {};
    auto result = prefix_pool->lookup(lane.options.prefix_cache_keys,
                                      maximum_resident_restore(lane), lane.options.mtp_steps != 0);
    const auto& cpu = lane.options.prefix_cache_read;
    if (cpu && lane.options.has_prefix_restore()) {
        if (cpu->usable_gqa > result.gqa_tokens) {
            result.gqa_private_from =
                result.gqa_tokens / prefix_gqa_chunk_tokens * prefix_gqa_chunk_tokens;
        }
        if (cpu->matched_draft > result.draft_rows) {
            result.draft_private_from =
                result.draft_rows / prefix_gqa_chunk_tokens * prefix_gqa_chunk_tokens;
        }
    }
    return result;
}

void DecoderBatch::State::register_prefix_restore(Lane& lane, const PrefixCacheRead& read,
                                                  const PrefixSnapshots& snapshots,
                                                  const PrefixRestoreExtent* extent) const {
    const auto* layout = tp != nullptr ? &tp2_prefix_layouts()[0] : nullptr;
    auto view = restore_prefix_view(*lane.request, read, execution.stream(), lane.draft.get(),
                                    layout, snapshots[0], extent);
    std::optional<PrefixDeviceTransfer> peer;
    if (tp != nullptr) {
        const DeviceScope device(tp->peer_device);
        peer.emplace(restore_prefix_view(*lane.peer_request, read, tp->peer_stream,
                                         lane.peer_draft.get(), &tp2_prefix_layouts()[1],
                                         snapshots[1], extent));
    }
    lane.prefix = std::make_unique<PendingBatchPrefix>(std::move(view));
    if (peer)
        lane.peer_prefix = std::make_unique<PendingBatchPrefix>(std::move(*peer));
    lane.prefix->begin(lane.options);
    if (peer)
        lane.peer_prefix->begin(lane.options);
}

void DecoderBatch::State::apply_resident_read(Lane& lane, const ResidentPrefixRead& hit) {
    int restored = 0;
    if (checkpoint_loans.value_or(false)) {
        const int maximum = std::min({
            maximum_resident_restore(lane),
            hit.gqa_tokens,
            hit.matched_gdn,
            lane.draft ? hit.draft_rows + 1 : hit.gqa_tokens,
        });
        if (maximum > hit.gdn_tokens) {
            std::array<CacheLoanRestoreRank, SGLANG_SEQUENCE_CACHE_MAX_RANKS> destinations{
                checkpoint_destination(*lane.request, execution.stream()),
            };
            if (lane.peer_request)
                destinations[1] = checkpoint_destination(*lane.peer_request, tp->peer_stream);
            restored = prefix_pool->restore_checkpoint(lane.options.prefix_cache_keys, maximum,
                                                       hit.gdn_tokens, destinations);
        }
    }
    commit_resident_prefix(lane, hit, {hit.gqa_tokens, hit.draft_rows});
    if (restored == 0)
        restore_resident_checkpoint(lane, hit.gdn);
    prefix_stats.gqa_matched_tokens += hit.gqa_tokens;
    prefix_stats.gdn_matched_tokens += hit.matched_gdn;
    finish_restore(lane, restored != 0 ? restored : hit.gdn_tokens);
    prefix_pool->commit_lookup(hit, lane.options.prefix_cache_keys,
                               restored == 0 ? hit.gdn_tokens : 0);
}

void DecoderBatch::State::restore_resident_checkpoint(Lane& lane,
                                                      const PrefixSnapshots& snapshots) const {
    if (snapshots[0]) {
        auto* const stream = execution.stream();
        restore_prefill_snapshot(*lane.request, *snapshots[0], stream);
        synchronize_cuda(stream, "Complete resident decoder checkpoint restore");
    }
    if (lane.peer_request && snapshots[1]) {
        const DeviceScope device(tp->peer_device);
        restore_prefill_snapshot(*lane.peer_request, *snapshots[1], tp->peer_stream);
        synchronize_cuda(tp->peer_stream, "Complete resident peer checkpoint restore");
    }
}

void DecoderBatch::State::initialize_resident_prefix(Lane& lane) {
    lane.waiting_for_restore_slot = false;
    if (!stage_resident_restore(lane)) {
        apply_resident_read(lane, lane.restore_fallback);
        lane.restore_fallback = {};
    }
}

bool DecoderBatch::State::stage_resident_restore(Lane& lane) const {
    auto& resident = lane.restore_fallback;
    const auto& cpu = lane.prefill_lookup;
    if (!cpu || !lane.options.has_prefix_restore())
        return false;
    PrefixRestoreExtent extent;
    if (cpu->usable_gqa > resident.gqa_tokens) {
        extent.gqa_begin = resident.gqa_private_from;
        extent.gqa_end = cpu->usable_gqa;
    }
    if (lane.draft && cpu->matched_draft > resident.draft_rows) {
        extent.draft_begin = resident.draft_private_from;
        extent.draft_end = cpu->matched_draft;
    }
    const int maximum = maximum_resident_restore(lane);
    const int target = std::max(extent.gqa_end, resident.gqa_tokens);
    const int draft = std::max(extent.draft_end, resident.draft_rows);
    const int coherent = std::min({maximum, target, lane.draft ? draft + 1 : target});
    int hot_end = 0;
    auto hot = prefix_pool->lookup_checkpoint(lane.options.prefix_cache_keys, coherent, hot_end);
    const auto cpu_end = std::upper_bound(cpu->matched_gdn_endpoints.begin(),
                                          cpu->matched_gdn_endpoints.end(), coherent);
    PrefixSnapshots staged;
    if (cpu_end != cpu->matched_gdn_endpoints.begin() && *std::prev(cpu_end) > hot_end) {
        staged = prefix_pool->reserve_checkpoint(&lane.waiting_for_restore_slot);
        if (lane.waiting_for_restore_slot)
            return true;
        if (staged.front())
            extent.gdn_end = *std::prev(cpu_end);
    }
    if (extent.gqa_end == 0 && extent.draft_end == 0 && extent.gdn_end == 0) {
        if (hot_end > resident.gdn_tokens) {
            resident.gdn = std::move(hot);
            resident.gdn_tokens = hot_end;
            resident.matched_gdn = std::max(resident.matched_gdn, hot_end);
        }
        return false;
    }
    register_prefix_restore(lane, *cpu, staged, &extent);
    lane.desired_gdn = std::move(hot);
    lane.desired_gdn_tokens = hot_end;
    return true;
}

namespace {

void copy_restored_tail(const PrefixSlab& slab, int rank, const PrefixPages& source,
                        const PrefixPages& destination, const PrefixDeviceMxfp8& transfer,
                        int available_rows, cudaStream_t stream) {
    for (int row = transfer.begin; row < available_rows; row += mxfp8_page_size) {
        const int index = row / mxfp8_page_size;
        const int count = std::min(mxfp8_page_size, available_rows - row);
        slab.copy_tail(rank, {*destination[index], *source[index], count}, stream);
    }
    if (transfer.begin < available_rows) {
        synchronize_cuda(stream, "Restore resident pages after transfer miss");
    }
}

}

void DecoderBatch::State::repair_resident_restore(Lane& lane, const PrefixDeviceLayout& layout,
                                                  bool target_transferred,
                                                  bool draft_transferred) const {
    const auto& hit = lane.restore_fallback;
    auto* const stream = execution.stream();
    if (!target_transferred && layout.gqa.end > 0) {
        const auto& slab = *prefix_pool->target();
        copy_restored_tail(slab, 0, hit.gqa, lane.request->shared_prefix_pages, layout.gqa,
                           hit.gqa_tokens, stream);
        if (lane.peer_request) {
            const DeviceScope device(tp->peer_device);
            copy_restored_tail(slab, 1, hit.gqa, lane.peer_request->shared_prefix_pages, layout.gqa,
                               hit.gqa_tokens, tp->peer_stream);
        }
    }
    if (!draft_transferred && layout.draft.end > 0 && lane.draft) {
        const auto& slab = *prefix_pool->draft();
        copy_restored_tail(slab, 0, hit.draft, lane.draft->resident_prefix_pages(), layout.draft,
                           hit.draft_rows, stream);
        if (lane.peer_draft) {
            const DeviceScope device(tp->peer_device);
            copy_restored_tail(slab, 1, hit.draft, lane.peer_draft->resident_prefix_pages(),
                               layout.draft, hit.draft_rows, tp->peer_stream);
        }
    }
}

void DecoderBatch::State::finish_resident_restore(Lane& lane, bool transferred) {
    const auto& hit = lane.restore_fallback;
    prefix_stats.gqa_matched_tokens += std::max(hit.gqa_tokens, lane.prefill_lookup->matched_gqa);
    prefix_stats.gdn_matched_tokens += std::max(hit.matched_gdn, lane.prefill_lookup->matched_gdn);
    const auto& command = lane.prefix->command;
    const bool complete = transferred && !attention_only(command) &&
                          (!lane.peer_prefix || !attention_only(lane.peer_prefix->command));
    repair_resident_restore(lane, command.layout, transferred, complete);
    const bool restored_gqa = transferred && command.layout.gqa.end > 0;
    const bool restored_draft = complete && command.layout.draft.end > 0;
    const int gqa = restored_gqa ? command.layout.gqa.end : hit.gqa_tokens;
    const int draft = restored_draft ? command.layout.draft.end : hit.draft_rows;
    commit_resident_prefix(lane, hit, {gqa, draft});
    int end = hit.gdn_tokens;
    PrefixSnapshots snapshots = hit.gdn;
    const bool restored_gdn = complete && command.layout.gdn.end > 0;
    if (restored_gdn) {
        end = command.layout.gdn.end;
        snapshots = {
            command.restore_snapshot,
            lane.peer_prefix ? lane.peer_prefix->command.restore_snapshot : nullptr,
        };
    } else if (lane.desired_gdn_tokens >= end &&
               lane.desired_gdn_tokens <= std::min(gqa, lane.draft ? draft + 1 : gqa)) {
        end = lane.desired_gdn_tokens;
        snapshots = lane.desired_gdn;
    }
    restore_resident_checkpoint(lane, snapshots);
    finish_restore(lane, end);
    prefix_pool->commit_lookup(hit, lane.options.prefix_cache_keys, restored_gdn ? 0 : end);
    if (restored_gdn) {
        prefix_pool->publish_checkpoint(lane.options.prefix_cache_keys,
                                        lane.options.prefix_cache_backing, end, snapshots, true);
    }
    const PrefixRestoreExtent backed{
        command.layout.gqa.begin,
        restored_gqa ? gqa : 0,
        command.layout.draft.begin,
        restored_draft ? draft : 0,
        0,
    };
    publish_resident_pages(lane, gqa, draft, true, &backed);
    lane.desired_gdn = {};
    lane.restore_fallback = {};
    lane.prefill_lookup.reset();
}

void DecoderBatch::State::publish_resident_pages(Lane& lane, int target_rows, int draft_rows,
                                                 bool include_tail,
                                                 const PrefixRestoreExtent* backed) const {
    const auto& keys = lane.options.prefix_cache_keys;
    const auto& backing = lane.options.prefix_cache_backing;
    const auto publish = [&](const PrefixPages& pages, int& full, int rows, bool draft) {
        rows = std::min(rows, keys.front()->cacheable_tokens() - static_cast<int>(draft));
        const auto present = backed == nullptr ? PrefixRestoreExtent{} : *backed;
        const int backed_begin = draft ? present.draft_begin : present.gqa_begin;
        const int backed_end = draft ? present.draft_end : present.gqa_end;
        const auto store = [&](int begin, int end) {
            prefix_pool->publish_pages(keys, backing,
                                       {pages.data() + (begin / mxfp8_page_size), begin, end},
                                       draft, begin >= backed_begin && end <= backed_end);
        };
        while (full + prefix_gqa_chunk_tokens <= rows) {
            const int next = full + prefix_gqa_chunk_tokens;
            store(full, next);
            full = next;
        }
        if (include_tail && rows > 0 && rows % prefix_gqa_chunk_tokens != 0) {
            store(rows / prefix_gqa_chunk_tokens * prefix_gqa_chunk_tokens, rows);
        }
    };
    publish(lane.request->shared_prefix_pages, lane.resident_target_end, target_rows, false);
    if (lane.draft) {
        publish(lane.draft->resident_prefix_pages(), lane.resident_draft_end, draft_rows, true);
    }
}

void DecoderBatch::State::publish_resident_prefill(const PrefillRows& rows,
                                                   PrefillCheckpointBatch& entries) {
    if (!prefix_pool || !options.resident_prefix_cache)
        return;
    bool has_prefill = false;
    for (int slot = 0; slot < options.max_lanes; ++slot) {
        const auto& lane = storage->slots[slot];
        has_prefill |= rows[slot] > 0 && lane && lane->resident_prefix;
    }
    if (!has_prefill)
        return;
    synchronize_cuda(execution.stream(), "Fence resident prefill publication");
    if (tp != nullptr) {
        const DeviceScope device(tp->peer_device);
        synchronize_cuda(tp->peer_stream, "Fence resident peer prefill publication");
    }
    for (int slot = 0; slot < options.max_lanes; ++slot) {
        auto& slot_lane = storage->slots[slot];
        if (rows[slot] == 0 || !slot_lane || !slot_lane->resident_prefix)
            continue;
        auto& lane = *slot_lane;
        const int end = lane.progress.position + rows[slot];
        auto& points = entries.local[slot];
        const auto publish_pages = [&](PrefillCheckpoint& point) {
            publish_resident_pages(lane, point.end, cacheable_draft_rows(lane, point.end), true);
            ++prefix_stats.prefill_checkpoints_resident;
        };
        const auto captured_count = entries.counts[slot];
        auto reused = points.rbegin();
        const auto reused_end = reused + entries.retained[slot];
        for (int index = 0; index <= captured_count; ++index) {
            while (reused != reused_end &&
                   (index == captured_count || reused->end < points[index].end)) {
                publish_pages(*reused);
                (reused++)->snapshot.reset();
            }
            if (index == captured_count)
                break;
            auto& local = points[index];
            publish_pages(local);
            prefix_pool->publish_checkpoint(lane.options.prefix_cache_keys,
                                            lane.options.prefix_cache_backing, local.end,
                                            {local.snapshot, entries.peer[slot][index].snapshot});
            local.snapshot.reset();
            entries.peer[slot][index].snapshot.reset();
            ++prefix_stats.prefill_checkpoints_published;
        }
        const int draft = cacheable_draft_rows(lane, end);
        publish_resident_pages(lane, end, draft, end == lane.prompt_size);
    }
    prefix_pool->notify_released();
}

void DecoderBatch::State::publish_resident_decode_pages(Lane& lane) const {
    const int end = lane.progress.position;
    if (end <= lane.prompt_size)
        return;
    auto& keys = lane.options.prefix_cache_keys;
    for (auto& key : keys) {
        key = std::make_shared<PrefixCacheKeys>(key);
        while (key->tokens() < end)
            key->append(lane.prompt.at(key->tokens()));
    }
    const int draft = cacheable_draft_rows(lane, end);
    publish_resident_pages(lane, end, draft, true);
}
}
