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
        stats.evictions = resident.evictions;
        stats.gqa_resident_hits = resident.gqa_resident_hits;
        stats.gqa_resident_tokens = resident.gqa_resident_tokens;
        stats.gdn_resident_hits = resident.gdn_resident_hits;
        stats.gdn_resident_tokens = resident.gdn_resident_tokens;
    }
    return stats;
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

void DecoderBatch::State::plan_prefill_checkpoints(Lane& lane) {
    static_assert(text_gdn_max_prefill_checkpoints == prefix_prefill_retention_limit);
    lane.prefill_endpoint_count = 0;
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
        if (rows[slot] > 0 && lane && lane->prefill_endpoint_count > 0)
            prepare_lane_checkpoints(*lane, slot, batch, rows[slot]);
    }
    return batch;
}

void DecoderBatch::State::prepare_lane_checkpoints(const Lane& lane, int slot,
                                                   PrefillCheckpointBatch& batch, int& rows) {
    const int begin = lane.progress.position;
    const int end = begin + rows;
    const auto* const first =
        std::upper_bound(lane.prefill_endpoints.begin(),
                         lane.prefill_endpoints.begin() + lane.prefill_endpoint_count, begin);
    const auto* const last =
        std::upper_bound(first, lane.prefill_endpoints.begin() + lane.prefill_endpoint_count, end);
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
        auto snapshots = prefix_pool->reserve_checkpoint();
        if (!snapshots.front()) {
            const auto pending = [](int count) { return count != 0; };
            if (std::any_of(batch.counts.begin(), batch.counts.end(), pending) ||
                std::any_of(batch.retained.begin(), batch.retained.end(), pending)) {
                rows = *endpoint - begin - 1;
                break;
            }
            ++prefix_stats.prefill_checkpoints_declined;
            continue;
        }
        const int index = batch.counts[slot]++;
        batch.local[slot][index] = {*endpoint, std::move(snapshots[0])};
        batch.peer[slot][index] = {*endpoint, std::move(snapshots[1])};
    }
}

void DecoderBatch::State::configure_checkpoint_loans(const Lane& lane) {
    if (!lane.resident_prefix || options.prefix_gdn_slots != 0 || checkpoint_loans.has_value())
        return;
    const int devices[] = {model.device, tp != nullptr ? tp->peer_device : model.device};
    checkpoint_loans = prefix_pool->enable_checkpoint_loans({devices, tp != nullptr ? 2U : 1U});
}

ResidentPrefixRead DecoderBatch::State::prepare_resident_read(const Lane& lane) const {
    if (!lane.resident_prefix)
        return {};
    return prefix_pool->lookup(lane.options.prefix_cache_keys, maximum_resident_restore(lane),
                               lane.options.mtp_steps != 0);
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

void DecoderBatch::State::publish_resident_pages(Lane& lane, int target_rows, int draft_rows,
                                                 bool include_tail) const {
    const auto& keys = lane.options.prefix_cache_keys;
    const auto publish = [&](const PrefixPages& pages, int& full, int rows, bool draft) {
        rows = std::min(rows, keys.front()->cacheable_tokens() - static_cast<int>(draft));
        const auto store = [&](int begin, int end) {
            prefix_pool->publish_pages(keys, {pages.data() + (begin / mxfp8_page_size), begin, end},
                                       draft);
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
            prefix_pool->publish_checkpoint(lane.options.prefix_cache_keys, local.end,
                                            {local.snapshot, entries.peer[slot][index].snapshot});
            local.snapshot.reset();
            entries.peer[slot][index].snapshot.reset();
            ++prefix_stats.prefill_checkpoints_published;
        }
        const int draft = cacheable_draft_rows(lane, end);
        publish_resident_pages(lane, end, draft, end == lane.prompt_size);
    }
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
