#include "sglang/generation_scheduler/detail/scheduler_metrics.h"

#include <algorithm>
#include <span>

namespace sglang::server {
namespace {

template <typename Output, typename Input>
void read_rank_values(const Input* rows, std::size_t count, Output& output) {
    for (const auto& row : std::span(rows, count))
        output.push_back(row);
}

template <typename Output, typename Input>
void read_rank_bytes(const Input* rows, std::size_t count, Output& output) {
    for (const auto& row : std::span(rows, count))
        std::ranges::copy(row, output.emplace_back().begin());
}

struct RankBytes {
    explicit RankBytes(const std::vector<std::array<std::uint64_t, 3>>& source);
    std::unique_ptr<std::uint64_t[][3]> data;
};

RankBytes::RankBytes(const std::vector<std::array<std::uint64_t, 3>>& source)
    : data(source.empty() ? nullptr : new std::uint64_t[source.size()][3]) {
    for (std::size_t index = 0; index < source.size(); ++index)
        std::ranges::copy(source[index], data[index]);
}

struct LmCacheView {
    explicit LmCacheView(const LmCacheMetrics& stats);
    RankBytes reads;
    RankBytes writes;
    SglangSchedulerLmCacheV1 value;
};

LmCacheView::LmCacheView(const LmCacheMetrics& stats)
    : reads(stats.rank_read_bytes), writes(stats.rank_written_bytes),
      value{
          static_cast<int32_t>(stats.enabled),
          static_cast<int32_t>(stats.available),
          stats.world_size,
          stats.rank_stores.size(),
          stats.lookup_misses,
          stats.io_errors,
          stats.stores,
          stats.prefill_checkpoint_stores,
          stats.prefill_checkpoint_failures,
          stats.declined_stores,
          stats.pending_stores,
          stats.gqa_written_tokens,
          stats.gqa_read_bytes,
          stats.gdn_read_bytes,
          stats.draft_read_bytes,
          stats.gqa_written_bytes,
          stats.gdn_written_bytes,
          stats.draft_written_bytes,
          stats.lookup_ns,
          stats.write_ns,
          stats.restore_ns,
          stats.rank_stores.data(),
          stats.rank_restores.empty() ? nullptr : stats.rank_restores.data(),
          reads.data.get(),
          writes.data.get(),
      } {
}

LmCacheMetrics read_lmcache(const SglangSchedulerLmCacheV1& input) {
    LmCacheMetrics stats;
    stats.enabled = input.enabled != 0;
    stats.available = input.available != 0;
    stats.lookup_misses = input.lookup_misses;
    stats.io_errors = input.io_errors;
    stats.stores = input.stores;
    stats.prefill_checkpoint_stores = input.prefill_checkpoint_stores;
    stats.prefill_checkpoint_failures = input.prefill_checkpoint_failures;
    stats.declined_stores = input.declined_stores;
    stats.pending_stores = input.pending_stores;
    stats.gqa_written_tokens = input.gqa_written_tokens;
    stats.gqa_read_bytes = input.gqa_read_bytes;
    stats.gdn_read_bytes = input.gdn_read_bytes;
    stats.draft_read_bytes = input.draft_read_bytes;
    stats.gqa_written_bytes = input.gqa_written_bytes;
    stats.gdn_written_bytes = input.gdn_written_bytes;
    stats.draft_written_bytes = input.draft_written_bytes;
    stats.lookup_ns = input.lookup_ns;
    stats.write_ns = input.write_ns;
    stats.restore_ns = input.restore_ns;
    stats.world_size = input.world_size;
    if (input.rank_stores != nullptr)
        read_rank_values(input.rank_stores, input.rank_count, stats.rank_stores);
    if (input.rank_restores != nullptr)
        read_rank_values(input.rank_restores, input.rank_count, stats.rank_restores);
    if (input.rank_read_bytes != nullptr)
        read_rank_bytes(input.rank_read_bytes, input.rank_count, stats.rank_read_bytes);
    if (input.rank_written_bytes != nullptr)
        read_rank_bytes(input.rank_written_bytes, input.rank_count, stats.rank_written_bytes);
    return stats;
}

SglangModelArRankV1 write_ar_rank(const decoder::TpArRankCounters& row) {
    return {
        row.ar_calls_total,
        row.ar_mnnvl_oneshot_total,
        row.ar_mnnvl_twoshot_total,
        row.ar_nccl_total,
        row.ar_fallback_disabled_total,
        row.ar_fallback_setup_unavailable_total,
        row.ar_fallback_oversize_total,
        row.ar_fallback_capture_mismatch_total,
        row.ar_fallback_unaligned_total,
        row.ar_fallback_after_error_total,
        row.ar_vendor_failed_total,
        row.ar_bytes_payload_total,
        row.ar_bytes_aggregated_total,
    };
}

struct ArView {
    explicit ArView(const decoder::TpArCounters& counters);
    std::vector<SglangModelArRankV1> ranks;
    std::vector<SglangModelArWidthV1> widths;
    SglangModelArV1 value{};
};

ArView::ArView(const decoder::TpArCounters& counters) {
    ranks.reserve(counters.per_rank.size());
    for (const auto& row : counters.per_rank)
        ranks.push_back(write_ar_rank(row));
    widths.reserve(counters.widths.size());
    for (const auto& row : counters.widths) {
        widths.push_back({
            row.width,
            row.mnnvl_calls_total.data(),
            row.nccl_calls_total.data(),
            row.bytes_payload_total.data(),
            row.mnnvl_calls_total.size(),
        });
    }
    value = {
        static_cast<int32_t>(counters.mnnvl_built),
        static_cast<int32_t>(counters.mnnvl_active),
        ranks.data(),
        ranks.size(),
        widths.data(),
        widths.size(),
    };
}

}

bool write_scheduler_metrics(const BatchMetrics& metrics, SglangSchedulerMetricsSinkV1 sink,
                             void* context) {
    const auto cache = write_model_cache_stats(metrics.cache);
    const ArView ar(metrics.tp_ar);
    const LmCacheView lmcache(metrics.lmcache);
    const SglangSchedulerMetricsV1 output{
        &cache,
        metrics.tp_ar_present ? &ar.value : nullptr,
        &lmcache.value,
        metrics.cache_capacity,
        metrics.prompt_tokens,
        metrics.generation_tokens,
        metrics.prefill_requests,
        metrics.resident_admission_retries,
        metrics.mailbox_grace_timeouts,
        metrics.admission_waiting_for_capacity,
        metrics.admission_waiting_for_lookup,
        metrics.admission_waiting_for_restore,
    };
    return sink(context, &output) == SGLANG_SCHEDULER_OK;
}

BatchMetrics read_scheduler_metrics(const SglangSchedulerMetricsV1& input) {
    BatchMetrics result;
    if (input.cache != nullptr)
        result.cache = read_model_cache_stats(*input.cache);
    if (input.tp_ar != nullptr) {
        result.tp_ar = read_model_ar(*input.tp_ar);
        result.tp_ar_present = true;
    }
    if (input.lmcache != nullptr)
        result.lmcache = read_lmcache(*input.lmcache);
    result.cache_capacity = input.cache_capacity;
    result.prompt_tokens = input.prompt_tokens;
    result.generation_tokens = input.generation_tokens;
    result.prefill_requests = input.prefill_requests;
    result.resident_admission_retries = input.resident_admission_retries;
    result.mailbox_grace_timeouts = input.mailbox_grace_timeouts;
    result.admission_waiting_for_capacity = input.admission_waiting_for_capacity;
    result.admission_waiting_for_lookup = input.admission_waiting_for_lookup;
    result.admission_waiting_for_restore = input.admission_waiting_for_restore;
    return result;
}

}
