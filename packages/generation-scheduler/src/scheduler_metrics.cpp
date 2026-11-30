#include "sglang/generation_scheduler/detail/scheduler_metrics.h"

namespace sglang::server {
namespace {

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
    const SglangSchedulerMetricsV1 output{
        &cache,
        metrics.tp_ar_present ? &ar.value : nullptr,
        metrics.prompt_tokens,
        metrics.generation_tokens,
        metrics.prefill_requests,
        metrics.resident_admission_retries,
        metrics.mailbox_grace_timeouts,
        metrics.admission_waiting_for_capacity,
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
    result.prompt_tokens = input.prompt_tokens;
    result.generation_tokens = input.generation_tokens;
    result.prefill_requests = input.prefill_requests;
    result.resident_admission_retries = input.resident_admission_retries;
    result.mailbox_grace_timeouts = input.mailbox_grace_timeouts;
    result.admission_waiting_for_capacity = input.admission_waiting_for_capacity;
    return result;
}

}
