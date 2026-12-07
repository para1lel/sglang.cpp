#pragma once
#include "sglang/core/plugin_api.h"
#include "sglang/decoder_batch.h"
#include "sglang/parallel/counters.h"
#include <atomic>
#include <cstdint>
#include <functional>
#include <stdexcept>
struct SglangModelConstraintV1;
struct SglangModelMediaV1;
struct SglangSchedulerConfigV1 {
    int32_t max_active, max_num_batched_tokens, mtp_steps, trace_batches, eager, prefix_gqa_pages,
        prefix_gdn_slots, prefix_cache_enabled, dp_size, tp_size, pp_size;
};
struct SglangSchedulerDepRankV1 {
    uint64_t routed, admitted, queue_wait_ns, cache_hits, cache_misses, matched_rows, replay_rows,
        fresh_rows, verify_rows, draft_rows, accepted_draft_rows, evictions, dummy_waves,
        dummy_wave_ns, cancelled_waiters, cancelled_active, queue_rejections, capacity_rejections;
    int32_t active, waiting, resident_pages, pinned_pages, max_active_observed,
        max_target_rows_observed;
};
struct SglangSchedulerDepMetricsV1 {
    int32_t rank_count, max_active_per_rank, max_target_rows_per_rank, rewind_rows, page_tokens,
        page_bytes, page_capacity_per_rank, max_waiting_per_rank;
    uint64_t cache_epoch, waves;
    SglangSchedulerDepRankV1 ranks[4];
};
namespace sglang::server {
struct BatchTopology {
    int dp_size, tp_size, pp_size;
    int device_count() const noexcept;
};
inline constexpr BatchTopology single_device_batch_topology{1, 1, 1};
class CacheResetUnavailable : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};
struct NativeTextStops;
using TextStopMatch = std::function<int(const int*, int, bool, std::optional<std::size_t>&)>;
using TextStopFactory = std::function<TextStopMatch()>;
TextStopFactory make_native_text_stop(std::shared_ptr<const NativeTextStops> stops);
struct BatchMetrics {
    DecoderPrefixCacheStats cache;
    std::uint64_t prompt_tokens = 0, generation_tokens = 0, prefill_requests = 0;
    decoder::TpArCounters tp_ar;
    bool tp_ar_present = false;
    std::uint64_t resident_admission_retries = 0, mailbox_grace_timeouts = 0;
    int admission_waiting_for_capacity = 0;
    std::optional<SglangSchedulerDepMetricsV1> dep;
    std::optional<std::uint64_t> dep_all_ranks_active_waves;
};
struct BatchRuntimeState {
    bool ready;
    int running_requests;
    std::uint64_t generation_tokens;
};
struct BatchProfileStep {
    std::uint64_t elapsed_ns = 0;
    int width = 0, prefill_rows = 0, decode_lanes = 0;
    std::uint32_t graph_slots = 0, verification_graph_slots = 0;
};
struct BatchProfile {
    std::string name;
    std::vector<BatchProfileStep> steps;
};
class BatchRequestId {
  public:
    explicit BatchRequestId(std::string value);
    bool dispatch();
    bool abort(bool dispatched_only = false);
    bool claim_completion();
    bool finish();
    void finish_abort();
    bool finished() const;
    bool aborted() const;
    bool aborted_waiting() const;
    const std::string value;

  private:
    enum class State {
        waiting,
        dispatched,
        finishing,
        finished,
        aborted_waiting,
        aborted_running,
        finished_waiting_abort,
        finished_running_abort,
    };
    std::atomic<State> state_{State::waiting};
};
using ModelCacheKeys = std::function<std::shared_ptr<decoder::PrefixCacheKeys>(
    const std::vector<int>&, std::string_view, int, int)>;
struct BatchPrompt {
    std::vector<int> prompt;
    DecoderOptions options;
    BatchRequestId* request_id = nullptr;
    std::shared_ptr<const NativeTextStops> text_stops;
    bool return_text_in_logprobs = false, no_stop_trim = false, skip_special_tokens = true;
    std::shared_ptr<const std::vector<DecoderMedia>> legacy_media;
    std::size_t expanded_tokens = 0;
    std::shared_ptr<const SglangModelConstraintV1> model_constraint;
    std::shared_ptr<const SglangModelMediaV1> model_media;
    TextStopFactory native_text_stop;
    ModelCacheKeys model_cache_keys;
    int data_parallel_rank = -1;
    std::string session_id;
    std::size_t prompt_tokens() const;
};
struct BatchCallbacks {
    std::function<bool()> is_cancelled, on_admitted, on_stream_poll;
    std::function<bool(std::size_t, const DecoderResult&, bool)> on_output;
    bool buffer_decode_output = false;
};
}
