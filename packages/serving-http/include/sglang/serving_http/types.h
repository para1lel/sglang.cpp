#pragma once
#include "sglang/abi/engine.h"
#include "sglang/abi/model.h"
#include "sglang/core/plugin_api.h"
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace sglang::serving_http {

inline constexpr int decoder_max_mtp_steps = 4;
inline constexpr int decoder_max_generated_top_logprobs = 20;
inline constexpr std::size_t decoder_prefix_max_salt_bytes = 256;
inline constexpr int decoder_default_max_num_batched_tokens = 32768;
inline constexpr int decoder_batch_max_lanes = 32;
inline constexpr int deepseek_v41_image_token_id = 129264;
inline constexpr int deepseek_v41_image_max_source_dimension = 16384;
inline constexpr std::size_t deepseek_v41_image_max_source_pixels = 16 * std::size_t{1024} * 1024;

struct DecoderLogitBias {
    int token_id = 0;
    float bias = 0.0F;
};

struct DecoderLogprob {
    int token_id = 0;
    float value = 0.0F;
};

struct DecoderTokenLogprobs {
    DecoderLogprob selected{};
    std::vector<DecoderLogprob> alternatives;
};

using DecoderPromptLogprobs = std::vector<std::shared_ptr<const DecoderTokenLogprobs>>;

enum class DecoderFinishReason {
    length,
    stop,
    cancelled,
    constraint,
    aborted,
};

struct DecoderOptions {
    int max_new_tokens = 1;
    std::optional<int> stop_token_id;
    int top_logits = 0;
    int mtp_steps = 0;
    std::unordered_set<int> additional_stop_token_ids;
    bool eager = false;
    double temperature = 0.0;
    double top_p = 1.0;
    std::int64_t top_k = -1;
    std::optional<std::int64_t> seed = std::nullopt;
    std::string prefix_cache_salt;
    double min_p = 0.0;
    int max_num_batched_tokens = decoder_default_max_num_batched_tokens;
    bool incremental_kv = false;
    int generated_top_logprobs = -1;
    std::shared_ptr<const std::vector<DecoderLogitBias>> logit_bias;
    double frequency_penalty = 0.0;
    double presence_penalty = 0.0;
    double repetition_penalty = 1.0;
    int min_new_tokens = 0;
    bool ignore_eos = false;
    bool score_prompt = false;
    int prompt_logprob_start = 0;
    std::shared_ptr<const std::vector<int>> label_token_ids = nullptr;
    std::function<int(const int*, int, bool)> text_stop;
    bool publish_prefix_checkpoints = true;
    int prompt_retention_end = 0;

    bool samples() const;
    bool stops_at(int token) const;
};

class DecoderSamplingError : public std::runtime_error {
  public:
    DecoderSamplingError();
};

class DecoderConstraintError : public std::runtime_error {
  public:
    DecoderConstraintError();
};

class DecoderCapacityError : public std::runtime_error {
  public:
    DecoderCapacityError(const char* message, bool retryable);
    DecoderCapacityError(const DecoderCapacityError&);
    DecoderCapacityError(DecoderCapacityError&&) noexcept;
    DecoderCapacityError& operator=(const DecoderCapacityError&) = delete;
    DecoderCapacityError& operator=(DecoderCapacityError&&) = delete;
    ~DecoderCapacityError() override;
    bool retryable() const noexcept;

  private:
    bool retryable_;
};

class CacheResetUnavailable : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

struct DecoderCallbacks {
    std::function<bool(int)> on_token;
    std::function<bool()> is_cancelled;
    std::function<bool()> on_admitted;
    std::function<bool()> on_stream_poll;
    bool buffer_decode_output = false;
    std::function<bool(std::size_t)> on_prompt_admitted;
    std::function<bool(int, const std::shared_ptr<const DecoderTokenLogprobs>&)> on_scored_token;
    std::function<bool(int)> on_wave_batch;
};

struct DecoderResult {
    std::vector<int> output_token_ids;
    DecoderFinishReason finish_reason = DecoderFinishReason::length;
    std::size_t mtp_drafted_tokens = 0;
    std::size_t mtp_accepted_tokens = 0;
    std::size_t mtp_rounds = 0;
    std::size_t cached_prompt_tokens = 0;
    std::optional<std::size_t> matched_text_stop = std::nullopt;
    std::vector<std::shared_ptr<const DecoderTokenLogprobs>> generated_logprobs;
    std::shared_ptr<const DecoderPromptLogprobs> prompt_logprobs = nullptr;
    std::shared_ptr<const std::vector<double>> label_logprobs = nullptr;
};

struct PrefixCacheStats {
    std::size_t device_bytes = 0;
    int entries = 0;
    int pages = 0;
    std::uint64_t hits = 0;
    std::uint64_t cached_tokens = 0;
    std::uint64_t prefill_tokens = 0;
    std::uint64_t stores = 0;
    std::uint64_t evictions = 0;
    std::size_t draft_device_bytes = 0;
    std::uint64_t draft_cached_rows = 0;
    std::uint64_t draft_prefill_rows = 0;
    std::uint64_t draft_misses = 0;
    std::uint64_t gqa_restored_tokens = 0;
    std::uint64_t gqa_read_only_tokens = 0;
    std::uint64_t gqa_computed_tokens = 0;
    std::uint64_t gqa_matched_tokens = 0;
    std::uint64_t gdn_matched_tokens = 0;
    std::uint64_t prefill_checkpoints_planned = 0;
    std::uint64_t prefill_checkpoints_resident = 0;
    std::uint64_t prefill_checkpoints_published = 0;
    std::uint64_t prefill_checkpoints_declined = 0;
    std::size_t pending_release_bytes = 0;
    std::size_t failed_release_bytes = 0;
    int gqa_page_capacity = 0;
    int gdn_slot_capacity = 0;
    int draft_pages = 0;
    std::uint64_t gqa_resident_hits = 0;
    std::uint64_t gqa_resident_tokens = 0;
    std::uint64_t gdn_resident_hits = 0;
    std::uint64_t gdn_resident_tokens = 0;
};

struct TpArRankCounters {
    std::uint64_t ar_calls_total = 0;
    std::uint64_t ar_mnnvl_oneshot_total = 0;
    std::uint64_t ar_mnnvl_twoshot_total = 0;
    std::uint64_t ar_nccl_total = 0;
    std::uint64_t ar_fallback_disabled_total = 0;
    std::uint64_t ar_fallback_setup_unavailable_total = 0;
    std::uint64_t ar_fallback_oversize_total = 0;
    std::uint64_t ar_fallback_capture_mismatch_total = 0;
    std::uint64_t ar_fallback_unaligned_total = 0;
    std::uint64_t ar_fallback_after_error_total = 0;
    std::uint64_t ar_vendor_failed_total = 0;
    std::uint64_t ar_bytes_payload_total = 0;
    std::uint64_t ar_bytes_aggregated_total = 0;
};

struct TpArWidthCounters {
    std::uint64_t width = 0;
    std::vector<std::uint64_t> mnnvl_calls_total;
    std::vector<std::uint64_t> nccl_calls_total;
    std::vector<std::uint64_t> bytes_payload_total;
};

struct TpArCounters {
    int ranks = 0;
    bool mnnvl_built = false;
    bool mnnvl_active = false;
    std::vector<TpArRankCounters> per_rank;
    std::vector<TpArWidthCounters> widths;
};

struct SchedulerConfig {
    int32_t max_active = 0;
    int32_t max_num_batched_tokens = 0;
    int32_t mtp_steps = 0;
    int32_t trace_batches = 0;
    int32_t eager = 0;
    int32_t prefix_gqa_pages = 0;
    int32_t prefix_gdn_slots = 0;
    int32_t prefix_cache_enabled = 0;
    int32_t dp_size = 1;
    int32_t tp_size = 1;
    int32_t pp_size = 1;
    int32_t ep_size = 1;
    std::optional<std::string> lmcache_json;
};

struct DepPrefillRows {
    std::size_t rank_count = 0;
    std::array<std::uint64_t, SGLANG_MODEL_DEP_RANKS_V2> rows{};
};

struct DepRankMetrics {
    std::uint64_t routed = 0;
    std::uint64_t admitted = 0;
    std::uint64_t queue_wait_ns = 0;
    std::uint64_t cache_hits = 0;
    std::uint64_t cache_misses = 0;
    std::uint64_t matched_rows = 0;
    std::uint64_t replay_rows = 0;
    std::uint64_t fresh_rows = 0;
    std::uint64_t verify_rows = 0;
    std::uint64_t draft_rows = 0;
    std::uint64_t accepted_draft_rows = 0;
    std::uint64_t evictions = 0;
    std::uint64_t dummy_waves = 0;
    std::uint64_t dummy_wave_ns = 0;
    std::uint64_t cancelled_waiters = 0;
    std::uint64_t cancelled_active = 0;
    std::uint64_t queue_rejections = 0;
    std::uint64_t capacity_rejections = 0;
    std::int32_t active = 0;
    std::int32_t waiting = 0;
    std::int32_t resident_pages = 0;
    std::int32_t pinned_pages = 0;
    std::int32_t max_active_observed = 0;
    std::int32_t max_target_rows_observed = 0;
};

struct DepMetrics {
    std::int32_t rank_count = 0;
    std::int32_t max_active_per_rank = 0;
    std::int32_t max_target_rows_per_rank = 0;
    std::int32_t rewind_rows = 0;
    std::int32_t page_tokens = 0;
    std::int32_t page_bytes = 0;
    std::int32_t page_capacity_per_rank = 0;
    std::int32_t max_waiting_per_rank = 0;
    std::uint64_t cache_epoch = 0;
    std::uint64_t waves = 0;
    DepRankMetrics ranks[SGLANG_MODEL_DEP_RANKS_V2]{};
};

struct LmcacheMetrics {
    bool enabled = false;
    bool ready = false;
    std::uint64_t disk_capacity_bytes = 0;
    std::uint64_t staging_capacity_bytes = 0;
    std::uint64_t directory_entries = 0;
    std::uint64_t offload_pages = 0;
    std::uint64_t offload_skipped = 0;
    std::uint64_t load_hit_pages = 0;
    std::uint64_t load_miss_pages = 0;
    std::uint64_t load_errors = 0;
    std::int32_t staging_active = 0;
    std::string raw_json;
};

struct BatchMetrics {
    PrefixCacheStats cache;
    std::uint64_t prompt_tokens = 0;
    std::uint64_t generation_tokens = 0;
    std::uint64_t prefill_requests = 0;
    TpArCounters tp_ar;
    bool tp_ar_present = false;
    std::uint64_t resident_admission_retries = 0;
    std::uint64_t mailbox_grace_timeouts = 0;
    int admission_waiting_for_capacity = 0;
    std::optional<DepMetrics> dep;
    std::optional<std::uint64_t> dep_all_ranks_active_waves;
    std::optional<LmcacheMetrics> lmcache;
};

struct BatchRuntimeState {
    bool ready = false;
    int running_requests = 0;
    std::uint64_t generation_tokens = 0;
};

struct BatchProfileStep {
    std::uint64_t elapsed_ns = 0;
    int width = 0;
    int prefill_rows = 0;
    int decode_lanes = 0;
    std::uint32_t graph_slots = 0;
    std::uint32_t verification_graph_slots = 0;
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

}
