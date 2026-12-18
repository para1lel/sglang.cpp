#pragma once
#include "sglang/abi/engine.h"
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
namespace sglang::engine {
inline constexpr int kMaxBatchLanes = 32;
inline constexpr int kMaxDepLanes = 64;
inline constexpr int kMaxLanes = kMaxBatchLanes;
inline constexpr int kDefaultMaxRunning = 8;
inline constexpr int kMaxStepTokens = 32768;
inline constexpr int kMaxMtpLanes = 4;
inline constexpr int kMaxMtpSteps = 4;
inline constexpr int kMaxTopLogprobs = 20;
inline constexpr std::size_t kMaxSaltBytes = 256;
enum class FinishReason { length, stop, cancelled, constraint, aborted };
class SamplingError : public std::runtime_error {
  public:
    SamplingError();
};
class ConstraintError : public std::runtime_error {
  public:
    ConstraintError();
};
class CapacityError : public std::runtime_error {
  public:
    CapacityError(const char* message, bool retryable);
    bool retryable() const noexcept;

  private:
    bool retryable_;
};
class CacheResetUnavailable : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};
struct Logprob {
    int32_t token_id = 0;
    float value = 0.0F;
};
struct TokenLogprobs {
    Logprob selected{};
    std::vector<Logprob> alternatives;
};
using PromptLogprobs = std::vector<std::shared_ptr<const TokenLogprobs>>;
struct LogitBias {
    int32_t token_id = 0;
    float bias = 0.0F;
};
struct RequestOptions {
    int max_new_tokens = 1;
    int min_new_tokens = 0;
    std::optional<int> stop_token_id;
    std::vector<int> additional_stop_token_ids;
    int top_logits = 0;
    int mtp_steps = 0;
    int max_num_batched_tokens = kMaxStepTokens;
    int generated_top_logprobs = -1;
    int prompt_logprob_start = 0;
    std::shared_ptr<const std::vector<int>> label_token_ids;
    double temperature = 0.0;
    double top_p = 1.0;
    std::int64_t top_k = -1;
    double min_p = 0.0;
    double frequency_penalty = 0.0;
    double presence_penalty = 0.0;
    double repetition_penalty = 1.0;
    std::optional<std::int64_t> seed;
    bool eager = false;
    bool incremental_kv = false;
    bool ignore_eos = false;
    bool score_prompt = false;
    bool publish_prefix_checkpoints = true;
    int prompt_retention_end = 0;
    std::vector<LogitBias> logit_bias;
    std::string prefix_cache_salt;
    const void* callback_ctx = nullptr;
    int32_t (*text_stop)(const void*, SglangTokenSpanV2, int32_t) = nullptr;
    std::function<bool()> claim_completion;
    bool samples() const noexcept;
    bool has_output_penalties() const noexcept;
    bool requires_target_only() const noexcept;
};
struct EnginePrompt {
    std::vector<int> prompt;
    RequestOptions options;
    const SglangConstraintHandleV2* constraint = nullptr;
    const SglangModelMediaV2* media = nullptr;
    std::size_t expanded_tokens = 0;
    std::function<int32_t(int32_t)> abort_ctl;
    std::size_t prompt_tokens() const noexcept;
};
struct EngineStep {
    std::optional<int> token;
    std::optional<FinishReason> finish_reason;
    bool decode = false;
    int mtp_drafted_tokens = 0;
    int mtp_accepted_tokens = 0;
    int mtp_replayed_rows = 0;
    bool mtp_boundary = false;
    std::array<int, kMaxMtpSteps> extra_tokens{};
    int extra_token_count = 0;
    bool sampling_failed = false;
    bool constraint_failed = false;
    int mtp_verified_rows = 0;
    std::shared_ptr<const TokenLogprobs> generated_logprobs = nullptr;
    std::array<std::shared_ptr<const TokenLogprobs>, kMaxMtpSteps> extra_generated_logprobs{};
    std::shared_ptr<const PromptLogprobs> prompt_logprobs = nullptr;
    std::shared_ptr<const std::vector<double>> label_logprobs = nullptr;
};
struct EngineStepStats {
    std::array<int, kMaxLanes> prefill_rows{};
    std::size_t prefill_workspace_bytes = 0;
    std::uint32_t graph_slots = 0;
    std::size_t peak_request_bytes = 0;
    int verification_lanes = 0;
    int verification_rows = 0;
    std::size_t sampling_workspace_bytes = 0;
    std::size_t constraint_workspace_bytes = 0;
    int target_rows = 0;
    std::uint32_t verification_graph_slots = 0;
    int layerwise_prefill_groups = 0;
    int layerwise_prefill_rows = 0;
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
struct EngineResult {
    std::vector<int> output_token_ids;
    FinishReason finish_reason = FinishReason::length;
    std::size_t mtp_drafted_tokens = 0;
    std::size_t mtp_accepted_tokens = 0;
    std::size_t mtp_rounds = 0;
    std::size_t cached_prompt_tokens = 0;
    std::vector<std::shared_ptr<const TokenLogprobs>> generated_logprobs;
    std::shared_ptr<const PromptLogprobs> prompt_logprobs;
    std::shared_ptr<const std::vector<double>> label_logprobs;
};
struct EngineConfig {
    int32_t max_active = kDefaultMaxRunning;
    int32_t max_num_batched_tokens = kMaxStepTokens;
    int32_t mtp_steps = kMaxMtpSteps;
    int32_t trace_batches = 0;
    int32_t eager = 0;
    int32_t prefix_gqa_pages = 0;
    int32_t prefix_gdn_slots = 0;
    int32_t prefix_cache_enabled = 1;
    int32_t dp_size = 1;
    int32_t tp_size = 1;
    int32_t pp_size = 1;
    int32_t ep_size = 1;
    std::string lmcache_json;
};
struct DepRankMetrics {
    uint64_t routed = 0, admitted = 0, queue_wait_ns = 0, cache_hits = 0, cache_misses = 0,
             matched_rows = 0, replay_rows = 0, fresh_rows = 0, verify_rows = 0, draft_rows = 0,
             accepted_draft_rows = 0, evictions = 0, dummy_waves = 0, dummy_wave_ns = 0,
             cancelled_waiters = 0, cancelled_active = 0, queue_rejections = 0,
             capacity_rejections = 0;
    int32_t active = 0, waiting = 0, resident_pages = 0, pinned_pages = 0, max_active_observed = 0,
            max_target_rows_observed = 0;
};
struct DepMetrics {
    int32_t rank_count = 0, max_active_per_rank = 0, max_target_rows_per_rank = 0, rewind_rows = 0,
            page_tokens = 0, page_bytes = 0, page_capacity_per_rank = 0, max_waiting_per_rank = 0;
    uint64_t cache_epoch = 0, waves = 0;
    DepRankMetrics ranks[SGLANG_MODEL_DEP_RANKS_V2]{};
};
struct EngineMetrics {
    PrefixCacheStats cache;
    std::uint64_t prompt_tokens = 0;
    std::uint64_t generation_tokens = 0;
    std::uint64_t prefill_requests = 0;
    std::string tp_ar_json;
    std::uint64_t resident_admission_retries = 0;
    std::uint64_t mailbox_grace_timeouts = 0;
    int admission_waiting_for_capacity = 0;
    std::optional<DepMetrics> dep;
    std::optional<std::uint64_t> dep_all_ranks_active_waves;
    std::string lmcache_json;
};
struct EngineRuntimeState {
    bool ready = false;
    int running_requests = 0;
    std::uint64_t generation_tokens = 0;
    std::string failure_message;
    int dep_rank_count = 0;
    std::array<int, SGLANG_MODEL_DEP_RANKS_V2> dep_pending_prefill_rows{};
};
struct EngineProfileStep {
    std::uint64_t elapsed_ns = 0;
    int width = 0;
    int prefill_rows = 0;
    int decode_lanes = 0;
    std::uint32_t graph_slots = 0;
    std::uint32_t verification_graph_slots = 0;
};
struct EngineProfile {
    std::string name;
    std::vector<EngineProfileStep> steps;
};
struct EngineCallbacks {
    std::function<bool()> is_cancelled;
    std::function<bool(std::size_t)> on_admitted;
    std::function<bool(std::size_t, const EngineResult&, bool)> on_output;
    bool buffer_decode = false;
    bool per_token = false;
    bool indexed = false;
};
}
