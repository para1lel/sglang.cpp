#pragma once

#include "sglang/decoder_batch.h"
#include "sglang/generation_scheduler_api.h"
#include "sglang/parallel/counters.h"
#include "sglang/server/batch_runtime.h"

#include <atomic>
#include <functional>

struct SglangModelConstraintV1;

namespace sglang::server {

struct NativeTextStops;
using TextStopMatch = std::function<int(const int*, int, bool, std::optional<std::size_t>&)>;
using TextStopFactory = std::function<TextStopMatch()>;
TextStopFactory make_native_text_stop(std::shared_ptr<const NativeTextStops> stops);

struct BatchMetrics {
    DecoderPrefixCacheStats cache;
    std::uint64_t prompt_tokens = 0;
    std::uint64_t generation_tokens = 0;
    std::uint64_t prefill_requests = 0;
    decoder::TpArCounters tp_ar;
    bool tp_ar_present = false;
    std::uint64_t resident_admission_retries = 0;
    std::uint64_t mailbox_grace_timeouts = 0;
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
    BatchRequestId(void* context, int (*control)(void*, int32_t));

    bool dispatch();
    bool abort(bool dispatched_only = false);
    bool claim_completion();
    bool finish();
    void finish_abort();
    bool finished() const;
    bool aborted() const;
    bool aborted_waiting() const;
    static int control(void* context, int32_t operation) noexcept;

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
    void* context_ = nullptr;
    int (*control_)(void*, int32_t) = nullptr;
};

using ModelCacheKeys = std::function<std::shared_ptr<decoder::PrefixCacheKeys>(
    const std::vector<int>&, std::string_view, int, int)>;

struct BatchPrompt {
    std::vector<int> prompt;
    DecoderOptions options;
    BatchRequestId* request_id = nullptr;
    std::shared_ptr<const NativeTextStops> text_stops;
    bool return_text_in_logprobs = false;
    bool no_stop_trim = false;
    bool skip_special_tokens = true;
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
    std::function<bool()> is_cancelled;
    std::function<bool()> on_admitted;
    std::function<bool()> on_stream_poll;
    std::function<bool(std::size_t, const DecoderResult&, bool)> on_output;
    bool buffer_decode_output = false;
};

}
