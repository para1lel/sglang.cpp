#pragma once
#include "sglang/abi/engine.h"
#include "sglang/serving_http/model_client.h"
#include "sglang/serving_http/text_stop.h"
#include "sglang/serving_http/types.h"
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sglang::serving_http {

struct BatchPrompt {
    std::vector<int> prompt;
    DecoderOptions options;
    BatchRequestId* request_id = nullptr;
    std::shared_ptr<const NativeTextStops> text_stops;
    bool return_text_in_logprobs = false;
    bool no_stop_trim = false;
    bool skip_special_tokens = true;
    std::size_t expanded_tokens = 0;
    ModelConstraint model_constraint;
    ModelMedia model_media;
};

struct BatchCallbacks {
    std::function<bool()> is_cancelled;
    std::function<bool()> on_admitted;
    std::function<bool()> on_stream_poll;
    std::function<bool(std::size_t, const DecoderResult&, bool)> on_output;
    bool buffer_decode_output = false;
    std::function<bool(int)> on_wave_batch;
};

class EngineClient {
  public:
    using Clock = std::chrono::steady_clock;
    explicit EngineClient(SglangCapabilityV1 cap);

    void open();
    void quiesce();
    bool ready() const;
    void notify_abort() noexcept;
    void rethrow_failure() const;
    const SchedulerConfig& config() const noexcept;
    bool uses_mtp() const noexcept;
    BatchRuntimeState runtime_state() const;
    DepPrefillRows dep_prefill_rows() const;
    BatchMetrics metrics() const;
    bool reset_prefix_cache();
    bool start_profile(std::string_view name, std::size_t iterations);
    std::optional<BatchProfile> stop_profile();
    bool wait_for_generation(Clock::time_point deadline, const std::function<bool()>& cancelled,
                             int dp_rank);
    DecoderResult generate(int slot, const std::vector<int>& prompt, const DecoderOptions& options,
                           const DecoderCallbacks& callbacks, int dp_rank,
                           ModelConstraint constraint = nullptr, ModelMedia media = nullptr,
                           std::size_t expanded_tokens = 0);
    std::optional<std::vector<DecoderResult>>
    generate_batch(int slot, const std::vector<BatchPrompt>& prompts,
                   const BatchCallbacks& callbacks, int dp_rank);

  private:
    std::string query_json(const char* topic) const;
    SglangCapabilityV1 capability_{};
    const SglangEngineV2* api_ = nullptr;
    SchedulerConfig cfg_{};
};

using BatchService = EngineClient;

}
