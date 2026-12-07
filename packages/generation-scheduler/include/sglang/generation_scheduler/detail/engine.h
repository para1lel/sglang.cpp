#pragma once
#include "sglang/core/plugin_api.h"
#include "sglang/generation_scheduler/detail/common.h"
#include "sglang/model_dep_batch_api.h"
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>
namespace sglang::server {
struct SchedulerProviders {
    SglangCapabilityV1 model{};
    SglangCapabilityV1 cache{};
    const void* model_instance = nullptr;
};
struct SchedulerOptions {
    SglangSchedulerConfigV1 config{};
    SglangModelDepOptionsV1 dep{};
    int dep_prefix_rewind = 0;
    int dep_max_waiting = 0;
    bool frontend_explicit = false;
};
struct ModelSessionOptions {
    bool cuda_graphs = true;
    int max_active = 1;
    int max_num_batched_tokens = decoder_batch_max_step_tokens;
    bool tp_verification_graphs = true;
    bool resident_prefix_cache = false;
    int prefix_gqa_pages = 0;
    int prefix_gdn_slots = 0;
};
struct ModelReqCb {
    const DecoderOptions* options = nullptr;
    const void* model_instance = nullptr;
};
class ModelSession {
  public:
    using Selection = std::array<bool, decoder_batch_max_lanes>;
    using Steps = std::array<DecoderBatchStep, decoder_batch_max_lanes>;
    ModelSession(SchedulerProviders providers, const ModelSessionOptions& options);
    ~ModelSession();
    ModelSession(const ModelSession&) = delete;
    ModelSession& operator=(const ModelSession&) = delete;
    ModelSession(ModelSession&&) = delete;
    ModelSession& operator=(ModelSession&&) = delete;
    int admit(int slot, std::vector<int>&& prompt, const DecoderOptions& options,
              const SglangModelConstraintV1* constraint, const SglangModelMediaV1* media);
    void cancel(int slot);
    Steps advance_chunked(const Selection& selected, std::span<const int> order,
                          DecoderBatchStepStats* stats);
    bool available() const;
    DecoderPrefixCacheStats prefix_cache_stats() const;
    void reset_prefix_cache();
    std::size_t request_device_allocation_bytes() const;
    void release_retired_allocations();

  private:
    const SglangModelBatchV1* api_ = nullptr;
    const void* inst_ = nullptr;
    SglangModelBatchSessionV1* session_ = nullptr;
    std::array<ModelReqCb, decoder_batch_max_lanes> cb_{};
};
class BatchTrace {
  public:
    using Steps = ModelSession::Steps;
    struct Limits {
        int max_active = 0;
        int max_num_batched_tokens = 0;
        int mtp_steps = 0;
    };
    BatchTrace(bool tc, const DecoderPrefixCacheStats& c);
    void failed(std::size_t bytes);
    void step(int width, const Steps& steps, const DecoderBatchStepStats& stats, std::size_t bytes,
              Limits limits);
    void cache(const DecoderPrefixCacheStats& current, const Steps& steps);

  private:
    bool trace_cache_;
    std::size_t last_bytes_ = 0;
    DecoderPrefixCacheStats last_cache_;
};
BatchProfileStep batch_profile_step(std::uint64_t elapsed, int width,
                                    const ModelSession::Steps& steps,
                                    const DecoderBatchStepStats& stats);
struct DepStep {
    int committed_end = -1;
    int draft_rows = 0;
    DecoderBatchStep output;
    DecoderBatchStep overflow;
};
using DepPlans = std::array<SglangModelDepRankPlanV1, SGLANG_MODEL_DEP_RANKS>;
using DepSteps = std::array<std::array<DepStep, decoder_batch_max_lanes>, SGLANG_MODEL_DEP_RANKS>;
class DepModel {
  public:
    DepModel(SchedulerProviders providers, SglangModelDepOptionsV1& options);
    ~DepModel();
    DepModel(const DepModel&) = delete;
    DepModel& operator=(const DepModel&) = delete;
    DepModel(DepModel&&) = delete;
    DepModel& operator=(DepModel&&) = delete;
    void admit(int rank, int lane, const BatchPrompt& prompt, int hit, int replay_begin,
               const SglangModelDepMediaReplayV1* media);
    void retire(int rank, int lane);
    void advance(std::uint64_t sequence, const DepPlans& plans, DepSteps& steps);

  private:
    const SglangModelDepBatchV1* api_ = nullptr;
    const void* inst_ = nullptr;
    SglangModelBatchSessionV1* session_ = nullptr;
    std::array<std::array<ModelReqCb, decoder_batch_max_lanes>, SGLANG_MODEL_DEP_RANKS> cb_{};
};
SglangModelBackendV1 read_model_backend(SchedulerProviders providers);
bool read_model_tp_ar(SchedulerProviders providers, int tp_size, decoder::TpArCounters& counters);
std::string read_model_cache_identity(SchedulerProviders providers);
ModelCacheKeys make_model_cache_keys(SchedulerProviders providers, const SglangModelMediaV1* media);
struct EngineCallbacks {
    std::function<bool()> is_cancelled;
    std::function<bool(std::size_t)> on_admitted;
    std::function<bool(std::size_t, const DecoderResult&, bool)> on_output;
    bool buffer_decode = false;
    bool per_token = false;
    bool indexed = false;
};
struct SchedulerEngine {
    using Clock = std::chrono::steady_clock;
    using Ticket = std::shared_ptr<void>;
    SchedulerEngine();
    virtual ~SchedulerEngine();
    SchedulerEngine(const SchedulerEngine&) = delete;
    SchedulerEngine& operator=(const SchedulerEngine&) = delete;
    SchedulerEngine(SchedulerEngine&&) = delete;
    SchedulerEngine& operator=(SchedulerEngine&&) = delete;
    virtual Ticket submit(std::vector<BatchPrompt>& prompts);
    virtual void cancel_ticket(const Ticket& ticket) noexcept;
    virtual void drain_ticket(const Ticket& ticket) noexcept;
    virtual bool generate(int slot, std::vector<BatchPrompt>& prompts, const Ticket& ticket,
                          const EngineCallbacks& callbacks) = 0;
    virtual void notify_abort() noexcept = 0;
    virtual void quiesce() = 0;
    virtual bool ready() const = 0;
    virtual void rethrow_failure() const = 0;
    virtual BatchRuntimeState runtime_state() const = 0;
    virtual BatchMetrics metrics() const = 0;
    virtual bool reset_prefix_cache() = 0;
    virtual bool wait_for_generation(Clock::time_point started, Clock::time_point deadline,
                                     const std::function<bool()>& cancelled) = 0;
    virtual bool start_profile(std::string name, std::size_t iterations) = 0;
    virtual std::optional<BatchProfile> stop_profile() = 0;
};
std::unique_ptr<SchedulerEngine> make_batch_engine(SchedulerProviders prov,
                                                   SglangSchedulerConfigV1& cfg);
std::unique_ptr<SchedulerEngine> make_dep_engine(SchedulerProviders providers,
                                                 const SchedulerOptions& options);
}
