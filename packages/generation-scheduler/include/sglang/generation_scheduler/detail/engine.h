#pragma once
#include "sglang/model_batch_api.h"
#include "sglang/model_dep_batch_api.h"
#include "sglang/server/batch_client.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>
namespace sglang::server {
bool emit_step(const DecoderBatchStep& step, const DecoderCallbacks& cb, DecoderResult& res);
void check_model_status(int status, const SglangErrorV1& error);
struct SchedulerProviders {
    SglangCapabilityV1 model{}, cache{};
    const void* model_instance = nullptr;
};
struct SchedulerOptions {
    SglangSchedulerConfigV1 config{};
    SglangModelDepOptionsV1 dep{};
    int dep_prefix_rewind = 0, dep_max_waiting = 0;
    bool frontend_explicit = false;
};
struct ModelSessionOptions {
    bool cuda_graphs = true;
    int max_active = 1, max_num_batched_tokens = decoder_batch_max_step_tokens;
    bool tp_verification_graphs = true, resident_prefix_cache = false;
    int prefix_gqa_pages = 0, prefix_gdn_slots = 0;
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
        int max_active = 0, max_num_batched_tokens = 0, mtp_steps = 0;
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
    int committed_end = -1, draft_rows = 0;
    DecoderBatchStep output, overflow;
};
using DepPlans = std::array<SglangModelDepRankPlanV1, SGLANG_MODEL_DEP_RANKS>;
using DepSteps = std::array<std::array<DepStep, decoder_batch_max_lanes>, SGLANG_MODEL_DEP_RANKS>;
class DepModel {
  public:
    DepModel(SchedulerProviders providers, SglangModelDepOptionsV1& options);
    ~DepModel();
    DepModel(const DepModel&) = delete;
    DepModel& operator=(const DepModel&) = delete;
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
    bool buffer_decode = false, per_token = false, indexed = false;
};
std::unique_ptr<BatchService> make_batch_engine(SchedulerProviders prov,
                                                SglangSchedulerConfigV1& cfg);
std::unique_ptr<BatchService> make_dep_engine(SchedulerProviders providers,
                                              const SchedulerOptions& options);
}
