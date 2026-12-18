#pragma once
#include "sglang/abi/kvcache.h"
#include "sglang/abi/model.h"
#include "sglang/inference_engine/dep_page_cache.h"
#include "sglang/inference_engine/types.h"
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>
namespace sglang::engine {
struct ModelProvider {
    const SglangModelV2* api = nullptr;
    void* ctx = nullptr;
};
struct KvCacheProvider {
    const SglangKvCacheExternalV1* api = nullptr;
    void* ctx = nullptr;
};
struct DepOptions {
    int32_t page_tokens = SGLANG_MODEL_DEP_PAGE_TOKENS_V2;
    int32_t page_capacity = 0;
    int32_t max_lanes = kMaxDepLanes;
    int32_t max_target_rows = 32768;
    int32_t mtp_steps = 5;
    int32_t cuda_graphs = 0;
    int32_t mixed_prefill_cap = 0;
    int32_t max_decode_debt = -1;
    int32_t max_prefill_hold = -1;
    int32_t single_rank_heavy_debt = 0;
    int32_t prefill_interval = 0;
    int32_t prefill_flush_cap = 0;
    int32_t max_waiting = 128;
};
struct SchedulerOptions {
    EngineConfig config{};
    DepOptions dep{};
    int dep_prefix_rewind = 140;
    int dep_max_waiting = 128;
    bool frontend_explicit = false;
};
struct ModelSessionOptions {
    bool cuda_graphs = true;
    int max_active = 1;
    int max_num_batched_tokens = kMaxStepTokens;
    bool tp_verification_graphs = true;
    bool resident_prefix_cache = false;
    int prefix_gqa_pages = 0;
    int prefix_gdn_slots = 0;
};
struct ModelBackendInfo {
    int dp_size = 1;
    int tp_size = 1;
    int pp_size = 1;
    int ep_size = 1;
    std::string cache_identity;
};
struct ReqCallbackBox {
    const RequestOptions* options = nullptr;
};
void check_model_status(int32_t status, const SglangErrorV1& error);
void read_dep_media(ModelProvider prov, const EnginePrompt& prompt, int end,
                    std::vector<cache::DepMediaSpan>& spans, bool& rooted);
int32_t finish_to_abi(std::optional<FinishReason> reason) noexcept;
bool emit_step(const EngineStep& step, EngineResult& res);
ModelBackendInfo read_model_backend(ModelProvider prov);
std::string read_model_tp_ar_json(ModelProvider prov, int tp_size);
std::string format_config_json(const EngineConfig& cfg, std::string_view lmcache_json);
std::string format_state_json(const EngineRuntimeState& st);
std::string format_dep_prefill_json(const EngineRuntimeState& st);
std::string format_metrics_json(const EngineMetrics& m);
std::string format_profile_json(const EngineProfile& p);
class ModelSession {
  public:
    using Selection = std::array<bool, kMaxLanes>;
    using Steps = std::array<EngineStep, kMaxLanes>;
    ModelSession(ModelProvider prov, const ModelSessionOptions& options);
    ~ModelSession();
    ModelSession(const ModelSession&) = delete;
    ModelSession& operator=(const ModelSession&) = delete;
    ModelSession(ModelSession&&) = delete;
    ModelSession& operator=(ModelSession&&) = delete;
    int admit(int slot, std::vector<int>&& prompt, const RequestOptions& options,
              const SglangConstraintHandleV2* constraint, const SglangModelMediaV2* media);
    void cancel(int slot);
    Steps advance_chunked(const Selection& selected, std::span<const int> order,
                          EngineStepStats* stats);
    bool available() const;
    PrefixCacheStats prefix_cache_stats() const;
    void reset_prefix_cache();
    std::size_t request_device_allocation_bytes() const;
    void release_retired_allocations();

  private:
    ModelProvider prov_;
    SglangModelSessionV2* session_ = nullptr;
    std::array<ReqCallbackBox, kMaxLanes> cb_{};
};
class BatchTrace {
  public:
    using Steps = ModelSession::Steps;
    struct Limits {
        int max_active = 0;
        int max_num_batched_tokens = 0;
        int mtp_steps = 0;
    };
    BatchTrace(bool tc, const PrefixCacheStats& c);
    void failed(std::size_t bytes);
    void step(int width, const Steps& steps, const EngineStepStats& stats, std::size_t bytes,
              Limits limits);
    void cache(const PrefixCacheStats& current, const Steps& steps);

  private:
    bool trace_cache_;
    std::size_t last_bytes_ = 0;
    PrefixCacheStats last_cache_;
};
EngineProfileStep make_profile_step(std::uint64_t elapsed, int width,
                                    const ModelSession::Steps& steps, const EngineStepStats& stats);
struct DepStep {
    int committed_end = -1;
    int draft_rows = 0;
    EngineStep output;
    EngineStep overflow;
};
using DepPlans = std::array<SglangModelDepRankPlanV2, SGLANG_MODEL_DEP_RANKS_V2>;
using DepSteps = std::array<std::array<DepStep, kMaxDepLanes>, SGLANG_MODEL_DEP_RANKS_V2>;
class DepModel {
  public:
    DepModel(ModelProvider prov, DepOptions& options);
    ~DepModel();
    DepModel(const DepModel&) = delete;
    DepModel& operator=(const DepModel&) = delete;
    DepModel(DepModel&&) = delete;
    DepModel& operator=(DepModel&&) = delete;
    void admit(int rank, int lane, const EnginePrompt& prompt, const SglangModelDepAdmitV2& dep);
    void retire(int rank, int lane);
    void advance(std::uint64_t sequence, const DepPlans& plans, int rank_count, DepSteps& steps);
    bool has_kv_transfer() const noexcept;
    int32_t kv_staging_acquire(int rank, uint32_t page_count, SglangModelKvStagingV2& out,
                               SglangErrorV1* error) const noexcept;
    void kv_staging_release(uint64_t handle) const noexcept;
    int32_t kv_pages_export_async(int rank, const uint32_t* page_ids, uint32_t page_count,
                                  uint64_t staging_handle, SglangErrorV1* error) const noexcept;
    int32_t kv_pages_import_async(int rank, const uint32_t* page_ids, uint32_t page_count,
                                  uint64_t staging_handle, SglangErrorV1* error) const noexcept;
    int32_t kv_transfer_wait(uint64_t staging_handle, int64_t timeout_ns, int32_t* ready_out,
                             SglangErrorV1* error) const noexcept;

  private:
    ModelProvider prov_;
    SglangModelSessionV2* session_ = nullptr;
    std::array<std::array<ReqCallbackBox, kMaxDepLanes>, SGLANG_MODEL_DEP_RANKS_V2> cb_{};
};
class EngineService {
  public:
    using Clock = std::chrono::steady_clock;
    using Ticket = std::shared_ptr<void>;
    static std::unique_ptr<EngineService> create(int argc, const char* const* argv,
                                                 ModelProvider prov, KvCacheProvider kv_prov);
    static void validate_args(int argc, const char* const* argv);
    virtual ~EngineService();
    EngineService(const EngineService&) = delete;
    EngineService& operator=(const EngineService&) = delete;
    EngineService(EngineService&&) = delete;
    EngineService& operator=(EngineService&&) = delete;
    void open();
    bool run(int slot, std::vector<EnginePrompt>& prompts, int dp_rank, const EngineCallbacks& ecb);
    const EngineConfig& config() const noexcept;
    void quiesce();
    virtual bool ready() const = 0;
    virtual void notify_abort() noexcept = 0;
    virtual void rethrow_failure() const = 0;
    virtual EngineRuntimeState runtime_state() const = 0;
    virtual EngineMetrics metrics() const = 0;
    virtual std::string lmcache_config_json() const;
    virtual bool reset_prefix_cache() = 0;
    virtual bool start_profile(std::string name, std::size_t iterations) = 0;
    virtual std::optional<EngineProfile> stop_profile() = 0;
    virtual bool wait_for_generation(int dp_rank, Clock::time_point since,
                                     Clock::time_point deadline,
                                     const std::function<bool()>& cancelled) = 0;
    virtual Ticket submit(int dp_rank, std::vector<EnginePrompt>& prompts);
    virtual void cancel_ticket(const Ticket& ticket) noexcept;
    virtual void drain_ticket(const Ticket& ticket) noexcept;
    virtual bool run_engine(int slot, std::vector<EnginePrompt>& prompts, const Ticket& ticket,
                            const EngineCallbacks& callbacks) = 0;
    virtual void quiesce_engine() = 0;

  protected:
    EngineService();

  private:
    EngineConfig cfg_{};
    bool dep_ = false;
    bool accepting_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<bool> active_;
};
std::unique_ptr<EngineService> make_batch_engine(ModelProvider prov, EngineConfig& cfg);
std::unique_ptr<EngineService> make_dep_engine(ModelProvider prov, KvCacheProvider kv_prov,
                                               std::string cache_identity,
                                               const SchedulerOptions& options);
}
