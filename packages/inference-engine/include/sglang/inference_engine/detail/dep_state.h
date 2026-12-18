#pragma once
#include "sglang/abi/model.h"
#include "sglang/inference_engine/dep_page_cache.h"
#include "sglang/inference_engine/detail/dep_lmcache.h"
#include "sglang/inference_engine/detail/engine.h"
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>
namespace sglang::engine::detail {
inline constexpr int kDepRanks = SGLANG_MODEL_DEP_RANKS_V2;
inline constexpr int kDepPageToks = cache::dep_page_tokens;
inline constexpr int kDepCtx = 1048576;
int dep_pages_for(int tok) noexcept;
int dep_step_toks(const EngineStep& s) noexcept;
void dep_push_hist(std::vector<int>& dst, const EngineStep& s);
std::uint64_t dep_ns_since(EngineService::Clock::time_point t) noexcept;
void dep_chk_arg(bool ok, const char* msg);
std::string dep_exception_message(const std::exception_ptr& e);
struct JobSignal {
    std::mutex mu;
    std::condition_variable cv;
};
class StepNotifier {
  public:
    StepNotifier();
    ~StepNotifier();
    StepNotifier(const StepNotifier&) = delete;
    StepNotifier& operator=(const StepNotifier&) = delete;
    StepNotifier(StepNotifier&&) = delete;
    StepNotifier& operator=(StepNotifier&&) = delete;
    void notify_batch(std::vector<std::shared_ptr<JobSignal>>& sigs);

  private:
    void run();
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::shared_ptr<JobSignal>> queue_;
    bool stopping_ = false;
    std::jthread worker_;
};
struct DepStepQueue {
    static constexpr int kCap = 4;
    std::array<DepStep, kCap> slots{};
    int head = 0;
    int count = 0;
    bool empty() const noexcept;
    std::size_t size() const noexcept;
    DepStep& front() noexcept;
    void push_back(DepStep&& s) noexcept;
    void pop_front() noexcept;
    void clear() noexcept;
};
struct DepJob {
    DepJob(std::uint64_t id, EnginePrompt p, int draft, bool h, std::shared_ptr<JobSignal> s);
    bool aborted() const;
    int rewind(const SchedulerOptions& o) const noexcept;
    bool has_room() const noexcept;
    void commit_position(int end) noexcept;
    void mark_cancelled() noexcept;
    void mark_admitted(int h);
    void push_step(DepStep&& s);
    void push_step_quiet(DepStep&& s);
    void set_fin(FinishReason f, bool ret, bool clr = false);
    void set_err(std::exception_ptr e, bool clr = false);
    EnginePrompt in;
    int pend;
    std::uint64_t seq;
    bool health;
    EngineService::Clock::time_point queued;
    std::shared_ptr<JobSignal> sig;
    std::vector<cache::DepMediaSpan> spans;
    cache::DepPageLease lease;
    SglangModelDepAdmitV2 dep_admit{0, 0, 0, -1, {{-1, 0}, {-1, 0}}};
    std::array<int, SGLANG_MODEL_DEP_CAPTURES_V2> mends{};
    std::vector<int> hist;
    DepStepQueue pending;
    std::atomic<int> pending_count{0};
    std::atomic<bool> staging_cancelled{false};
    std::optional<FinishReason> fin;
    std::exception_ptr err;
    int anc_slot = -1;
    int anc_end = 0;
    int lane = -1;
    int staging_hit = 0;
    int hit = 0;
    int rbegin = 0;
    int pos = 0;
    int bypass_debt = 0;
    int emitted = 0;
    bool rooted = false;
    bool admitted = false;
    bool cancelled = false;
    bool blocked = false;
    bool claimed = false;
    bool retired = false;
    bool lmcache_attempted = false;
    cache::DepMediaMatch preprobe_match{};
    std::uint64_t preprobe_tail_gen = 0;
    std::uint64_t preprobe_epoch = 0;
    std::uint64_t preprobe_stores = 0;
    std::uint64_t preprobe_evictions = 0;
    bool preprobed = false;
    bool preprobe_lmcache_checked = false;
};
using DepTicket = std::vector<std::shared_ptr<DepJob>>;
struct DepRank {
    static constexpr int kPart = SGLANG_MODEL_DEP_MEDIA_ROOTS_V2 / SGLANG_MODEL_DEP_CAPTURES_V2;
    static constexpr int kRoots = SGLANG_MODEL_DEP_MEDIA_ROOTS_V2 + kPart;
    explicit DepRank(int cap = 0);
    int active() const;
    int staging_count() const noexcept;
    int pending_prefill_rows(const SchedulerOptions& opt, int& running_requests) const;
    static int probe_limit(const DepJob& j) noexcept;
    cache::DepMediaMatch probe(const DepJob& j, bool on, int lim = -1) const;
    int reserve_root(const DepJob& j, int end, int kind);
    void reserve_media(DepJob& j, int rw);
    void pub_root(DepJob& j, int& slot, int end);
    void rel_media(const DepJob& j);
    std::list<std::shared_ptr<DepJob>> q;
    std::list<std::shared_ptr<DepJob>> staging;
    std::list<std::shared_ptr<DepJob>> staged_ready;
    std::array<std::shared_ptr<DepJob>, kMaxDepLanes> lanes;
    cache::DepPageCache cache;
    std::array<cache::DepMediaRoot, kRoots> roots{};
    std::array<std::uint64_t, kRoots> ruses{};
    std::array<bool, kRoots> rpend{};
    DepRankMetrics cnt{};
    EngineService::Clock::time_point last_gen;
    int health_waiters = 0;
    int next = 0;
};
struct DepWave {
    explicit DepWave(int n);
    void reset(int n) noexcept;
    void add(int r, const DepJob& j, int ph, int end);
    void snapshot_pages();
    std::array<std::array<SglangModelDepLanePlanV2, kMaxDepLanes>, kDepRanks> lanes{};
    DepPlans plans{};
    std::array<int, kDepRanks> rows{};
    std::vector<int32_t> page_ids;
    int rank_count = kDepRanks;
    int width = 0;
    int pre = 0;
    int dec = 0;
};
struct DepGpuWaveResult {
    std::uint64_t elapsed_ns = 0;
    EngineService::Clock::time_point done_at;
    std::exception_ptr err;
};
class DepGpuLauncher {
  public:
    explicit DepGpuLauncher(DepModel& model);
    ~DepGpuLauncher();
    DepGpuLauncher(const DepGpuLauncher&) = delete;
    DepGpuLauncher& operator=(const DepGpuLauncher&) = delete;
    DepGpuLauncher(DepGpuLauncher&&) = delete;
    DepGpuLauncher& operator=(DepGpuLauncher&&) = delete;
    void launch(std::uint64_t seq, const DepPlans& plans, int rank_count, DepSteps& steps);
    DepGpuWaveResult wait();
    bool is_done() const noexcept;
    void stop() noexcept;

  private:
    void run();
    DepModel& model_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stopping_ = false;
    bool busy_ = false;
    std::atomic<bool> done_{false};
    std::uint64_t seq_ = 0;
    const DepPlans* plans_ = nullptr;
    int rank_count_ = 0;
    DepSteps* steps_ = nullptr;
    DepGpuWaveResult result_{};
    std::jthread thread_;
};
void dep_fail_rank(DepRank& rank, const std::exception_ptr& err);
void dep_finish_cancelled_waiter(DepRank& rank, DepJob& job);
void dep_remove_rank_waiters(DepRank& rank);
bool dep_needs_publish(const DepJob& job, bool prefix_cache_enabled) noexcept;
bool dep_revalidate_match(const DepRank& rk, const DepJob& j, cache::DepMediaMatch& match) noexcept;
void dep_validate_prompt_tokens(const EnginePrompt& in);
void dep_enqueue_prepared(DepRank& o, const std::shared_ptr<DepJob>& j, int max_waiting);
void dep_cancel_closing(std::span<DepRank> ranks);
void dep_validate_commit(const SglangModelDepLanePlanV2& ln, const DepStep& res);
void dep_publish_task_item(DepRank& rk, DepJob& j, int commit_end, bool prefix_cache_enabled,
                           std::vector<cache::DepPublishedPage>* wave_new,
                           std::vector<std::size_t>* wave_ends);
void dep_handle_completed_load(DepRank& rk, DepLoadDone& ld, bool closing_or_failed);
bool dep_try_stage_lmcache_at(DepLmcache* lmcache, int r, DepRank& rk,
                              std::list<std::shared_ptr<DepJob>>::iterator it,
                              const cache::DepPrefix& local, bool c);
void dep_finish_admit(DepRank& rk, EngineMetrics& cnt, const std::shared_ptr<DepJob>& j,
                      std::shared_ptr<DepJob>*& slot, std::shared_ptr<DepJob>* end);
struct DepPreProbeArgs {
    DepLmcache* lmcache = nullptr;
    const DepGpuLauncher* launcher = nullptr;
    int rank = 0;
    int max_lanes = 0;
    bool wave_inflight = false;
};
bool dep_pre_probe_rank(DepRank& rk, DepPreProbeArgs args);
struct DepMetricsArgs {
    const EngineMetrics* cnt = nullptr;
    const SchedulerOptions* opt = nullptr;
    std::span<const DepRank> ranks;
    int dp_ranks = 1;
    std::uint64_t epoch = 0;
    std::uint64_t waves = 0;
    std::uint64_t all_waves = 0;
};
void dep_fill_metrics_locked(EngineMetrics& out, DepMetricsArgs args, int& staging_active);
void dep_drain_ticket(const DepTicket& ticket);
struct DebtInput {
    int debt = 0;
    int dec_lanes = 0;
    int pre_ranks = 0;
    int max_pre_rows = 0;
    int dp_ranks = 4;
    int max_decode_debt = -1;
};
struct PrefillPressure {
    int ready = 0;
    int heavy = 0;
    std::array<int, kDepRanks> rank_rows{};
    int rank_count = 0;
    int max_waiting = 0;
    void add(const DepRank& rk);
    int quantile_rows(int dp_ranks) const noexcept;
};
struct PrefillCapArgs {
    int dp_ranks = 0;
    int max_target_rows = 0;
    bool any_decode = false;
    PrefillPressure pressure;
    int mixed_prefill_cap = 0;
    int prefill_interval = 0;
    int prefill_flush_cap = 0;
    int max_waiting = 0;
};
struct CadencePolicy {
    int interval = 0;
    int max_waiting = 0;
};
int dep_prefill_cap(PrefillCapArgs args) noexcept;
void dep_plan_decode(DepRank& rk, int r, DepWave& w, const DepOptions& opt);
void dep_plan_prefill(const DepRank& rk, int r, DepWave& w, int pre_cap, bool any_decode);
void dep_complete_plan(std::span<DepRank> ranks, DepWave& w, const DepOptions& opt,
                       int& decode_debt, int& pre_hold);
DepJob* dep_find_blocked_victim(const DepRank& rk) noexcept;
std::pair<int, int> dep_planned_prefill_stats(const DepWave& w) noexcept;
int dep_next_decode_debt(DebtInput d) noexcept;
bool dep_decide_skip_prefill(int dp_ranks, int dec_lanes, PrefillPressure pressure, int& debt,
                             int& hold, int max_hold = -1,
                             CadencePolicy cadence = CadencePolicy()) noexcept;
}
