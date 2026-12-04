#pragma once

#include "sglang/dep_page_cache.h"
#include "sglang/generation_scheduler/detail/dep_service.h"

#include <condition_variable>
#include <list>
#include <mutex>
#include <thread>

namespace sglang::server {

struct DepService::Job {
    Job(std::uint64_t id, BatchPrompt prompt, int draft_steps, bool health);
    bool aborted() const;
    int hit_limit() const;
    int initial_pages() const;
    bool output_full() const;
    bool has_pending() const;
    void push_pending(DepStep&& step);
    std::optional<DepStep> take_pending();
    void clear_pending();

    BatchPrompt input;
    int prompt_end;
    std::uint64_t sequence;
    bool health_check;
    Clock::time_point queued_at;
    std::vector<cache::DepMediaSpan> media_spans;
    cache::DepPageLease lease;
    SglangModelDepMediaReplayV1 media_replay{-1, {{-1, 0}, {-1, 0}}};
    std::array<int, SGLANG_MODEL_DEP_MEDIA_CAPTURES> media_ends{};
    int media_ancestor_slot = -1;
    int media_ancestor_end = 0;
    bool rooted_media = false;
    TextStopMatch text_stop;
    std::vector<int> output_history;
    std::optional<std::size_t> matched_stop;
    std::array<DepStep, 2> pending{};
    std::size_t pending_head = 0;
    std::size_t pending_count = 0;
    std::optional<DecoderFinishReason> finish;
    std::exception_ptr error;
    int rank = -1;
    int lane = -1;
    int hit = 0;
    int replay_begin = 0;
    int position = 0;
    std::uint64_t estimated_rows = 0;
    int emitted = 0;
    bool admitted = false;
    bool cancelled = false;
    bool growth_blocked = false;
    bool completion_claimed = false;
};

struct DepRank {
    explicit DepRank(int page_capacity);
    int active() const;
    cache::DepMediaMatch match_media(const DepService::Job& job, int limit) const;
    void use_media(DepService::Job& job, cache::DepMediaMatch match);
    void touch_media(int slot, std::uint64_t sequence);
    void reserve_media(DepService::Job& job, int rewind);
    void publish_media(DepService::Job& job);
    void release_media(const DepService::Job& job);

    enum class MediaRootKind : int { branch, tip, ancestor };
    static constexpr int media_root_partition =
        SGLANG_MODEL_DEP_MEDIA_ROOTS / SGLANG_MODEL_DEP_MEDIA_CAPTURES;
    static constexpr int media_root_count = SGLANG_MODEL_DEP_MEDIA_ROOTS + media_root_partition;

    int reserve_media_root(const DepService::Job& job, int end, MediaRootKind kind);
    void publish_media_root(DepService::Job& job, int& slot, int end);

    std::list<std::shared_ptr<DepService::Job>> queue;
    std::array<std::shared_ptr<DepService::Job>, decoder_batch_max_lanes> lanes;
    cache::DepPageCache cache;
    std::array<cache::DepMediaRoot, media_root_count> roots{};
    std::array<std::uint64_t, media_root_count> root_uses{};
    std::array<bool, media_root_count> root_pending{};
    SglangSchedulerDepRankV1 counters{};
    std::uint64_t queued_rows = 0;
    int next_lane = 0;
};

struct DepWave {
    DepWave();
    void append(int rank, const DepService::Job& job, int phase, int end);
    bool empty() const;

    std::array<std::array<SglangModelDepLanePlanV1, decoder_batch_max_lanes>,
               SGLANG_MODEL_DEP_RANKS>
        lanes{};
    DepPlans plans{};
    std::array<int, SGLANG_MODEL_DEP_RANKS> rows{};
    int width = 0;
    int prefill_rows = 0;
    int decode_lanes = 0;
};

struct DepService::State {
    State(SchedulerProviders providers, const SchedulerOptions& options);
    ~State();
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;
    void mark_all_cancelled();
    void run();
    void run_wave(std::unique_lock<std::mutex>& lock, DepModel& model, DepWave& wave,
                  DepSteps& results);
    int choose_rank(const Job& job);
    void enqueue(const std::shared_ptr<Job>& job);
    void remove_waiters();
    void cancel_jobs(const Ticket& ticket);
    static void retire(DepModel& model, DepRank& rank, Job& job);
    void retire_cancelled(DepModel& model);
    static bool retire_blocked(DepModel& model, DepRank& rank);
    void admit(DepModel& model, int rank);
    void plan_rank(DepModel& model, int rank, DepWave& wave);
    void plan_ready(int rank_id, DepWave& wave);
    void account_rows(const Job& job, const SglangModelDepLanePlanV1& lane, const DepStep& result);
    void commit(DepModel& model, int rank, const SglangModelDepLanePlanV1& lane, DepStep& result);
    void fail(const std::exception_ptr& error);
    bool idle() const;
    int active() const;
    bool ready() const;
    SglangSchedulerDepMetricsV1 dep_stats() const;

    SchedulerProviders providers;
    const SchedulerOptions options;
    std::array<DepRank, SGLANG_MODEL_DEP_RANKS> ranks;
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::exception_ptr failure;
    bool closing = false;
    bool resetting = false;
    bool started = false;
    std::uint64_t waves = 0;
    std::uint64_t all_ranks_active_waves = 0;
    std::uint64_t cache_epoch = 0;
    BatchMetrics counters;
    Clock::time_point last_generation;
    std::optional<BatchProfile> profile;
    std::size_t profile_limit = 0;
    std::uint64_t profile_epoch = 0;
    std::uint64_t next_sequence = 0;
    std::jthread worker;
};

inline constexpr int dep_context_limit = 1048576;
int dep_pages_for(int tokens);
std::optional<DecoderFinishReason> dep_step_finish(const DepStep& step);

}
