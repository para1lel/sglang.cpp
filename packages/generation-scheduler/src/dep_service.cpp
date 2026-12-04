#include "sglang/generation_scheduler/detail/dep_state.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace sglang::server {

DepService::State::State(SchedulerProviders providers, const SchedulerOptions& options)
    : providers(providers), options(options), ranks{DepRank(0), DepRank(0), DepRank(0), DepRank(0)},
      worker([this] { run(); }) {
}

DepService::State::~State() {
    const std::scoped_lock lock(mutex);
    closing = true;
    changed.notify_all();
}

void DepService::State::fail(const std::exception_ptr& error) {
    failure = error;
    for (auto& rank : ranks) {
        for (const auto& job : rank.queue) {
            if (job->aborted())
                job->input.request_id->finish_abort();
            job->error = error;
        }
        rank.queue.clear();
        rank.queued_rows = 0;
        for (auto& job : rank.lanes) {
            if (!job)
                continue;
            if (job->input.request_id != nullptr && !job->input.request_id->finish())
                job->input.request_id->finish_abort();
            job->error = error;
            job->clear_pending();
            rank.release_media(*job);
            rank.cache.release(job->lease);
            job->lane = -1;
            job.reset();
        }
    }
    changed.notify_all();
}

void DepService::State::mark_all_cancelled() {
    for (const auto& rank : ranks) {
        for (const auto& job : rank.queue)
            job->cancelled = true;
        for (const auto& job : rank.lanes) {
            if (job)
                job->cancelled = true;
        }
    }
}

void DepService::State::run() {
    try {
        auto model_options = options.dep;
        DepModel model(providers, model_options);
        std::unique_lock lock(mutex);
        const int capacity = model_options.page_capacity;
        ranks = {DepRank(capacity), DepRank(capacity), DepRank(capacity), DepRank(capacity)};
        started = true;
        changed.notify_all();
        while (true) {
            if (closing)
                mark_all_cancelled();
            remove_waiters();
            retire_cancelled(model);
            changed.notify_all();
            if (closing)
                return;
            DepWave wave;
            for (int rank = 0; rank < SGLANG_MODEL_DEP_RANKS; ++rank) {
                admit(model, rank);
                plan_rank(model, rank, wave);
            }
            changed.notify_all();
            if (!wave.empty()) {
                DepSteps results;
                run_wave(lock, model, wave, results);
            } else if (std::ranges::none_of(ranks, [](const auto& rank) {
                           return !rank.queue.empty() && rank.active() == 0;
                       })) {
                changed.wait(lock);
            }
        }
    } catch (...) {
        const std::scoped_lock lock(mutex);
        fail(std::current_exception());
    }
}

bool DepService::State::idle() const {
    return std::ranges::all_of(
        ranks, [](const auto& rank) { return rank.queue.empty() && rank.active() == 0; });
}

int DepService::State::active() const {
    int count = 0;
    for (const auto& rank : ranks) {
        count += static_cast<int>(std::ranges::count_if(
            rank.lanes, [](const auto& job) { return job && !job->health_check; }));
    }
    return count;
}

bool DepService::State::ready() const {
    return started && !closing && !failure;
}

SglangSchedulerDepMetricsV1 DepService::State::dep_stats() const {
    SglangSchedulerDepMetricsV1 metrics{
        SGLANG_MODEL_DEP_RANKS,
        options.dep.max_lanes,
        options.dep.max_target_rows,
        options.dep_prefix_rewind,
        cache::dep_page_tokens,
        cache::dep_page_bytes,
        ranks.front().cache.stats().capacity,
        options.dep_max_waiting,
        cache_epoch,
        waves,
        {},
    };
    for (int i = 0; i < SGLANG_MODEL_DEP_RANKS; ++i) {
        const auto& rank = ranks[i];
        const auto pages = rank.cache.stats();
        auto& stats = metrics.ranks[i];
        stats = rank.counters;
        stats.active = rank.active();
        stats.waiting = static_cast<int>(rank.queue.size());
        stats.resident_pages = pages.resident_pages;
        stats.pinned_pages = pages.pinned_pages;
        stats.evictions = pages.evictions;
    }
    return metrics;
}

DepService::DepService(SchedulerProviders providers, const SchedulerOptions& options)
    : state_(std::make_unique<State>(providers, options)) {
    rethrow_failure();
}

DepService::~DepService() = default;

DepService::Ticket DepService::submit(std::vector<BatchPrompt> prompts) {
    auto& state = *state_;
    const std::scoped_lock lock(state.mutex);
    if (state.failure)
        std::rethrow_exception(state.failure);
    if (state.closing || state.resetting)
        throw CacheResetUnavailable("DEP scheduler is quiescing");
    state.remove_waiters();
    Ticket ticket;
    ticket.reserve(prompts.size());
    try {
        for (auto& prompt : prompts) {
            auto job = std::make_shared<Job>(++state.next_sequence, std::move(prompt),
                                             state.options.dep.mtp_steps, false);
            state.enqueue(job);
            ticket.push_back(std::move(job));
        }
    } catch (...) {
        for (const auto& job : ticket) {
            auto& rank = state.ranks[job->rank];
            rank.queue.remove(job);
            rank.queued_rows -= job->estimated_rows;
            --rank.counters.routed;
        }
        throw;
    }
    state.changed.notify_all();
    return ticket;
}

void DepService::cancel(const Ticket& ticket) noexcept {
    const std::scoped_lock lock(state_->mutex);
    state_->cancel_jobs(ticket);
    state_->changed.notify_all();
}

void DepService::drain(const Ticket& ticket) noexcept {
    std::unique_lock lock(state_->mutex);
    state_->changed.wait(lock, [&] {
        return std::ranges::all_of(
            ticket, [](const auto& job) { return job->lane < 0 && (job->finish || job->error); });
    });
}

void DepService::notify_abort() noexcept {
    const std::scoped_lock lock(state_->mutex);
    state_->remove_waiters();
    state_->changed.notify_all();
}

void DepService::quiesce() {
    std::unique_lock lock(state_->mutex);
    state_->changed.wait(lock, [&] { return state_->failure || state_->idle(); });
}

bool DepService::ready() const {
    const std::scoped_lock lock(state_->mutex);
    return state_->ready();
}

void DepService::rethrow_failure() const {
    std::unique_lock lock(state_->mutex);
    state_->changed.wait(lock, [&] { return state_->started || state_->failure; });
    if (state_->failure)
        std::rethrow_exception(state_->failure);
}

BatchRuntimeState DepService::runtime_state() const {
    const std::scoped_lock lock(state_->mutex);
    return {state_->ready(), state_->active(), state_->counters.generation_tokens};
}

BatchMetrics DepService::metrics() const {
    const std::scoped_lock lock(state_->mutex);
    auto metrics = state_->counters;
    metrics.dep = state_->dep_stats();
    metrics.dep_all_ranks_active_waves = state_->all_ranks_active_waves;
    for (const auto& rank : state_->ranks) {
        const auto pages = rank.cache.stats();
        metrics.cache.device_bytes +=
            static_cast<std::size_t>(pages.capacity) * cache::dep_page_bytes;
        metrics.cache.entries += pages.resident_pages;
        metrics.cache.pages += pages.resident_pages;
        metrics.cache.stores += pages.stores;
        metrics.cache.evictions += pages.evictions;
    }
    return metrics;
}

bool DepService::reset_prefix_cache() {
    std::unique_lock lock(state_->mutex);
    if (state_->closing || state_->resetting)
        return false;
    state_->resetting = true;
    state_->changed.wait(lock, [&] { return state_->failure || state_->idle(); });
    state_->resetting = false;
    if (state_->failure)
        std::rethrow_exception(state_->failure);
    for (auto& rank : state_->ranks) {
        rank.cache.reset();
        rank.roots = {};
        rank.root_uses = {};
        rank.root_pending = {};
    }
    ++state_->cache_epoch;
    state_->changed.notify_all();
    return true;
}

bool DepService::wait_for_generation(Clock::time_point since, Clock::time_point deadline,
                                     const std::function<bool()>& cancelled) {
    auto& state = *state_;
    std::unique_lock lock(state.mutex);
    if (!state.ready() || state.resetting || cancelled() || Clock::now() >= deadline)
        return false;
    if (state.last_generation > since && state.last_generation <= deadline)
        return true;
    BatchPrompt prompt;
    prompt.prompt = {0};
    const auto probe = std::make_shared<Job>(++state.next_sequence, std::move(prompt), 0, true);
    try {
        state.enqueue(probe);
    } catch (const DecoderCapacityError&) {
        return false;
    }
    state.changed.notify_all();
    while (state.ready() && !cancelled() && !probe->finish && !probe->error &&
           Clock::now() < deadline && state.last_generation <= since) {
        state.changed.wait_until(lock,
                                 std::min(deadline, Clock::now() + std::chrono::milliseconds(10)));
    }
    state.cancel_jobs({probe});
    state.changed.notify_all();
    return state.last_generation > since && state.last_generation <= deadline;
}

bool DepService::start_profile(std::string name, std::size_t iterations) {
    const std::scoped_lock lock(state_->mutex);
    if (iterations == 0 || state_->profile)
        return false;
    state_->profile.emplace(std::move(name), std::vector<BatchProfileStep>{});
    state_->profile_limit = iterations;
    ++state_->profile_epoch;
    return true;
}

std::optional<BatchProfile> DepService::stop_profile() {
    const std::scoped_lock lock(state_->mutex);
    ++state_->profile_epoch;
    return std::exchange(state_->profile, std::nullopt);
}

}
