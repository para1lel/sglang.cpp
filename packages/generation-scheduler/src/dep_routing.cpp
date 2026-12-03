#include "sglang/generation_scheduler/detail/dep_state.h"

#include "sglang/generation_scheduler/detail/batch_abi.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace sglang::server {

int dep_pages_for(int tokens) {
    return (tokens + cache::dep_page_tokens - 1) / cache::dep_page_tokens;
}

DepService::Job::Job(std::uint64_t id, BatchPrompt prompt, int draft_steps, bool health)
    : input(std::move(prompt)), prompt_end(static_cast<int>(input.prompt.size())), sequence(id),
      health_check(health), queued_at(Clock::now()) {
    input.options.mtp_steps = draft_steps;
    if (input.native_text_stop) {
        text_stop = input.native_text_stop();
        input.options.text_stop = [this](const int* ids, int count, bool terminal) {
            return text_stop(ids, count, terminal, matched_stop);
        };
    }
}

bool DepService::Job::aborted() const {
    return input.request_id != nullptr && input.request_id->aborted();
}

int DepService::Job::hit_limit() const {
    return input.options.score_prompt
               ? std::clamp(input.options.prompt_logprob_start, 1, prompt_end) - 1
               : prompt_end - 1;
}

int DepService::Job::initial_pages() const {
    return dep_pages_for(prompt_end + static_cast<int>(input.options.max_new_tokens > 0));
}

bool DepService::Job::output_full() const {
    return pending_count == pending.size();
}

bool DepService::Job::has_pending() const {
    return pending_count != 0;
}

void DepService::Job::push_pending(DepStep&& step) {
    pending[(pending_head + pending_count) % pending.size()] = std::move(step);
    ++pending_count;
}

std::optional<DepStep> DepService::Job::take_pending() {
    if (!has_pending())
        return std::nullopt;
    auto step = std::move(pending[pending_head]);
    pending_head = (pending_head + 1) % pending.size();
    --pending_count;
    return step;
}

void DepService::Job::clear_pending() {
    pending = {};
    pending_head = 0;
    pending_count = 0;
}

DepRank::DepRank(int page_capacity) : cache(page_capacity) {
}

int DepRank::active() const {
    return static_cast<int>(
        std::ranges::count_if(lanes, [](const auto& job) { return bool(job); }));
}

namespace {

struct MediaSpans {
    int prompt_end;
    std::vector<cache::DepMediaSpan> spans;
    std::exception_ptr error;
};

int append_media_span(void* context, const SglangModelDepMediaSpanV1* span) noexcept {
    auto& input = *static_cast<MediaSpans*>(context);
    const int end = input.spans.empty() ? 0 : input.spans.back().offset + input.spans.back().length;
    try {
        if (span == nullptr || span->offset < end || span->offset >= input.prompt_end ||
            span->length <= 0 || span->length > input.prompt_end - span->offset)
            throw std::invalid_argument("Invalid DEP prepared media span");
        auto& output = input.spans.emplace_back(span->offset, span->length);
        std::ranges::copy(span->digest, output.digest.begin());
        return SGLANG_MODEL_OK;
    } catch (...) {
        input.error = std::current_exception();
        return SGLANG_MODEL_ERROR;
    }
}

void read_media_spans(SchedulerProviders providers, DepService::Job& job) {
    const auto& prompt = job.input;
    if (prompt.legacy_media)
        throw std::invalid_argument("Expected opaque model media for DEP generation");
    if (!prompt.model_media)
        return;
    const auto& model = providers.model;
    const auto& api = *static_cast<const SglangModelDepBatchV1*>(model.api);
    constexpr auto media_end =
        offsetof(SglangModelDepBatchV1, media_spans) + sizeof(SglangModelDepBatchV1::media_spans);
    if (api.base.struct_size < media_end || api.media_spans == nullptr)
        throw std::invalid_argument("Model DEP batch provider does not accept prepared media");
    const auto& tokens = prompt.prompt;
    if (prompt.expanded_tokens != 0 && prompt.expanded_tokens != tokens.size())
        throw std::invalid_argument("Expected expanded DEP prompt tokens with prepared media");
    SglangErrorV1 error{};
    MediaSpans output{.prompt_end = job.prompt_end, .spans = {}, .error = {}};
    const int status =
        api.media_spans(model.context, prompt.model_media.get(), {tokens.data(), tokens.size()},
                        append_media_span, &output, &error);
    if (output.error)
        std::rethrow_exception(output.error);
    check_model_status(status, error);
    if (output.spans.empty())
        throw std::invalid_argument("Model DEP batch provider returned no prepared media spans");
    job.media_spans = std::move(output.spans);
}

cache::DepPrefix prefix_probe(const DepRank& rank, const DepService::Job& job, bool caching) {
    if (!caching)
        return {};
    return rank.cache.probe(job.input.prompt, job.input.options.prefix_cache_salt, job.hit_limit(),
                            job.media_spans);
}

int prefill_rows(const DepService::Job& job, int hit, const SchedulerOptions& options) {
    return job.prompt_end - hit + std::min(hit, options.dep_prefix_rewind);
}

int session_owner(const DepRank& rank, std::string_view session_id) {
    const int active = static_cast<int>(std::ranges::count_if(rank.lanes, [&](const auto& job) {
        return job && !job->cancelled && job->input.session_id == session_id;
    }));
    const int waiting = static_cast<int>(std::ranges::count_if(rank.queue, [&](const auto& job) {
        return !job->cancelled && job->input.session_id == session_id;
    }));
    return active + waiting;
}

int rank_affinity(std::string_view session_id) {
    if (session_id.empty())
        return 0;
    std::uint64_t hash = 14695981039346656037ULL;
    for (const unsigned char byte : session_id)
        hash = (hash ^ byte) * 1099511628211ULL;
    return static_cast<int>(hash % SGLANG_MODEL_DEP_RANKS);
}

std::uint64_t outstanding_rows(const DepRank& rank, const SchedulerOptions& options) {
    std::uint64_t rows = rank.queued_rows;
    for (const auto& job : rank.lanes) {
        if (job)
            rows += std::max(0, job->prompt_end - job->position) + options.dep.mtp_steps + 1;
    }
    return rows;
}

}

int DepService::State::choose_rank(const Job& job) {
    const auto& input = job.input;
    if (!input.session_id.empty()) {
        for (int rank = 0; rank < SGLANG_MODEL_DEP_RANKS; ++rank) {
            if (session_owner(ranks[rank], input.session_id) != 0)
                return rank;
        }
    }
    if (input.data_parallel_rank >= 0)
        return input.data_parallel_rank;
    const int affinity = rank_affinity(input.session_id);
    using Score = std::tuple<bool, bool, std::uint64_t, int, int>;
    std::optional<Score> best;
    int chosen = 0;
    for (int rank = 0; rank < SGLANG_MODEL_DEP_RANKS; ++rank) {
        const auto& current = ranks[rank];
        const auto pages = current.cache.stats();
        const auto hit = prefix_probe(current, job, options.config.prefix_cache_enabled != 0);
        const int rows = prefill_rows(job, hit.pages * cache::dep_page_tokens, options);
        const int pressure = options.dep.max_target_rows * current.active() / options.dep.max_lanes;
        const Score score{
            current.queue.size() >= static_cast<std::size_t>(options.dep_max_waiting),
            job.initial_pages() - hit.pages + hit.unpinned > pages.capacity - pages.pinned_pages,
            outstanding_rows(current, options) + rows + pressure,
            (rank + SGLANG_MODEL_DEP_RANKS - affinity) % SGLANG_MODEL_DEP_RANKS,
            rank,
        };
        if (!best || score < *best) {
            best = score;
            chosen = rank;
        }
    }
    return chosen;
}

void DepService::State::enqueue(const std::shared_ptr<Job>& job) {
    const auto& input = job->input;
    if (input.data_parallel_rank < -1 || input.data_parallel_rank >= SGLANG_MODEL_DEP_RANKS)
        throw std::invalid_argument("Invalid DEP data parallel rank");
    if (input.options.max_new_tokens < 0 || job->prompt_end == 0)
        throw std::invalid_argument("Invalid DEP target token count");
    read_media_spans(providers, *job);
    const int rank = choose_rank(*job);
    auto& owner = ranks[rank];
    if (job->prompt_end > dep_context_limit ||
        input.options.max_new_tokens > dep_context_limit - job->prompt_end ||
        dep_pages_for(job->prompt_end + input.options.max_new_tokens) >
            owner.cache.stats().capacity) {
        ++owner.counters.capacity_rejections;
        throw DecoderCapacityError("DEP request exceeds context or empty-rank page capacity",
                                   false);
    }
    if (owner.queue.size() >= static_cast<std::size_t>(options.dep_max_waiting)) {
        ++owner.counters.queue_rejections;
        throw DecoderCapacityError("DEP rank admission queue is full", true);
    }
    const auto hit = prefix_probe(owner, *job, options.config.prefix_cache_enabled != 0);
    job->estimated_rows = prefill_rows(*job, hit.pages * cache::dep_page_tokens, options);
    owner.queue.push_back(job);
    owner.queued_rows += job->estimated_rows;
    job->rank = rank;
    if (!job->health_check)
        ++owner.counters.routed;
}

void DepService::State::remove_waiters() {
    for (auto& rank : ranks) {
        for (auto it = rank.queue.begin(); it != rank.queue.end();) {
            auto& job = **it;
            const bool aborted = job.aborted();
            if (!job.cancelled && !aborted) {
                ++it;
                continue;
            }
            if (aborted)
                job.input.request_id->finish_abort();
            job.finish = aborted ? DecoderFinishReason::aborted : DecoderFinishReason::cancelled;
            rank.queued_rows -= job.estimated_rows;
            ++rank.counters.cancelled_waiters;
            it = rank.queue.erase(it);
        }
    }
}

void DepService::State::cancel_jobs(const Ticket& ticket) {
    for (const auto& job : ticket) {
        if (!job->finish && !job->error && !job->completion_claimed)
            job->cancelled = true;
    }
    remove_waiters();
}

void DepService::State::retire(DepModel& model, DepRank& rank, Job& job) {
    model.retire(job.rank, job.lane);
    rank.cache.release(job.lease);
    const auto lane = std::exchange(job.lane, -1);
    rank.lanes[lane].reset();
}

void DepService::State::retire_cancelled(DepModel& model) {
    for (auto& rank : ranks) {
        for (const auto& job : rank.lanes) {
            if (!job || (!job->cancelled && !job->aborted()))
                continue;
            const bool aborted = job->aborted();
            if (aborted)
                job->input.request_id->finish_abort();
            job->clear_pending();
            job->finish = aborted ? DecoderFinishReason::aborted : DecoderFinishReason::cancelled;
            ++rank.counters.cancelled_active;
            retire(model, rank, *job);
        }
    }
}

void DepService::State::admit(DepModel& model, int rank_id) {
    auto& rank = ranks[rank_id];
    auto* const end = rank.lanes.begin() + options.dep.max_lanes;
    auto* slot = std::find(rank.lanes.begin(), end, nullptr);
    while (!rank.queue.empty() && slot != end) {
        const auto job = rank.queue.front();
        auto& prompt = job->input;
        const bool caching = options.config.prefix_cache_enabled != 0 && !job->health_check;
        const int limit = caching ? job->hit_limit() : 0;
        if (!rank.cache.acquire(prompt.prompt, prompt.options.prefix_cache_salt,
                                {.hit_limit = limit, .page_count = job->initial_pages()},
                                job->lease, job->hit, job->media_spans)) {
            ++counters.resident_admission_retries;
            break;
        }
        rank.queued_rows -= job->estimated_rows;
        rank.queue.pop_front();
        if (prompt.request_id != nullptr && !prompt.request_id->dispatch()) {
            rank.cache.release(job->lease);
            prompt.request_id->finish_abort();
            job->finish = DecoderFinishReason::aborted;
            ++rank.counters.cancelled_waiters;
            continue;
        }
        prompt.options.claim_completion = [this, current = job.get()] {
            const std::scoped_lock lock(mutex);
            if (current->cancelled || closing)
                return false;
            current->completion_claimed = current->input.request_id == nullptr ||
                                          current->input.request_id->claim_completion();
            return current->completion_claimed;
        };
        job->replay_begin = job->hit - std::min(job->hit, options.dep_prefix_rewind);
        job->position = job->replay_begin;
        job->lane = static_cast<int>(slot - rank.lanes.begin());
        try {
            model.admit(rank_id, job->lane, prompt, job->hit, job->replay_begin);
        } catch (...) {
            rank.cache.release(job->lease);
            job->lane = -1;
            if (prompt.request_id != nullptr && !prompt.request_id->finish()) {
                prompt.request_id->finish_abort();
                job->finish = DecoderFinishReason::aborted;
            } else {
                job->error = std::current_exception();
            }
            continue;
        }
        job->admitted = true;
        *slot = job;
        slot = std::find(std::next(slot), end, nullptr);
        if (job->health_check)
            continue;
        ++rank.counters.admitted;
        rank.counters.queue_wait_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - job->queued_at)
                .count());
        rank.counters.cache_hits += static_cast<std::uint64_t>(job->hit != 0);
        rank.counters.cache_misses += static_cast<std::uint64_t>(job->hit == 0);
        rank.counters.matched_rows += job->hit;
        counters.cache.hits += static_cast<std::uint64_t>(job->hit != 0);
        counters.cache.cached_tokens += job->hit;
        rank.counters.max_active_observed =
            std::max(rank.counters.max_active_observed, rank.active());
    }
}

}
