#include "sglang/generation_scheduler/detail/dep_state.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

namespace sglang::server {
namespace {

int token_count(const DecoderBatchStep& output) {
    return static_cast<int>(output.token.has_value()) + output.extra_token_count;
}

void append_output(std::vector<int>& history, const DecoderBatchStep& output) {
    if (!output.token)
        return;
    history.push_back(*output.token);
    history.insert(history.end(), output.extra_tokens.begin(),
                   output.extra_tokens.begin() + output.extra_token_count);
}

bool has_output(const DepStep& step) {
    return step.output.token || step.output.prompt_logprobs || step.output.label_logprobs;
}

int elapsed_rows(const SglangModelDepLanePlanV1& lane, const DepStep& result) {
    return lane.phase == SGLANG_MODEL_DEP_PREFILL ? lane.end - lane.begin : 1 + result.draft_rows;
}

}

DepWave::DepWave() {
    for (int rank = 0; rank < SGLANG_MODEL_DEP_RANKS; ++rank)
        plans[rank] = {rank, lanes[rank].data(), 0};
}

void DepWave::append(int rank, const DepService::Job& job, int phase, int end) {
    const auto& pages = job.lease.pages;
    lanes[rank][plans[rank].lane_count++] = {
        job.lane, phase, job.position, end, job.hit, job.replay_begin, pages.data(), pages.size(),
    };
    ++width;
    rows[rank] += end - job.position;
    if (phase == SGLANG_MODEL_DEP_PREFILL)
        prefill_rows += end - job.position;
    else
        ++decode_lanes;
}

bool DepWave::empty() const {
    return width == 0;
}

std::optional<DecoderFinishReason> dep_step_finish(const DepStep& step) {
    return step.overflow.finish_reason ? step.overflow.finish_reason : step.output.finish_reason;
}

bool DepService::State::retire_blocked(DepModel& model, DepRank& rank) {
    Job* youngest = nullptr;
    for (const auto& job : rank.lanes) {
        if (!job)
            continue;
        if (!job->growth_blocked)
            return false;
        if (youngest == nullptr || youngest->sequence < job->sequence)
            youngest = job.get();
    }
    if (youngest == nullptr)
        return false;
    if (youngest->input.request_id != nullptr)
        youngest->input.request_id->finish();
    youngest->error = std::make_exception_ptr(
        DecoderCapacityError("DEP rank cannot grow its active page leases", true));
    ++rank.counters.capacity_rejections;
    retire(model, rank, *youngest);
    return true;
}

void DepService::State::plan_rank(DepModel& model, int rank_id, DepWave& wave) {
    auto& rank = ranks[rank_id];
    plan_ready(rank_id, wave);
    while (wave.plans[rank_id].lane_count == 0 && retire_blocked(model, rank))
        plan_ready(rank_id, wave);
    rank.next_lane = (rank.next_lane + 1) % options.dep.max_lanes;
}

void DepService::State::plan_ready(int rank_id, DepWave& wave) {
    auto& rank = ranks[rank_id];
    const int count = options.dep.max_lanes;
    const int budget = options.dep.max_target_rows;
    for (const auto& job : rank.lanes) {
        if (job)
            job->growth_blocked = false;
    }
    for (int i = 0; i < count && wave.rows[rank_id] < budget; ++i) {
        const auto& job = rank.lanes[(rank.next_lane + i) % count];
        if (!job || job->output_full() || job->position < job->prompt_end)
            continue;
        const int end = job->position + 1;
        if (!rank.cache.reserve(job->lease, dep_pages_for(end))) {
            job->growth_blocked = true;
            continue;
        }
        wave.append(rank_id, *job, SGLANG_MODEL_DEP_DECODE, end);
    }
    const auto& plan = wave.plans[rank_id];
    for (std::size_t i = 0; i < plan.lane_count; ++i) {
        auto& lane = wave.lanes[rank_id][i];
        auto& job = *rank.lanes[lane.lane];
        const int draft = options.dep.mtp_steps;
        const int end = lane.end + draft;
        if (draft == 0 || job.input.options.max_new_tokens - job.emitted <= draft ||
            end > dep_context_limit || wave.rows[rank_id] + draft > budget ||
            !rank.cache.reserve(job.lease, dep_pages_for(end)))
            continue;
        lane.end = end;
        lane.pages = job.lease.pages.data();
        lane.page_count = job.lease.pages.size();
        wave.rows[rank_id] += draft;
    }
    if (wave.rows[rank_id] == budget)
        return;
    std::array<const Job*, decoder_batch_max_lanes> prefills{};
    auto* end = prefills.begin();
    for (const auto& job : rank.lanes) {
        if (job && !job->output_full() && job->position < job->prompt_end)
            *end++ = job.get();
    }
    std::sort(prefills.begin(), end,
              [](const Job* left, const Job* right) { return left->sequence < right->sequence; });
    for (const auto* next = prefills.cbegin(); next != end && wave.rows[rank_id] < budget; ++next) {
        const auto& job = **next;
        const int stop = std::min(job.prompt_end, job.position + budget - wave.rows[rank_id]);
        wave.append(rank_id, job, SGLANG_MODEL_DEP_PREFILL, stop);
    }
}

void DepService::State::account_rows(const Job& job, const SglangModelDepLanePlanV1& lane,
                                     const DepStep& result) {
    auto& metrics = ranks[job.rank].counters;
    if (lane.phase == SGLANG_MODEL_DEP_PREFILL && !job.health_check) {
        const int replay = std::max(0, std::min(lane.end, lane.prefix_hit) - lane.begin);
        const int rows = lane.end - lane.begin;
        metrics.replay_rows += replay;
        metrics.fresh_rows += rows - replay;
        counters.prompt_tokens += rows;
        counters.cache.prefill_tokens += rows;
        counters.prefill_requests += static_cast<std::uint64_t>(lane.end == job.prompt_end);
    }
    metrics.verify_rows += result.output.mtp_verified_rows;
    metrics.draft_rows += result.draft_rows;
    metrics.accepted_draft_rows += result.output.mtp_accepted_tokens;
}

void DepService::State::commit(DepModel& model, int rank_id, const SglangModelDepLanePlanV1& lane,
                               DepStep& result) {
    auto& rank = ranks[rank_id];
    const auto job = rank.lanes[lane.lane];
    if (result.committed_end < lane.begin || result.committed_end > lane.end ||
        result.draft_rows < 0 || result.draft_rows >= lane.end - lane.begin + 1 ||
        (lane.phase == SGLANG_MODEL_DEP_DECODE && result.draft_rows + 1 > lane.end - lane.begin))
        throw std::runtime_error("Invalid model DEP wave result");
    account_rows(*job, lane, result);
    if (job->cancelled || job->aborted())
        return;
    const auto finish = dep_step_finish(result);
    const int emitted = token_count(result.output) + token_count(result.overflow);
    auto& input = job->input;
    if (result.output.sampling_failed || result.output.constraint_failed) {
        if (result.output.sampling_failed)
            job->error = std::make_exception_ptr(DecoderSamplingError{});
        else
            job->error = std::make_exception_ptr(DecoderConstraintError{});
        if (input.request_id != nullptr)
            input.request_id->finish();
        retire(model, rank, *job);
        return;
    }
    if (result.committed_end == lane.begin && !finish)
        throw std::runtime_error("Model DEP wave made no progress");
    job->position = result.committed_end;
    job->emitted += emitted;
    if (job->rooted_media) {
        rank.publish_media(*job);
    } else if (options.config.prefix_cache_enabled != 0 &&
               input.options.publish_prefix_checkpoints && !job->health_check) {
        append_output(job->output_history, result.output);
        append_output(job->output_history, result.overflow);
        const int end = std::min(job->position, job->prompt_end + job->emitted);
        rank.cache.publish(job->lease, input.prompt, job->output_history,
                           input.options.prefix_cache_salt, end, job->media_spans);
    }
    if (emitted != 0) {
        last_generation = Clock::now();
        if (!job->health_check)
            counters.generation_tokens += emitted;
    }
    if (has_output(result))
        job->push_pending(std::move(result));
    if (finish) {
        if (input.request_id != nullptr)
            input.request_id->finish();
        job->finish = finish;
        retire(model, rank, *job);
    } else if (lane.phase == SGLANG_MODEL_DEP_DECODE) {
        rank.cache.trim(job->lease, dep_pages_for(job->position + 1));
    }
}

void DepService::State::run_wave(std::unique_lock<std::mutex>& lock, DepModel& model, DepWave& wave,
                                 DepSteps& results) {
    const auto begin = Clock::now();
    const auto take_profile = profile_epoch;
    lock.unlock();
    model.advance(waves + 1, wave.plans, results);
    lock.lock();
    const auto elapsed = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
    ++waves;
    if (profile && profile_epoch == take_profile && profile->steps.size() < profile_limit)
        profile->steps.push_back({elapsed, wave.width, wave.prefill_rows, wave.decode_lanes});
    const bool trace = options.config.trace_batches != 0;
    for (const auto& plan : wave.plans) {
        auto& metrics = ranks[plan.rank].counters;
        const auto accepted_before = trace ? metrics.accepted_draft_rows : 0;
        if (plan.lane_count == 0) {
            ++metrics.dummy_waves;
            metrics.dummy_wave_ns += elapsed;
        }
        int rows = 0;
        for (const auto& lane : std::span(plan.lanes, plan.lane_count)) {
            auto& result = results[plan.rank][lane.lane];
            commit(model, plan.rank, lane, result);
            rows += elapsed_rows(lane, result);
        }
        metrics.max_target_rows_observed = std::max(metrics.max_target_rows_observed, rows);
        if (trace) {
            std::cerr << ("verification result wave=" + std::to_string(waves) +
                          " rank=" + std::to_string(plan.rank) + " accepted_draft_tokens=" +
                          std::to_string(metrics.accepted_draft_rows - accepted_before) + '\n');
        }
    }
    if (std::ranges::all_of(wave.rows, [](int rows) { return rows > 0; }))
        ++all_ranks_active_waves;
    changed.notify_all();
}

}
