#include "sglang/server/detail/batch_service_state.h"
#include "sglang/runtime/cache/prefix_payload.h"

#ifndef SGLANG_GENERATION_SCHEDULER_PROVIDER
    #include "sglang/runtime/cache/prefix_cache_layout.h"
#endif

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace sglang::server::batch_service_detail {
namespace {

std::vector<std::shared_ptr<decoder::PrefixCacheKeys>>
make_keys(const batch_service_detail::Job& job, int world, std::string_view identity) {
    std::string domain = std::to_string(identity.size()) + ':';
    domain.append(identity).append(job.options.prefix_cache_salt);
    std::vector<std::shared_ptr<decoder::PrefixCacheKeys>> keys;
    keys.reserve(static_cast<std::size_t>(world));
    for (int rank = 0; rank < world; ++rank) {
        if (job.model_cache_keys) {
            keys.push_back(job.model_cache_keys(job.prompt, domain, world, rank));
            continue;
        }
#ifdef SGLANG_GENERATION_SCHEDULER_PROVIDER
        throw std::logic_error("Missing model cache key factory");
#else
        const auto layout = decoder::tp2_prefix_cache_layout(rank);
        keys.push_back(std::make_shared<decoder::PrefixCacheKeys>(job.prompt, domain, &job.media,
                                                                  world == 1 ? nullptr : &layout));
#endif
    }
    return keys;
}
}

std::optional<std::uint64_t> BatchService::State::begin_iteration(BatchSession& batch) {
    std::unique_lock lock(mutex);
    if (const auto reset = reset_pending) {
        lock.unlock();
        std::exception_ptr error;
        try {
            batch.reset_prefix_cache();
        } catch (...) {
            error = std::current_exception();
        }
        const auto stats = batch.prefix_cache_stats();
        lock.lock();
        counters.cache = stats;
        if (reset_pending == reset) {
            if (error)
                reset->set_exception(error);
            else
                reset->set_value();
            reset_pending.reset();
        }
        changed.notify_all();
        return std::nullopt;
    }
    return profile && profile->steps.size() < profile_limit ? profile_epoch : 0;
}

bool BatchService::State::admit(BatchSession& batch, int slot, Job& job) {
    try {
        if (resident_prefix_cache) {
            if (!job.health_check && job.options.prefix_cache_keys.empty()) {
                job.options.prefix_cache_keys =
                    make_keys(job, executor->topology().tp_size, cache_identity);
            }
            job.options.claim_completion = [this, current = &job] {
                const std::scoped_lock lock(mutex);
                if (current->cancelled || closing)
                    return false;
                current->completion_claimed =
                    current->request_id == nullptr || current->request_id->claim_completion();
                return current->completion_claimed;
            };
        }
        if (job.model_constraint || job.model_media) {
            job.cached_tokens =
                batch.admit_model(slot, std::move(job.prompt), job.options,
                                  job.model_constraint.get(), job.model_media.get());
        } else if (job.media.empty()) {
            job.cached_tokens = batch.admit(slot, std::move(job.prompt), job.options);
        } else {
            job.cached_tokens =
                batch.admit_multimodal(slot, std::move(job.prompt), job.options, job.media);
            job.media.clear();
        }
        step_order.admitted(slot);
        const std::scoped_lock lock(mutex);
        job.admission_retry_at = {};
        job.admitted = true;
        changed.notify_all();
        return true;
    } catch (...) {
        if (!batch.available())
            throw;
        const auto error = std::current_exception();
        if (defer_capacity_retry(job, error))
            return false;
        const std::scoped_lock lock(mutex);
        job.admission_retry_at = {};
        if (job.request_id == nullptr || job.request_id->finish()) {
            job.error = error;
        } else {
            job.request_id->finish_abort();
            job.finish = DecoderFinishReason::aborted;
        }
        jobs[slot].reset();
        changed.notify_all();
        return false;
    }
}

bool BatchService::State::defer_capacity_retry(Job& job, std::exception_ptr error) {
    if (!resident_prefix_cache)
        return false;
    try {
        std::rethrow_exception(std::move(error));
    } catch (const DecoderCapacityError& capacity) {
        if (!capacity.retryable())
            return false;
    } catch (...) {
        return false;
    }
    const std::scoped_lock lock(mutex);
    const bool active = std::any_of(jobs.begin(), jobs.end(), [](const auto& current) {
        return current != nullptr && current->admitted;
    });
    if (!active && job.admission_retry_at != Clock::time_point{}) {
        return false;
    }
    job.admission_retry_at = Clock::now() + disconnect_poll;
    ++counters.resident_admission_retries;
    return true;
}
}
