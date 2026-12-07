#ifndef SGLANG_GENERATION_SCHEDULER_API_H
#define SGLANG_GENERATION_SCHEDULER_API_H
#include "sglang/core/plugin_api.h"
#define SGLANG_GENERATION_SCHEDULER_CAPABILITY "sglang.generation-scheduler"
#define SGLANG_GENERATION_SCHEDULER_VERSION "2.0.0"
#ifndef __cplusplus
typedef struct SglangSchedulerConfigV1 SglangSchedulerConfigV1;
typedef struct SglangSchedulerDepRankV1 SglangSchedulerDepRankV1;
typedef struct SglangSchedulerDepMetricsV1 SglangSchedulerDepMetricsV1;
typedef struct SglangSchedulerRunCbV1 SglangSchedulerRunCbV1;
typedef struct SglangGenerationSchedulerV1 SglangGenerationSchedulerV1;
#else
namespace sglang {
struct DecoderResult;
}
namespace sglang::server {
struct BatchMetrics;
struct BatchProfile;
struct BatchPrompt;
struct BatchRuntimeState;
}
#endif
struct SglangSchedulerConfigV1 {
    int32_t max_active;
    int32_t max_num_batched_tokens;
    int32_t mtp_steps;
    int32_t trace_batches;
    int32_t eager;
    int32_t prefix_gqa_pages;
    int32_t prefix_gdn_slots;
    int32_t prefix_cache_enabled;
    int32_t dp_size;
    int32_t tp_size;
    int32_t pp_size;
};
#define SGLANG_SCHEDULER_OK INT32_C(0)
#define SGLANG_SCHEDULER_ERROR INT32_C(1)
#define SGLANG_SCHEDULER_INVALID INT32_C(2)
#define SGLANG_SCHEDULER_CAPACITY INT32_C(3)
#define SGLANG_SCHEDULER_RETRY INT32_C(4)
#define SGLANG_SCHEDULER_CONSTRAINT_FAILED INT32_C(6)
#define SGLANG_SCHEDULER_SAMPLING_FAILED INT32_C(7)
#define SGLANG_SCHEDULER_CACHE_UNAVAILABLE INT32_C(8)
struct SglangSchedulerDepRankV1 {
    uint64_t routed;
    uint64_t admitted;
    uint64_t queue_wait_ns;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t matched_rows;
    uint64_t replay_rows;
    uint64_t fresh_rows;
    uint64_t verify_rows;
    uint64_t draft_rows;
    uint64_t accepted_draft_rows;
    uint64_t evictions;
    uint64_t dummy_waves;
    uint64_t dummy_wave_ns;
    uint64_t cancelled_waiters;
    uint64_t cancelled_active;
    uint64_t queue_rejections;
    uint64_t capacity_rejections;
    int32_t active;
    int32_t waiting;
    int32_t resident_pages;
    int32_t pinned_pages;
    int32_t max_active_observed;
    int32_t max_target_rows_observed;
};
struct SglangSchedulerDepMetricsV1 {
    int32_t rank_count;
    int32_t max_active_per_rank;
    int32_t max_target_rows_per_rank;
    int32_t rewind_rows;
    int32_t page_tokens;
    int32_t page_bytes;
    int32_t page_capacity_per_rank;
    int32_t max_waiting_per_rank;
    uint64_t cache_epoch;
    uint64_t waves;
    SglangSchedulerDepRankV1 ranks[4];
};
#ifdef __cplusplus
struct SglangSchedulerRunCbV1 {
    void* ctx;
    int (*is_cancelled)(void*) noexcept;
    int (*on_admitted)(void*, size_t) noexcept;
    int (*on_output)(void*, size_t, const sglang::DecoderResult*, int) noexcept;
    int buffer_decode;
    int per_token;
    int indexed;
};
struct SglangGenerationSchedulerV1 {
    uint32_t struct_size;
    const SglangSchedulerConfigV1* (*config)(void*);
    int (*generate)(void*, int32_t slot, const void* model_instance,
                    const sglang::server::BatchPrompt* prompts, size_t count,
                    const SglangSchedulerRunCbV1* callbacks, int* completed, SglangErrorV1* error);
    void (*notify_abort)(void*);
    int (*runtime_state)(void*, sglang::server::BatchRuntimeState*, SglangErrorV1*);
    int (*failure)(void*, SglangErrorV1*);
    int (*wait_for_generation)(void*, uint64_t since_ns, uint64_t deadline_ns,
                               int (*cancelled)(void*), void*, int*, SglangErrorV1*);
    int (*metrics)(void*, sglang::server::BatchMetrics*, SglangErrorV1*);
    int (*reset_prefix_cache)(void*, int*, SglangErrorV1*);
    int (*start_profile)(void*, SglangStringV1, size_t, int*, SglangErrorV1*);
    int (*stop_profile)(void*, sglang::server::BatchProfile*, int*, SglangErrorV1*);
    int (*quiesce)(void*, SglangErrorV1*);
};
#endif
#endif
