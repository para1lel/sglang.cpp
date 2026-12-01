#ifndef SGLANG_GENERATION_SCHEDULER_API_H
#define SGLANG_GENERATION_SCHEDULER_API_H

#include "sglang/core/plugin_api.h"

#define SGLANG_GENERATION_SCHEDULER_CAPABILITY "sglang.generation-scheduler"
#define SGLANG_GENERATION_SCHEDULER_VERSION "2.0.0"

#ifndef __cplusplus
typedef struct SglangSchedulerConfigV1 SglangSchedulerConfigV1;
typedef struct SglangSchedulerItemV1 SglangSchedulerItemV1;
typedef struct SglangSchedulerLogprobV1 SglangSchedulerLogprobV1;
typedef struct SglangSchedulerRouteV1 SglangSchedulerRouteV1;
typedef struct SglangSchedulerLogprobsV1 SglangSchedulerLogprobsV1;
typedef struct SglangSchedulerOutputV1 SglangSchedulerOutputV1;
typedef struct SglangSchedulerEventV1 SglangSchedulerEventV1;
typedef struct SglangSchedulerRuntimeV1 SglangSchedulerRuntimeV1;
typedef struct SglangSchedulerMetricsV1 SglangSchedulerMetricsV1;
typedef struct SglangSchedulerDepRankV1 SglangSchedulerDepRankV1;
typedef struct SglangSchedulerDepMetricsV1 SglangSchedulerDepMetricsV1;
typedef struct SglangSchedulerProfileStepV1 SglangSchedulerProfileStepV1;
typedef struct SglangGenerationSchedulerV1 SglangGenerationSchedulerV1;
typedef struct SglangSchedulerRequestV1 SglangSchedulerRequestV1;
typedef struct SglangModelOptionsV1 SglangModelOptionsV1;
typedef struct SglangModelCacheStatsV1 SglangModelCacheStatsV1;
typedef struct SglangModelArV1 SglangModelArV1;
typedef struct SglangModelMediaV1 SglangModelMediaV1;
#endif

struct SglangSchedulerRequestV1;
struct SglangModelOptionsV1;
struct SglangModelCacheStatsV1;
struct SglangModelArV1;
struct SglangModelMediaV1;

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

#define SGLANG_SCHEDULER_DISPATCH INT32_C(0)
#define SGLANG_SCHEDULER_CLAIM_COMPLETION INT32_C(1)
#define SGLANG_SCHEDULER_FINISH INT32_C(2)
#define SGLANG_SCHEDULER_FINISH_ABORT INT32_C(3)
#define SGLANG_SCHEDULER_ABORTED INT32_C(4)
#define SGLANG_SCHEDULER_ABORTED_WAITING INT32_C(5)

struct SglangSchedulerItemV1 {
    const int32_t* tokens;
    size_t token_count;
    const SglangModelOptionsV1* options;
    const SglangModelMediaV1* media;
    size_t expanded_tokens;
    void* control_context;
    int (*control)(void* context, int32_t operation);
    void* text_stop_context;
    int (*text_stop)(void* context, const int32_t* ids, int32_t count, int32_t terminal,
                     size_t* matched);
    const void* model_instance;
};

struct SglangSchedulerRouteV1 {
    int32_t data_parallel_rank;
    SglangStringV1 session_id;
    SglangStringV1 cache_salt;
};

#define SGLANG_SCHEDULER_INDEXED UINT32_C(1)
#define SGLANG_SCHEDULER_STREAM UINT32_C(2)
#define SGLANG_SCHEDULER_BUFFER_DECODE UINT32_C(4)
#define SGLANG_SCHEDULER_ADMISSION_EVENT UINT32_C(8)

#define SGLANG_SCHEDULER_TIMEOUT INT32_C(0)
#define SGLANG_SCHEDULER_ADMITTED INT32_C(1)
#define SGLANG_SCHEDULER_OUTPUT INT32_C(2)
#define SGLANG_SCHEDULER_DONE INT32_C(3)

#define SGLANG_SCHEDULER_OK INT32_C(0)
#define SGLANG_SCHEDULER_ERROR INT32_C(1)
#define SGLANG_SCHEDULER_INVALID INT32_C(2)
#define SGLANG_SCHEDULER_CAPACITY INT32_C(3)
#define SGLANG_SCHEDULER_RETRY INT32_C(4)
#define SGLANG_SCHEDULER_CANCELLED INT32_C(5)
#define SGLANG_SCHEDULER_CONSTRAINT_FAILED INT32_C(6)
#define SGLANG_SCHEDULER_SAMPLING_FAILED INT32_C(7)
#define SGLANG_SCHEDULER_CACHE_UNAVAILABLE INT32_C(8)
#define SGLANG_SCHEDULER_UNAVAILABLE INT32_C(9)

#define SGLANG_SCHEDULER_LENGTH INT32_C(0)
#define SGLANG_SCHEDULER_STOP INT32_C(1)
#define SGLANG_SCHEDULER_DISCONNECTED INT32_C(2)
#define SGLANG_SCHEDULER_CONSTRAINT INT32_C(3)
#define SGLANG_SCHEDULER_ABORTED_REQUEST INT32_C(4)

struct SglangSchedulerLogprobV1 {
    int32_t token_id;
    float value;
};

struct SglangSchedulerLogprobsV1 {
    SglangSchedulerLogprobV1 selected;
    const SglangSchedulerLogprobV1* alternatives;
    size_t alternative_count;
    int32_t present;
};

struct SglangSchedulerOutputV1 {
    size_t index;
    const int32_t* tokens;
    size_t token_count;
    int32_t final;
    int32_t finish_reason;
    size_t cached_prompt_tokens;
    size_t matched_text_stop;
    size_t mtp_drafted_tokens;
    size_t mtp_accepted_tokens;
    size_t mtp_rounds;
    const SglangSchedulerLogprobsV1* generated_logprobs;
    size_t generated_logprob_count;
    const SglangSchedulerLogprobsV1* prompt_logprobs;
    size_t prompt_logprob_count;
    const double* label_logprobs;
    size_t label_logprob_count;
};

struct SglangSchedulerEventV1 {
    int32_t kind;
    int32_t status;
    size_t cached_prompt_tokens;
    const SglangSchedulerOutputV1* output;
    const SglangErrorV1* error;
};

struct SglangSchedulerRuntimeV1 {
    int32_t ready;
    int32_t running_requests;
    uint64_t generation_tokens;
};

struct SglangSchedulerMetricsV1 {
    const SglangModelCacheStatsV1* cache;
    const SglangModelArV1* tp_ar;
    uint64_t prompt_tokens;
    uint64_t generation_tokens;
    uint64_t prefill_requests;
    uint64_t resident_admission_retries;
    uint64_t mailbox_grace_timeouts;
    int32_t admission_waiting_for_capacity;
};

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

struct SglangSchedulerProfileStepV1 {
    uint64_t elapsed_ns;
    int32_t width;
    int32_t prefill_rows;
    int32_t decode_lanes;
    uint32_t graph_slots;
    uint32_t verification_graph_slots;
};

#ifdef __cplusplus
using SglangSchedulerMetricsSinkV1 = int (*)(void*, const SglangSchedulerMetricsV1*);
using SglangSchedulerProfileSinkV1 = int (*)(void*, SglangStringV1,
                                             const SglangSchedulerProfileStepV1*, size_t);
#else
typedef int (*SglangSchedulerMetricsSinkV1)(void*, const SglangSchedulerMetricsV1*);
typedef int (*SglangSchedulerProfileSinkV1)(void*, SglangStringV1,
                                            const SglangSchedulerProfileStepV1*, size_t);
#endif

struct SglangGenerationSchedulerV1 {
    uint32_t struct_size;
    const SglangSchedulerConfigV1* (*config)(void*);
    int (*submit)(void*, int32_t slot, const SglangSchedulerItemV1*, size_t, uint32_t flags,
                  SglangSchedulerRequestV1**, SglangErrorV1*);
    int (*poll)(SglangSchedulerRequestV1*, uint32_t timeout_ms, SglangSchedulerEventV1*,
                SglangErrorV1*);
    void (*cancel)(SglangSchedulerRequestV1*);
    void (*release)(SglangSchedulerRequestV1*);
    void (*notify_abort)(void*);
    int (*runtime_state)(void*, SglangSchedulerRuntimeV1*, SglangErrorV1*);
    int (*failure)(void*, SglangErrorV1*);
    int (*wait_for_generation)(void*, uint64_t since_ns, uint64_t deadline_ns,
                               int (*cancelled)(void*), void*, int*, SglangErrorV1*);
    int (*metrics)(void*, SglangSchedulerMetricsSinkV1, void*, SglangErrorV1*);
    int (*reset_prefix_cache)(void*, int*, SglangErrorV1*);
    int (*start_profile)(void*, SglangStringV1, size_t, int*, SglangErrorV1*);
    int (*stop_profile)(void*, SglangSchedulerProfileSinkV1, void*, int*, SglangErrorV1*);
    int (*quiesce)(void*, SglangErrorV1*);
    int (*submit_routed)(void*, int32_t slot, const SglangSchedulerItemV1*, size_t, uint32_t flags,
                         const SglangSchedulerRouteV1*, SglangSchedulerRequestV1**, SglangErrorV1*);
    int (*dep_metrics)(void*, SglangSchedulerDepMetricsV1*, SglangErrorV1*);
    int (*dep_metrics_with_waves)(void*, SglangSchedulerDepMetricsV1*, uint64_t*, SglangErrorV1*);
};

#endif
