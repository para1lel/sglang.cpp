#ifndef SGLANG_MODEL_BATCH_API_H
#define SGLANG_MODEL_BATCH_API_H

#include "sglang/model_api.h"

#define SGLANG_MODEL_BATCH_CAPABILITY "sglang.model.batch"
#define SGLANG_MODEL_BATCH_VERSION "1.0.0"

#ifdef __cplusplus
using SglangModelFinishV1 = int32_t;
#else
typedef struct SglangModelBatchSessionV1 SglangModelBatchSessionV1;
typedef struct SglangCacheKeysV1 SglangCacheKeysV1;
typedef struct SglangLmCacheV1 SglangLmCacheV1;
typedef struct SglangCacheTransferV1 SglangCacheTransferV1;
typedef struct SglangCacheReadV1 SglangCacheReadV1;
typedef struct SglangModelLogprobV1 SglangModelLogprobV1;
typedef struct SglangModelTokenLogprobsV1 SglangModelTokenLogprobsV1;
typedef struct SglangModelLogitBiasV1 SglangModelLogitBiasV1;
typedef struct SglangModelOptionsV1 SglangModelOptionsV1;
typedef struct SglangModelPrefixResultV1 SglangModelPrefixResultV1;
typedef struct SglangModelPrefixCompletionV1 SglangModelPrefixCompletionV1;
typedef struct SglangModelRequestV1 SglangModelRequestV1;
typedef struct SglangModelBatchOptionsV1 SglangModelBatchOptionsV1;
typedef struct SglangModelPrefixUpdateV1 SglangModelPrefixUpdateV1;
typedef struct SglangModelStepV1 SglangModelStepV1;
typedef struct SglangModelStepStatsV1 SglangModelStepStatsV1;
typedef struct SglangModelCacheStatsV1 SglangModelCacheStatsV1;
typedef struct SglangModelDeviceV1 SglangModelDeviceV1;
typedef struct SglangModelBackendV1 SglangModelBackendV1;
typedef struct SglangModelArRankV1 SglangModelArRankV1;
typedef struct SglangModelArWidthV1 SglangModelArWidthV1;
typedef struct SglangModelArV1 SglangModelArV1;
typedef struct SglangModelBatchV1 SglangModelBatchV1;
typedef int32_t SglangModelFinishV1;
#endif

struct SglangModelBatchSessionV1;
struct SglangCacheKeysV1;
struct SglangLmCacheV1;
struct SglangCacheTransferV1;
struct SglangCacheReadV1;

#define SGLANG_MODEL_FINISH_NONE INT32_C(0)
#define SGLANG_MODEL_FINISH_LENGTH INT32_C(1)
#define SGLANG_MODEL_FINISH_STOP INT32_C(2)
#define SGLANG_MODEL_FINISH_CANCELLED INT32_C(3)
#define SGLANG_MODEL_FINISH_CONSTRAINT INT32_C(4)
#define SGLANG_MODEL_FINISH_ABORTED INT32_C(5)

struct SglangModelLogprobV1 {
    int32_t token_id;
    float value;
};

struct SglangModelTokenLogprobsV1 {
    SglangModelLogprobV1 selected;
    const SglangModelLogprobV1* alternatives;
    size_t alternative_count;
};

struct SglangModelLogitBiasV1 {
    int32_t token_id;
    float bias;
};

struct SglangModelOptionsV1 {
    int32_t max_new_tokens;
    int32_t stop_token_id;
    int32_t top_logits;
    int32_t mtp_steps;
    SglangModelTokensV1 additional_stop_token_ids;
    int32_t eager;
    double temperature;
    double top_p;
    int64_t top_k;
    int64_t seed;
    int32_t has_seed;
    const SglangModelConstraintV1* constraint;
    SglangStringV1 prefix_cache_salt;
    double min_p;
    int32_t max_num_batched_tokens;
    int32_t incremental_kv;
    int32_t generated_top_logprobs;
    const SglangModelLogitBiasV1* logit_bias;
    size_t logit_bias_count;
    double frequency_penalty;
    double presence_penalty;
    double repetition_penalty;
    int32_t min_new_tokens;
    int32_t ignore_eos;
    int32_t score_prompt;
    int32_t prompt_logprob_start;
    SglangModelTokensV1 label_token_ids;
    int32_t publish_prefix_checkpoints;
};

#ifdef __cplusplus
inline constexpr uint32_t SGLANG_MODEL_PREFIX_RETENTION_TAG = 0x43200000;
inline constexpr uint32_t SGLANG_MODEL_PREFIX_RETENTION_MASK = 0x0007ffff;
#endif

struct SglangModelPrefixResultV1 {
    int32_t ready;
    int32_t restored;
    int32_t attention_only;
};

struct SglangModelPrefixCompletionV1 {
    void* context;
    int (*poll)(const void*, SglangModelPrefixResultV1*, SglangErrorV1*);
    void (*release)(void*);
};

struct SglangModelRequestV1 {
    SglangModelTokensV1 prompt;
    SglangModelOptionsV1 options;
    const SglangModelMediaV1* media;
    const void* callback_context;
    int32_t (*text_stop)(const void*, SglangModelTokensV1, int32_t);
    int32_t (*claim_completion)(const void*);
    const SglangCacheReadV1* prefix_read;
    const SglangCacheKeysV1* const* cache_keys;
    size_t cache_key_count;
    const SglangLmCacheV1* cache_group;
    int (*restore_prefix)(const void*, const SglangCacheTransferV1*, SglangModelPrefixCompletionV1*,
                          SglangErrorV1*);
    const void* model_instance;
};

struct SglangModelBatchOptionsV1 {
    int32_t cuda_graphs;
    int32_t max_lanes;
    int32_t max_num_batched_tokens;
    int32_t tp_verification_graphs;
    int32_t resident_prefix_cache;
    int32_t prefix_gqa_pages;
    int32_t prefix_gdn_slots;
};

struct SglangModelPrefixUpdateV1 {
    int32_t pending;
    int32_t restored;
};

struct SglangModelStepV1 {
    int32_t token;
    int32_t finish_reason;
    int32_t decode;
    int32_t mtp_drafted_tokens;
    int32_t mtp_accepted_tokens;
    int32_t mtp_replayed_rows;
    int32_t mtp_boundary;
    SglangModelTokensV1 extra_tokens;
    int32_t sampling_failed;
    int32_t constraint_failed;
    int32_t mtp_verified_rows;
    const SglangModelTokenLogprobsV1* generated_logprobs;
    const SglangModelTokenLogprobsV1* const* extra_generated_logprobs;
    const SglangModelTokenLogprobsV1* const* prompt_logprobs;
    size_t prompt_logprob_count;
    const double* label_logprobs;
    size_t label_logprob_count;
    int32_t prefix_pending;
};

#ifdef __cplusplus
using SglangModelStepSinkV1 = int (*)(void*, int32_t, const SglangModelStepV1*);
#else
typedef int (*SglangModelStepSinkV1)(void*, int32_t, const SglangModelStepV1*);
#endif

struct SglangModelStepStatsV1 {
    int32_t* prefill_rows;
    size_t prefill_row_capacity;
    size_t prefill_workspace_bytes;
    uint32_t graph_slots;
    size_t peak_request_bytes;
    int32_t verification_lanes;
    int32_t verification_rows;
    size_t sampling_workspace_bytes;
    size_t constraint_workspace_bytes;
    int32_t target_rows;
    uint32_t verification_graph_slots;
    int32_t layerwise_prefill_groups;
    int32_t layerwise_prefill_rows;
};

struct SglangModelCacheStatsV1 {
    size_t device_bytes;
    int32_t entries;
    int32_t pages;
    uint64_t hits;
    uint64_t cached_tokens;
    uint64_t prefill_tokens;
    uint64_t stores;
    uint64_t evictions;
    size_t draft_device_bytes;
    uint64_t draft_cached_rows;
    uint64_t draft_prefill_rows;
    uint64_t draft_misses;
    uint64_t gqa_restored_tokens;
    uint64_t gqa_read_only_tokens;
    uint64_t gqa_computed_tokens;
    uint64_t gqa_matched_tokens;
    uint64_t gdn_matched_tokens;
    uint64_t prefill_checkpoints_planned;
    uint64_t prefill_checkpoints_resident;
    uint64_t prefill_checkpoints_published;
    uint64_t prefill_checkpoints_declined;
    size_t pending_release_bytes;
    size_t failed_release_bytes;
    int32_t gqa_page_capacity;
    int32_t gdn_slot_capacity;
    int32_t draft_pages;
    int32_t pending_backups;
    uint64_t gqa_resident_hits;
    uint64_t gqa_resident_tokens;
    uint64_t gdn_resident_hits;
    uint64_t gdn_resident_tokens;
    uint64_t backups_started;
    uint64_t backups_completed;
    uint64_t backups_failed;
    uint64_t backed_evictions;
    uint64_t unbacked_evictions;
};

struct SglangModelDeviceV1 {
    int32_t ordinal;
    uint8_t uuid[16];
    size_t capacity_bytes;
    size_t budget_bytes;
    size_t cache_bytes;
    size_t available_bytes;
    size_t cache_available_bytes;
};

struct SglangModelBackendV1 {
    int32_t device;
    int32_t tp_size;
    int32_t dp_size;
    int32_t pp_size;
    double gpu_memory_utilization;
    int32_t has_int8_draft_head;
    int32_t has_certified_vocab;
    int32_t tensor_core_prefill;
    int32_t grouped_target_attention;
    int32_t paired_prefill;
    int32_t paired_prefill_threshold;
    int32_t draft_online_attention;
    int32_t draft_wmma_seed_fc;
    int32_t draft_seed_min_prompt_tokens;
    int32_t draft_seed_min_rows;
    int32_t draft_seed_max_rows;
    uint64_t startup_monotonic_ns;
};

struct SglangModelArRankV1 {
    uint64_t ar_calls_total;
    uint64_t ar_mnnvl_oneshot_total;
    uint64_t ar_mnnvl_twoshot_total;
    uint64_t ar_nccl_total;
    uint64_t ar_fallback_disabled_total;
    uint64_t ar_fallback_setup_unavailable_total;
    uint64_t ar_fallback_oversize_total;
    uint64_t ar_fallback_capture_mismatch_total;
    uint64_t ar_fallback_unaligned_total;
    uint64_t ar_fallback_after_error_total;
    uint64_t ar_vendor_failed_total;
    uint64_t ar_bytes_payload_total;
    uint64_t ar_bytes_aggregated_total;
};

struct SglangModelArWidthV1 {
    uint64_t width;
    const uint64_t* mnnvl_calls_total;
    const uint64_t* nccl_calls_total;
    const uint64_t* bytes_payload_total;
    size_t rank_count;
};

struct SglangModelArV1 {
    int32_t mnnvl_built;
    int32_t mnnvl_active;
    const SglangModelArRankV1* ranks;
    size_t rank_count;
    const SglangModelArWidthV1* widths;
    size_t width_count;
};

#ifdef __cplusplus
using SglangModelArSinkV1 = int (*)(void*, const SglangModelArV1*);
#else
typedef int (*SglangModelArSinkV1)(void*, const SglangModelArV1*);
#endif

struct SglangModelBatchV1 {
    uint32_t struct_size;
    int (*backend)(void*, SglangModelBackendV1*, SglangErrorV1*);
    int (*cache_keys)(void*, SglangModelTokensV1, SglangStringV1, const SglangModelMediaV1*,
                      const void*, int32_t, int32_t, const SglangCacheKeysV1**, SglangErrorV1*);
    int (*device)(void*, int32_t, SglangModelDeviceV1*, SglangErrorV1*);
    int (*cache_identity)(void*, SglangModelByteSinkV1, void*, SglangErrorV1*);
    int (*ar_counters)(void*, SglangModelArSinkV1, void*, SglangErrorV1*);
    int (*session_create)(void*, const SglangModelBatchOptionsV1*, SglangModelBatchSessionV1**,
                          SglangErrorV1*);
    void (*session_release)(SglangModelBatchSessionV1*);
    int (*admit)(SglangModelBatchSessionV1*, int32_t, const SglangModelRequestV1*, int32_t*,
                 SglangErrorV1*);
    int (*cancel)(SglangModelBatchSessionV1*, int32_t, SglangErrorV1*);
    int (*poll_prefix)(SglangModelBatchSessionV1*, int32_t, SglangModelPrefixUpdateV1*,
                       SglangErrorV1*);
    int (*prefix_restore_waiting)(const SglangModelBatchSessionV1*, int32_t);
    int (*advance)(SglangModelBatchSessionV1*, uint64_t, const int32_t*, size_t,
                   SglangModelStepSinkV1, void*, SglangModelStepStatsV1*, SglangErrorV1*);
    int (*request_device_allocation_bytes)(const SglangModelBatchSessionV1*, size_t*,
                                           SglangErrorV1*);
    int (*release_retired_allocations)(SglangModelBatchSessionV1*, SglangErrorV1*);
    int (*prefix_cache_stats)(const SglangModelBatchSessionV1*, SglangModelCacheStatsV1*,
                              SglangErrorV1*);
    int (*prefix_backup_pending)(const SglangModelBatchSessionV1*);
    int (*reset_prefix_cache)(SglangModelBatchSessionV1*, SglangErrorV1*);
    int (*available)(const SglangModelBatchSessionV1*);
    const void* (*instance_identity)(const void*);
};

#endif
