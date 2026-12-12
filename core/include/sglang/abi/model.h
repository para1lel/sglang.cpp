#ifndef SGLANG_ABI_MODEL_H
#define SGLANG_ABI_MODEL_H
#include "sglang/abi/tokenizer.h"
#define SGLANG_MODEL_CAPABILITY_V2 "sglang.model"
#define SGLANG_MODEL_VERSION_V2 "2.0.0"
#define SGLANG_MODEL_KIND_STANDARD INT32_C(0)
#define SGLANG_MODEL_KIND_DEP4 INT32_C(1)
#define SGLANG_MODEL_FEAT_IMAGE UINT64_C(1)
#define SGLANG_MODEL_FEAT_AUDIO UINT64_C(2)
#define SGLANG_MODEL_FEAT_INLINE_SYSTEM UINT64_C(4)
#define SGLANG_MODEL_FEAT_MODEL_SAMPLING UINT64_C(8)
#define SGLANG_MODEL_FEAT_REASONING UINT64_C(16)
#define SGLANG_MODEL_FEAT_TOOL_CALLS UINT64_C(32)
#define SGLANG_MODEL_FEAT_TEXT_CHAT_REASONING UINT64_C(64)
#define SGLANG_MODEL_FEAT_DECODE_GRAPHS UINT64_C(128)
#define SGLANG_MODEL_V2_OK INT32_C(0)
#define SGLANG_MODEL_V2_ERROR INT32_C(1)
#define SGLANG_MODEL_V2_INVALID INT32_C(2)
#define SGLANG_MODEL_V2_CAPACITY INT32_C(3)
#define SGLANG_MODEL_V2_RETRY INT32_C(4)
#define SGLANG_MODEL_V2_CANCELLED INT32_C(5)
#define SGLANG_MODEL_V2_CONSTRAINT_FAILED INT32_C(6)
#define SGLANG_MODEL_V2_SAMPLING_FAILED INT32_C(7)
#define SGLANG_MODEL_V2_LENGTH INT32_C(8)
#define SGLANG_MODEL_TOOLS_NONE_V2 INT32_C(0)
#define SGLANG_MODEL_TOOLS_AUTO_V2 INT32_C(1)
#define SGLANG_MODEL_TOOLS_REQUIRED_V2 INT32_C(2)
#define SGLANG_MODEL_TOOLS_NAMED_V2 INT32_C(3)
#define SGLANG_MODEL_CHAT_TEMPLATE_V2 INT32_C(0)
#define SGLANG_MODEL_CHAT_HTTP_V2 INT32_C(1)
#define SGLANG_MODEL_CHAT_OPENAI_V2 INT32_C(2)
#define SGLANG_MODEL_CHAT_OPENAI_RAW_V2 INT32_C(3)
#define SGLANG_MODEL_CHAT_FLAG_NONE UINT32_C(0)
#define SGLANG_MODEL_CHAT_FLAG_HAS_MEDIA UINT32_C(1)
#define SGLANG_MODEL_CHAT_FLAG_HAS_CONSTRAINT UINT32_C(2)
#define SGLANG_MODEL_CHAT_FLAG_MODEL_EOS_STOPS UINT32_C(4)
#define SGLANG_MODEL_CHAT_FLAG_HAS_TEXT_STOPS UINT32_C(8)
#define SGLANG_MODEL_CHAT_FLAG_WITH_RETENTION UINT32_C(16)
#define SGLANG_MODEL_CHAT_FLAG_WITH_LITERALS UINT32_C(32)
#define SGLANG_MODEL_CHAT_FLAG_HAS_TOOLS UINT32_C(64)
#define SGLANG_MODEL_ADVANCE_NONE UINT32_C(0)
#define SGLANG_MODEL_ADVANCE_COLLECT_STATS UINT32_C(1)
#define SGLANG_MODEL_CHANNEL_TEXT INT32_C(0)
#define SGLANG_MODEL_CHANNEL_REASONING INT32_C(1)
#define SGLANG_MODEL_CHANNEL_CONTENT INT32_C(2)
#define SGLANG_MODEL_CHANNEL_TOOLS INT32_C(3)
#define SGLANG_MODEL_CHANNEL_EVENT INT32_C(4)
#define SGLANG_MODEL_REQ_FLAG_NONE UINT32_C(0)
#define SGLANG_MODEL_REQ_FLAG_EAGER UINT32_C(1)
#define SGLANG_MODEL_REQ_FLAG_HAS_SEED UINT32_C(2)
#define SGLANG_MODEL_REQ_FLAG_INCREMENTAL_KV UINT32_C(4)
#define SGLANG_MODEL_REQ_FLAG_IGNORE_EOS UINT32_C(8)
#define SGLANG_MODEL_REQ_FLAG_SCORE_PROMPT UINT32_C(16)
#define SGLANG_MODEL_REQ_FLAG_PUBLISH_PREFIX_CKPT UINT32_C(32)
#define SGLANG_MODEL_FINISH_NONE_V2 INT32_C(0)
#define SGLANG_MODEL_FINISH_LENGTH_V2 INT32_C(1)
#define SGLANG_MODEL_FINISH_STOP_V2 INT32_C(2)
#define SGLANG_MODEL_FINISH_CANCELLED_V2 INT32_C(3)
#define SGLANG_MODEL_FINISH_CONSTRAINT_V2 INT32_C(4)
#define SGLANG_MODEL_FINISH_ABORTED_V2 INT32_C(5)
#define SGLANG_MODEL_DEP_PHASE_PREFILL INT32_C(0)
#define SGLANG_MODEL_DEP_PHASE_DECODE INT32_C(1)
#define SGLANG_MODEL_CHAT_OP_NORMALIZE INT32_C(0)
#define SGLANG_MODEL_CHAT_OP_IS_TEMPLATE_OPTION INT32_C(1)
#define SGLANG_MODEL_CHAT_OP_SELECT_TOOLS INT32_C(2)
#define SGLANG_MODEL_CHAT_OP_RENDER INT32_C(3)
#define SGLANG_MODEL_CHAT_OP_PREPARE_OUTPUT INT32_C(4)
#define SGLANG_MODEL_CHAT_OP_SEPARATE_REASONING INT32_C(5)
#define SGLANG_MODEL_CHAT_OP_PARSE_TOOL_CALLS INT32_C(6)
#define SGLANG_MODEL_CHAT_OP_COMPILE_CONSTRAINT INT32_C(7)
#define SGLANG_MODEL_PARSER_PUSH (-INT32_C(1))
#define SGLANG_MODEL_PARSER_FINISH_STOP INT32_C(0)
#define SGLANG_MODEL_PARSER_FINISH_LENGTH INT32_C(1)
#define SGLANG_MODEL_PARSER_FINISH_CANCEL INT32_C(2)
#define SGLANG_MODEL_EVENT_CONTENT INT32_C(0)
#define SGLANG_MODEL_EVENT_REASONING INT32_C(1)
#define SGLANG_MODEL_EVENT_TOOL_CALL INT32_C(2)
#define SGLANG_MODEL_MEDIA_OP_PREPARE_RGB INT32_C(0)
#define SGLANG_MODEL_MEDIA_OP_EXPAND INT32_C(1)
#define SGLANG_MODEL_MEDIA_OP_DEP_SPANS INT32_C(2)
#define SGLANG_MODEL_SESS_OP_RESET_PREFIX_CACHE INT32_C(0)
#define SGLANG_MODEL_SESS_OP_RELEASE_RETIRED INT32_C(1)
#define SGLANG_MODEL_SESS_OP_DEVICE_BYTES INT32_C(2)
#define SGLANG_MODEL_SESS_OP_AVAILABLE INT32_C(3)
#define SGLANG_MODEL_DEP_CAPTURES_V2 INT32_C(2)
#define SGLANG_MODEL_DEP_RANKS_V2 INT32_C(4)
#define SGLANG_MODEL_DEP_PAGE_TOKENS_V2 INT32_C(256)
#define SGLANG_MODEL_DEP_PAGE_BYTES_V2 INT32_C(227840)
#define SGLANG_MODEL_DEP_MAX_PAGES_V2 INT32_C(1048576)
#define SGLANG_MODEL_DEP_MEDIA_ROOTS_V2 INT32_C(32)
struct SglangModelParserV2;
struct SglangModelMediaV2;
struct SglangModelSessionV2;
#ifndef __cplusplus
typedef struct SglangModelParserV2 SglangModelParserV2;
typedef struct SglangModelMediaV2 SglangModelMediaV2;
typedef struct SglangModelSessionV2 SglangModelSessionV2;
typedef struct SglangModelScalarProfileV2 SglangModelScalarProfileV2;
typedef struct SglangModelToolsV2 SglangModelToolsV2;
typedef struct SglangModelOutputOptionsV2 SglangModelOutputOptionsV2;
typedef struct SglangModelEventV2 SglangModelEventV2;
typedef struct SglangModelChatOpV2 SglangModelChatOpV2;
typedef struct SglangModelChatResultV2 SglangModelChatResultV2;
typedef struct SglangModelMediaInfoV2 SglangModelMediaInfoV2;
typedef struct SglangModelMediaViewV2 SglangModelMediaViewV2;
typedef struct SglangModelDepMediaSpanV2 SglangModelDepMediaSpanV2;
typedef struct SglangModelMediaPrepV2 SglangModelMediaPrepV2;
typedef struct SglangModelLogprobV2 SglangModelLogprobV2;
typedef struct SglangModelTokenLogprobsV2 SglangModelTokenLogprobsV2;
typedef struct SglangModelLogitBiasV2 SglangModelLogitBiasV2;
typedef struct SglangModelRequestV2 SglangModelRequestV2;
typedef struct SglangModelDepMediaCaptureV2 SglangModelDepMediaCaptureV2;
typedef struct SglangModelDepAdmitV2 SglangModelDepAdmitV2;
typedef struct SglangModelSessionOptionsV2 SglangModelSessionOptionsV2;
typedef struct SglangModelDepLanePlanV2 SglangModelDepLanePlanV2;
typedef struct SglangModelDepRankPlanV2 SglangModelDepRankPlanV2;
typedef struct SglangModelAdvancePlanV2 SglangModelAdvancePlanV2;
typedef struct SglangModelStepV2 SglangModelStepV2;
typedef struct SglangModelKvStagingV2 SglangModelKvStagingV2;
typedef struct SglangModelV2 SglangModelV2;
#endif
struct SglangModelScalarProfileV2 {
    int32_t model_kind;
    int32_t vocab_size;
    int32_t base_vocab_size;
    int32_t context_limit;
    SglangTokenSpanV2 eos_tokens;
    int32_t vision_start;
    int32_t vision_end;
    int32_t image_pad;
    int32_t video_pad;
    uint64_t feature_flags;
};
struct SglangModelToolsV2 {
    SglangStringV1 tools_json;
    int32_t choice;
    int32_t parallel;
    int32_t strict;
};
struct SglangModelOutputOptionsV2 {
    SglangModelToolsV2 tools;
    int32_t separate_reasoning;
    int32_t stream_reasoning;
    int32_t prompt_has_open_think;
    int32_t complete_truncated_calls;
};
struct SglangModelEventV2 {
    int32_t kind;
    SglangStringV1 text;
    size_t index;
    SglangStringV1 name;
};
struct SglangModelChatOpV2 {
    SglangStringV1 primary;
    SglangStringV1 secondary;
    SglangModelToolsV2 tools;
    int32_t mode;
    uint32_t flags;
};
struct SglangModelChatResultV2 {
    int32_t flag;
    size_t retention_end;
    SglangModelOutputOptionsV2 output_options;
    SglangConstraintHandleV2* constraint;
    SglangConstraintInfoV2 constraint_info;
};
struct SglangModelMediaInfoV2 {
    int32_t kind;
    int32_t temporal_pairs;
    int32_t patch_height;
    int32_t patch_width;
    const SglangTokenSpanV2* video_timestamps;
    size_t video_timestamp_count;
    SglangStringV1 digest;
};
struct SglangModelMediaViewV2 {
    const SglangModelMediaInfoV2* items;
    size_t count;
};
struct SglangModelDepMediaSpanV2 {
    int32_t offset;
    int32_t length;
    uint8_t digest[32];
};
struct SglangModelMediaPrepV2 {
    const SglangMediaRgbV2* rgb;
    SglangTokenSpanV2 tokens;
    const SglangMediaPartV2* parts;
    size_t part_count;
    const SglangModelMediaV2* media;
};
struct SglangModelLogprobV2 {
    int32_t token_id;
    float value;
};
struct SglangModelTokenLogprobsV2 {
    SglangModelLogprobV2 selected;
    const SglangModelLogprobV2* alternatives;
    size_t alternative_count;
};
struct SglangModelLogitBiasV2 {
    int32_t token_id;
    float bias;
};
struct SglangModelRequestV2 {
    SglangTokenSpanV2 prompt;
    int32_t max_new_tokens;
    int32_t min_new_tokens;
    int32_t stop_token_id;
    SglangTokenSpanV2 additional_stop_token_ids;
    int32_t top_logits;
    int32_t mtp_steps;
    int32_t max_num_batched_tokens;
    int32_t generated_top_logprobs;
    int32_t prompt_logprob_start;
    SglangTokenSpanV2 label_token_ids;
    double temperature;
    double top_p;
    int64_t top_k;
    double min_p;
    double frequency_penalty;
    double presence_penalty;
    double repetition_penalty;
    int64_t seed;
    uint32_t flags;
    int32_t prompt_retention_end;
    const SglangModelLogitBiasV2* logit_bias;
    size_t logit_bias_count;
    const SglangConstraintHandleV2* constraint;
    SglangStringV1 prefix_cache_salt;
    const SglangModelMediaV2* media;
    const void* callback_ctx;
    int32_t (*text_stop)(const void* ctx, SglangTokenSpanV2 tokens, int32_t terminal);
    int32_t (*claim_completion)(const void* ctx);
};
struct SglangModelDepMediaCaptureV2 {
    int32_t slot;
    int32_t replay_begin;
};
struct SglangModelDepAdmitV2 {
    int32_t hit;
    int32_t replay_begin;
    int32_t has_media_replay;
    int32_t restore_slot;
    SglangModelDepMediaCaptureV2 captures[SGLANG_MODEL_DEP_CAPTURES_V2];
};
struct SglangModelSessionOptionsV2 {
    int32_t model_kind;
    int32_t cuda_graphs;
    int32_t max_lanes;
    int32_t max_num_batched_tokens;
    int32_t tp_verification_graphs;
    int32_t resident_prefix_cache;
    int32_t prefix_gqa_pages;
    int32_t prefix_gdn_slots;
    int32_t dep_page_tokens;
    int32_t dep_page_capacity;
    int32_t dep_mtp_steps;
};
struct SglangModelDepLanePlanV2 {
    int32_t lane;
    int32_t phase;
    int32_t begin;
    int32_t end;
    int32_t prefix_hit;
    int32_t replay_begin;
    const int32_t* pages;
    size_t page_count;
};
struct SglangModelDepRankPlanV2 {
    int32_t rank;
    const SglangModelDepLanePlanV2* lanes;
    size_t lane_count;
};
struct SglangModelAdvancePlanV2 {
    const int32_t* lanes;
    size_t lane_count;
    const SglangModelDepRankPlanV2* dep_ranks;
    size_t dep_rank_count;
    uint32_t flags;
};
struct SglangModelStepV2 {
    int32_t rank;
    int32_t lane;
    int32_t token;
    int32_t finish_reason;
    int32_t decode;
    int32_t committed_end;
    int32_t draft_rows;
    int32_t mtp_drafted_tokens;
    int32_t mtp_accepted_tokens;
    int32_t mtp_replayed_rows;
    int32_t mtp_verified_rows;
    int32_t mtp_boundary;
    int32_t sampling_failed;
    int32_t constraint_failed;
    SglangTokenSpanV2 extra_tokens;
    const SglangModelTokenLogprobsV2* generated_logprobs;
    const SglangModelTokenLogprobsV2* const* extra_generated_logprobs;
    const SglangModelTokenLogprobsV2* const* prompt_logprobs;
    size_t prompt_logprob_count;
    const double* label_logprobs;
    size_t label_logprob_count;
};
struct SglangModelKvStagingV2 {
    uint64_t handle;
    void* host_ptr;
    size_t byte_capacity;
    uint32_t max_pages;
    int32_t rank;
};
#ifdef __cplusplus
extern "C" {
using SglangModelEventSinkV2 = int (*)(void* ctx, const SglangModelEventV2* event);
using SglangModelChatSinkV2 = int (*)(void* ctx, int32_t channel, SglangStringV1 text,
                                      const SglangTokenLiteralV2* literals, size_t literal_count,
                                      const SglangModelEventV2* event);
using SglangModelMediaPrepSinkV2 = int (*)(void* ctx, const SglangMediaPartV2* part,
                                           SglangTokenSpanV2 tokens,
                                           const SglangModelDepMediaSpanV2* dep_span);
using SglangModelStepSinkV2 = int (*)(void* ctx, const SglangModelStepV2* step);
}
#else
typedef int (*SglangModelEventSinkV2)(void* ctx, const SglangModelEventV2* event);
typedef int (*SglangModelChatSinkV2)(void* ctx, int32_t channel, SglangStringV1 text,
                                     const SglangTokenLiteralV2* literals, size_t literal_count,
                                     const SglangModelEventV2* event);
typedef int (*SglangModelMediaPrepSinkV2)(void* ctx, const SglangMediaPartV2* part,
                                          SglangTokenSpanV2 tokens,
                                          const SglangModelDepMediaSpanV2* dep_span);
typedef int (*SglangModelStepSinkV2)(void* ctx, const SglangModelStepV2* step);
#endif
struct SglangModelV2 {
    uint32_t struct_size;
    const SglangModelScalarProfileV2* (*profile)(void* ctx);
    int32_t (*query_json)(void* ctx, const SglangModelSessionV2* session, const char* topic,
                          SglangByteSinkV2 sink, void* sink_ctx, SglangErrorV1* error);
    int32_t (*tokenize)(void* ctx, SglangStringV1 text, size_t max_tokens, uint32_t flags,
                        const SglangTokenLiteralV2* literals, size_t literal_count,
                        SglangTokenSinkV2 sink, void* sink_ctx, SglangErrorV1* error);
    int32_t (*detokenize_piece)(void* ctx, int32_t token_id, int32_t skip_special,
                                SglangStringV1* out, SglangErrorV1* error);
    int32_t (*chat_op)(void* ctx, int32_t op, const SglangModelChatOpV2* req,
                       SglangModelChatSinkV2 sink, void* sink_ctx, SglangModelChatResultV2* out,
                       SglangErrorV1* error);
    void (*constraint_release)(void* ctx, SglangConstraintHandleV2* constraint);
    int32_t (*parser_create)(const void* ctx, const SglangModelOutputOptionsV2* options,
                             SglangModelParserV2** out, SglangErrorV1* error);
    int32_t (*parser_push)(SglangModelParserV2* parser, SglangStringV1 chunk, int32_t finish_mode,
                           SglangModelEventSinkV2 sink, void* sink_ctx, size_t* calls_out,
                           SglangErrorV1* error);
    void (*parser_release)(SglangModelParserV2* parser);
    int32_t (*media_prepare)(void* ctx, int32_t op, const SglangModelMediaPrepV2* req,
                             SglangModelMediaPrepSinkV2 sink, void* sink_ctx, SglangErrorV1* error);
    int32_t (*media_encode)(void* ctx, const SglangMediaPartV2* parts, size_t count,
                            int (*cancelled)(void*), void* cancel_ctx, SglangModelMediaV2** out,
                            SglangModelMediaViewV2* view_out, SglangErrorV1* error);
    void (*media_release)(SglangModelMediaV2* media);
    int32_t (*session_create)(void* ctx, SglangModelSessionOptionsV2* options,
                              SglangModelSessionV2** out, SglangErrorV1* error);
    void (*session_destroy)(SglangModelSessionV2* session);
    int32_t (*session_control)(SglangModelSessionV2* session, int32_t op, int64_t* value_inout,
                               SglangErrorV1* error);
    int32_t (*admit)(SglangModelSessionV2* session, int32_t rank, int32_t lane,
                     const SglangModelRequestV2* request, const SglangModelDepAdmitV2* dep,
                     int32_t* cached_tokens_out, SglangErrorV1* error);
    int32_t (*cancel)(SglangModelSessionV2* session, int32_t rank, int32_t lane,
                      SglangErrorV1* error);
    int32_t (*advance)(SglangModelSessionV2* session, uint64_t step_id,
                       const SglangModelAdvancePlanV2* plan, SglangModelStepSinkV2 sink,
                       void* sink_ctx, SglangErrorV1* error);
    int32_t (*kv_staging_acquire)(SglangModelSessionV2* session, int32_t rank, uint32_t page_count,
                                  SglangModelKvStagingV2* out, SglangErrorV1* error);
    void (*kv_staging_release)(SglangModelSessionV2* session, uint64_t handle);
    int32_t (*kv_pages_export_async)(SglangModelSessionV2* session, int32_t rank,
                                     const uint32_t* page_ids, uint32_t page_count,
                                     uint64_t staging_handle, SglangErrorV1* error);
    int32_t (*kv_pages_import_async)(SglangModelSessionV2* session, int32_t rank,
                                     const uint32_t* page_ids, uint32_t page_count,
                                     uint64_t staging_handle, SglangErrorV1* error);
    int32_t (*kv_transfer_wait)(SglangModelSessionV2* session, uint64_t staging_handle,
                                int64_t timeout_ns, int32_t* ready_out, SglangErrorV1* error);
};
#endif
