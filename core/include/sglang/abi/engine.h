#ifndef SGLANG_ABI_ENGINE_H
#define SGLANG_ABI_ENGINE_H
#include "sglang/abi/model.h"
#define SGLANG_ENGINE_CAPABILITY "sglang.engine"
#define SGLANG_ENGINE_VERSION "1.0.0"
#define SGLANG_ENGINE_OP_OPEN INT32_C(0)
#define SGLANG_ENGINE_OP_QUIESCE INT32_C(1)
#define SGLANG_ENGINE_OP_RESET_PREFIX_CACHE INT32_C(2)
#define SGLANG_ENGINE_OP_FLUSH_CACHE INT32_C(3)
#define SGLANG_ENGINE_OP_START_PROFILE INT32_C(4)
#define SGLANG_ENGINE_OP_STOP_PROFILE INT32_C(5)
#define SGLANG_ENGINE_OP_NOTIFY_ABORT INT32_C(6)
#define SGLANG_ENGINE_REQ_FLAG_NONE UINT32_C(0)
#define SGLANG_ENGINE_REQ_FLAG_BUFFER_DECODE UINT32_C(1)
#define SGLANG_ENGINE_REQ_FLAG_PER_TOKEN UINT32_C(2)
#define SGLANG_ENGINE_REQ_FLAG_INDEXED UINT32_C(4)
#define SGLANG_ENGINE_ABORT_QUERY INT32_C(0)
#define SGLANG_ENGINE_ABORT_QUERY_WAITING INT32_C(1)
#define SGLANG_ENGINE_ABORT_DISPATCH INT32_C(2)
#define SGLANG_ENGINE_ABORT_CLAIM_COMPLETION INT32_C(3)
#define SGLANG_ENGINE_ABORT_FINISH INT32_C(4)
#define SGLANG_ENGINE_ABORT_FINISH_ABORT INT32_C(5)
#ifndef __cplusplus
typedef struct SglangEngineAbortOpV2 SglangEngineAbortOpV2;
typedef struct SglangEngineRequestV2 SglangEngineRequestV2;
typedef struct SglangEngineDeltaV2 SglangEngineDeltaV2;
typedef struct SglangEngineCallbacksV2 SglangEngineCallbacksV2;
typedef struct SglangEngineV2 SglangEngineV2;
#endif
struct SglangEngineRequestV2 {
    int32_t slot;
    int32_t dp_rank_hint;
    int32_t health_probe;
    uint32_t flags;
    SglangStringV1 session_id;
    const size_t* expanded_tokens;
    const int32_t* item_dp_ranks;
    const SglangModelRequestV2* items;
    size_t item_count;
};
struct SglangEngineDeltaV2 {
    size_t item_index;
    int32_t token_id;
    int32_t finish_reason;
    int32_t is_final;
    int32_t cached_prompt_tokens;
    int32_t mtp_drafted_tokens;
    int32_t mtp_accepted_tokens;
    int32_t mtp_rounds;
    const SglangModelTokenLogprobsV2* generated_logprobs;
    const SglangModelTokenLogprobsV2* const* prompt_logprobs;
    size_t prompt_logprob_count;
    const double* label_logprobs;
    size_t label_logprob_count;
};
struct SglangEngineAbortOpV2 {
    size_t item_index;
    int32_t action;
};
struct SglangEngineCallbacksV2 {
    void* ctx;
    int32_t (*on_delta)(void* ctx, const SglangEngineDeltaV2* delta);
    int32_t (*is_cancelled)(void* ctx);
    void (*on_complete)(void* ctx, int32_t status, SglangStringV1 error_message);
    int32_t (*on_admitted)(void* ctx, size_t cached_tokens);
    int32_t (*item_abort_state)(void* ctx, SglangEngineAbortOpV2 op);
};
struct SglangEngineV2 {
    uint32_t struct_size;
    int32_t (*submit)(void* ctx, const SglangEngineRequestV2* request,
                      const SglangEngineCallbacksV2* callbacks, uint64_t* ticket_out,
                      SglangErrorV1* error);
    int32_t (*cancel)(void* ctx, uint64_t ticket, SglangErrorV1* error);
    int32_t (*control)(void* ctx, int32_t op, SglangStringV1 arg, SglangByteSinkV2 sink,
                       void* sink_ctx, SglangErrorV1* error);
    int32_t (*query_json)(void* ctx, const char* topic, SglangByteSinkV2 sink, void* sink_ctx,
                          SglangErrorV1* error);
    int32_t (*ready)(void* ctx);
};
#endif
