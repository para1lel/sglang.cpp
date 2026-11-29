#ifndef SGLANG_SERVICE_CONTROL_H
#define SGLANG_SERVICE_CONTROL_H

#include "sglang/core/plugin_api.h"

#define SGLANG_SERVICE_CONTROL_CAPABILITY "sglang.service-control"
#define SGLANG_SERVICE_CONTROL_VERSION "1.0.0"

#define SGLANG_SERVICE_ADMITTED INT32_C(0)
#define SGLANG_SERVICE_UNAVAILABLE INT32_C(1)
#define SGLANG_SERVICE_ERROR INT32_C(2)

#define SGLANG_SERVICE_OFFLINE UINT32_C(0)
#define SGLANG_SERVICE_ACTIVE UINT32_C(1)
#define SGLANG_SERVICE_DRAINING UINT32_C(2)
#define SGLANG_SERVICE_STOPPING UINT32_C(3)

#ifndef __cplusplus
typedef struct SglangServiceReceiptV1 SglangServiceReceiptV1;
typedef struct SglangServiceHooksV1 SglangServiceHooksV1;
typedef struct SglangServiceStateV1 SglangServiceStateV1;
typedef struct SglangServiceControlV1 SglangServiceControlV1;
#endif

struct SglangServiceReceiptV1 {
    void* context;
    void (*retain)(void* context);
    void (*release)(void* context);
    void (*record_result)(void* context, int failed);
    void (*discard)(void* context);
};

struct SglangServiceHooksV1 {
    uint32_t struct_size;
    int (*open)(void* context, const SglangCompositionV1* composition, SglangErrorV1* error);
    void (*close)(void* context, int shutting_down);
    int (*quiesce)(void* context, SglangErrorV1* error);
    int (*ready)(void* context);
};

struct SglangServiceStateV1 {
    uint64_t generation;
    uint64_t active_requests;
    uint32_t phase;
};

struct SglangServiceControlV1 {
    uint32_t struct_size;
    int (*admit)(void* context, SglangServiceReceiptV1* receipt, SglangErrorV1* error);
    int (*ready)(void* context);
    int (*add_hooks)(void* context, const SglangServiceHooksV1* hooks, void* hook_context,
                     uint64_t* registration, SglangErrorV1* error);
    int (*remove_hooks)(void* context, uint64_t registration, SglangErrorV1* error);
    void (*state)(void* context, SglangServiceStateV1* state);
    void (*record_rejection)(void* context);
};

#endif
