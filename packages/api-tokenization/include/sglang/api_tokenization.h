#ifndef SGLANG_API_TOKENIZATION_H
#define SGLANG_API_TOKENIZATION_H

#include "sglang/core/plugin_api.h"

#define SGLANG_API_TOKENIZATION_CAPABILITY "sglang.api-tokenization"
#define SGLANG_API_TOKENIZATION_VERSION "1.0.0"

#define SGLANG_API_TOKENIZE INT32_C(1)
#define SGLANG_API_DETOKENIZE INT32_C(2)
#define SGLANG_API_ANTHROPIC_COUNT INT32_C(3)

#ifndef __cplusplus
typedef struct SglangTokenizationResponseV1 SglangTokenizationResponseV1;
typedef struct SglangApiTokenizationV1 SglangApiTokenizationV1;
#endif

struct SglangTokenizationResponseV1 {
    SglangStringV1 status;
    SglangStringV1 json;
    SglangStringV1 error_type;
    SglangStringV1 error_message;
};

#ifdef __cplusplus
using SglangTokenizationSinkV1 = int (*)(void* context,
                                         const SglangTokenizationResponseV1* response);
#else
typedef int (*SglangTokenizationSinkV1)(void* context,
                                        const SglangTokenizationResponseV1* response);
#endif

struct SglangApiTokenizationV1 {
    uint32_t struct_size;
    const void* (*model_instance)(const void* context);
    int (*respond)(const void* context, int32_t route, SglangStringV1 body,
                   SglangTokenizationSinkV1 sink, void* sink_context);
};

#endif
