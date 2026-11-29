#ifndef SGLANG_QWEN_MODEL_HANDLES_H
#define SGLANG_QWEN_MODEL_HANDLES_H

#include "sglang/model_api.h"

#ifndef __cplusplus
typedef struct SglangQwenConstraintEdgeV1 SglangQwenConstraintEdgeV1;
typedef struct SglangQwenConstraintNodeV1 SglangQwenConstraintNodeV1;
typedef struct SglangQwenConstraintV1 SglangQwenConstraintV1;
#endif

struct SglangQwenConstraintEdgeV1 {
    uint32_t token;
    int32_t next;
};

struct SglangQwenConstraintNodeV1 {
    const SglangQwenConstraintEdgeV1* edges;
    size_t edge_count;
    int32_t accepting;
    int32_t minimum;
    int32_t fallback;
};

struct SglangQwenConstraintV1 {
    const void* context;
    void (*retain)(const void*);
    const unsigned char* minimums;
    size_t minimum_stride;
    void (*release)(const void*);
    SglangQwenConstraintNodeV1 (*node)(const void*, int32_t);
    const char* budget_error;
    int32_t minimum_tokens;
    int32_t triggered;
    int32_t wide_mask;
    int32_t regex;
};

struct SglangModelConstraintV1 {
    void (*borrow)(const SglangModelConstraintV1*, SglangQwenConstraintV1*);
};

struct SglangModelMediaV1 {
    size_t (*count)(const SglangModelMediaV1*);
    const SglangModelMediaInfoV1* (*info)(const SglangModelMediaV1*, size_t);
    void (*release)(SglangModelMediaV1*);
};

#endif
