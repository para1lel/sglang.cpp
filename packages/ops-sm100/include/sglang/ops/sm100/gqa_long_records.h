#pragma once

#include "sglang/ops/sm100/gqa_records.h"

#ifndef __cplusplus
    #include <stdalign.h>
#endif

#ifdef __cplusplus
inline constexpr int32_t SGLANG_OPS_SM100_GQA_LONG_ROWS = 5;
inline constexpr int32_t SGLANG_OPS_SM100_GQA_LONG_REQUESTS = 32;
inline constexpr int32_t SGLANG_OPS_SM100_GQA_LONG_END = 262144;
inline constexpr int32_t SGLANG_OPS_SM100_GQA_TENSOR_MAP_BYTES = 128;
#else
typedef struct SglangOpsSm100LongGqaRequestV1 SglangOpsSm100LongGqaRequestV1;
typedef struct SglangOpsSm100LongGqaBatchV1 SglangOpsSm100LongGqaBatchV1;
typedef struct SglangOpsSm100LongGqaTensorMapsV1 SglangOpsSm100LongGqaTensorMapsV1;
typedef struct SglangOpsSm100LongGqaTensorMapV1 SglangOpsSm100LongGqaTensorMapV1;
typedef struct SglangOpsSm100LongGqaGraphBindingV1 SglangOpsSm100LongGqaGraphBindingV1;
typedef struct SglangOpsSm100BoundLongGqaBatchV1 SglangOpsSm100BoundLongGqaBatchV1;

enum {
    SGLANG_OPS_SM100_GQA_LONG_ROWS = 5,
    SGLANG_OPS_SM100_GQA_LONG_REQUESTS = 32,
    SGLANG_OPS_SM100_GQA_LONG_END = 262144,
    SGLANG_OPS_SM100_GQA_TENSOR_MAP_BYTES = 128
};
#endif

struct SglangOpsSm100LongGqaRequestV1 {
    SglangOpsSm100Mxfp8KvCacheV1 cache;
#ifdef __cplusplus
    SglangOpsSm100Mxfp8PageTableV1 pages{};
    SglangOpsSm100PagedDecodeBuffersV1 rows[SGLANG_OPS_SM100_GQA_LONG_ROWS]{};
    int32_t first = 0;
    int32_t count = SGLANG_OPS_SM100_GQA_LONG_ROWS;
#else
    SglangOpsSm100Mxfp8PageTableV1 pages;
    SglangOpsSm100PagedDecodeBuffersV1 rows[SGLANG_OPS_SM100_GQA_LONG_ROWS];
    int32_t first;
    int32_t count;
#endif
};

struct SglangOpsSm100LongGqaBatchV1 {
#ifdef __cplusplus
    static constexpr int32_t end = SGLANG_OPS_SM100_GQA_LONG_END;
#endif
    SglangOpsSm100LongGqaRequestV1 requests[SGLANG_OPS_SM100_GQA_LONG_REQUESTS];
};

struct SglangOpsSm100LongGqaTensorMapV1 {
    alignas(SGLANG_OPS_SM100_GQA_TENSOR_MAP_BYTES)
        uint64_t opaque[SGLANG_OPS_SM100_GQA_TENSOR_MAP_BYTES / sizeof(uint64_t)];
};

struct SglangOpsSm100LongGqaTensorMapsV1 {
    SglangOpsSm100LongGqaTensorMapV1 payload[2];
    SglangOpsSm100LongGqaTensorMapV1 scale[2];
};

struct SglangOpsSm100LongGqaGraphBindingV1 {
    SglangOpsSm100LongGqaRequestV1 request;
#ifdef __cplusplus
    SglangOpsSm100LongGqaTensorMapsV1 maps{};
#else
    SglangOpsSm100LongGqaTensorMapsV1 maps;
#endif
};

struct SglangOpsSm100BoundLongGqaBatchV1 {
#ifdef __cplusplus
    static constexpr int32_t end = SGLANG_OPS_SM100_GQA_LONG_END;
#endif
    const SglangOpsSm100LongGqaGraphBindingV1* requests[SGLANG_OPS_SM100_GQA_LONG_REQUESTS];
};
