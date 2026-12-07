#pragma once

#include "sglang/ops/sm100/gqa_records.h"

inline constexpr int32_t SGLANG_OPS_SM100_GQA_LONG_ROWS = 5;
inline constexpr int32_t SGLANG_OPS_SM100_GQA_LONG_REQUESTS = 32;
inline constexpr int32_t SGLANG_OPS_SM100_GQA_LONG_END = 262144;
inline constexpr int32_t SGLANG_OPS_SM100_GQA_TENSOR_MAP_BYTES = 128;

struct SglangOpsSm100LongGqaRequestV1 {
    SglangOpsSm100Mxfp8KvCacheV1 cache;
    SglangOpsSm100Mxfp8PageTableV1 pages{};
    SglangOpsSm100PagedDecodeBuffersV1 rows[SGLANG_OPS_SM100_GQA_LONG_ROWS]{};
    int32_t first = 0;
    int32_t count = SGLANG_OPS_SM100_GQA_LONG_ROWS;
};

struct SglangOpsSm100LongGqaBatchV1 {
    static constexpr int32_t end = SGLANG_OPS_SM100_GQA_LONG_END;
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
    SglangOpsSm100LongGqaTensorMapsV1 maps{};
};

struct SglangOpsSm100BoundLongGqaBatchV1 {
    static constexpr int32_t end = SGLANG_OPS_SM100_GQA_LONG_END;
    const SglangOpsSm100LongGqaGraphBindingV1* requests[SGLANG_OPS_SM100_GQA_LONG_REQUESTS];
};
