#pragma once

#include "sglang/ops/sm100/types.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100GqaGeometryV1 SglangOpsSm100GqaGeometryV1;
typedef struct SglangOpsSm100Mxfp8KvCacheV1 SglangOpsSm100Mxfp8KvCacheV1;
typedef struct SglangOpsSm100Mxfp8PageTableV1 SglangOpsSm100Mxfp8PageTableV1;
typedef struct SglangOpsSm100MropePositionV1 SglangOpsSm100MropePositionV1;
typedef struct SglangOpsSm100ExactGqaWorkspaceV1 SglangOpsSm100ExactGqaWorkspaceV1;
typedef struct SglangOpsSm100PagedDecodeBuffersV1 SglangOpsSm100PagedDecodeBuffersV1;
typedef struct SglangOpsSm100PagedDecodeLaneV1 SglangOpsSm100PagedDecodeLaneV1;
typedef struct SglangOpsSm100BoundPagedDecodeLaneV1 SglangOpsSm100BoundPagedDecodeLaneV1;
typedef struct SglangOpsSm100GqaPrefillRowsV1 SglangOpsSm100GqaPrefillRowsV1;
typedef struct SglangOpsSm100PagedPrefillSequenceV1 SglangOpsSm100PagedPrefillSequenceV1;
#endif

struct SglangOpsSm100GqaGeometryV1 {
    int32_t query_heads;
    int32_t kv_heads;
};

struct SglangOpsSm100Mxfp8KvCacheV1 {
#ifdef __cplusplus
    uint8_t* key_payload = nullptr;
    uint8_t* value_payload = nullptr;
    uint8_t* key_scales = nullptr;
    uint8_t* value_scales = nullptr;
    int32_t page_count = 0;
    int32_t kv_heads = 4;
#else
    uint8_t* key_payload;
    uint8_t* value_payload;
    uint8_t* key_scales;
    uint8_t* value_scales;
    int32_t page_count;
    int32_t kv_heads;
#endif
};

struct SglangOpsSm100Mxfp8PageTableV1 {
    const int32_t* device_pages;
    int32_t page_count;
};

struct SglangOpsSm100MropePositionV1 {
    int32_t temporal;
    int32_t height;
    int32_t width;
};

struct SglangOpsSm100ExactGqaWorkspaceV1 {
    float* scores;
    int32_t capacity;
};

struct SglangOpsSm100PagedDecodeBuffersV1 {
    const SglangOpsSm100Bf16* queries;
    SglangOpsSm100Bf16* output;
    void* scratch;
};

struct SglangOpsSm100PagedDecodeLaneV1 {
    SglangOpsSm100Mxfp8KvCacheV1 cache;
#ifdef __cplusplus
    SglangOpsSm100Mxfp8PageTableV1 pages{};
    int32_t position = 0;
    SglangOpsSm100PagedDecodeBuffersV1 buffers{};
#else
    SglangOpsSm100Mxfp8PageTableV1 pages;
    int32_t position;
    SglangOpsSm100PagedDecodeBuffersV1 buffers;
#endif
};

struct SglangOpsSm100BoundPagedDecodeLaneV1 {
    const SglangOpsSm100Mxfp8KvCacheV1* cache;
    const SglangOpsSm100Mxfp8PageTableV1* pages;
    const int32_t* position;
    const SglangOpsSm100ExactGqaWorkspaceV1* scores;
    SglangOpsSm100PagedDecodeBuffersV1 buffers;
};

struct SglangOpsSm100GqaPrefillRowsV1 {
    int32_t position;
    int32_t count;
};

struct SglangOpsSm100PagedPrefillSequenceV1 {
    SglangOpsSm100Mxfp8KvCacheV1 cache;
#ifdef __cplusplus
    SglangOpsSm100Mxfp8PageTableV1 pages{};
    int32_t position = 0;
    int32_t rows = 0;
    const SglangOpsSm100Bf16* queries = nullptr;
    SglangOpsSm100Bf16* output = nullptr;
#else
    SglangOpsSm100Mxfp8PageTableV1 pages;
    int32_t position;
    int32_t rows;
    const SglangOpsSm100Bf16* queries;
    SglangOpsSm100Bf16* output;
#endif
};

#ifdef __cplusplus
namespace sglang {
using GqaGeometry = SglangOpsSm100GqaGeometryV1;
using Mxfp8KvCache = SglangOpsSm100Mxfp8KvCacheV1;
using Mxfp8PageTable = SglangOpsSm100Mxfp8PageTableV1;
using MropePosition = SglangOpsSm100MropePositionV1;

namespace decoder {
using ExactGqaWorkspace = SglangOpsSm100ExactGqaWorkspaceV1;
using PagedDecodeBuffers = SglangOpsSm100PagedDecodeBuffersV1;
using PagedDecodeLane = SglangOpsSm100PagedDecodeLaneV1;
using BoundPagedDecodeLane = SglangOpsSm100BoundPagedDecodeLaneV1;
using GqaPrefillRows = SglangOpsSm100GqaPrefillRowsV1;
using PagedPrefillSequence = SglangOpsSm100PagedPrefillSequenceV1;
}
}
#endif
