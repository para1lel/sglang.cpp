#pragma once
#include "sglang/ops/sm100/types.h"
namespace sglang {
struct GqaGeometry {
    int32_t query_heads, kv_heads;
};
struct Mxfp8KvCache {
    uint8_t *key_payload = nullptr, *value_payload = nullptr, *key_scales = nullptr,
            *value_scales = nullptr;
    int32_t page_count = 0, kv_heads = 4;
};
struct Mxfp8PageTable {
    const int32_t* device_pages;
    int32_t page_count;
};
struct MropePosition {
    int32_t temporal, height, width;
};
namespace decoder {
struct ExactGqaWorkspace {
    float* scores;
    int32_t capacity;
};
struct PagedDecodeBuffers {
    const SglangOpsSm100Bf16* queries;
    SglangOpsSm100Bf16* output;
    void* scratch;
};
struct PagedDecodeLane {
    Mxfp8KvCache cache;
    Mxfp8PageTable pages{};
    int32_t position = 0;
    PagedDecodeBuffers buffers{};
};
struct BoundPagedDecodeLane {
    const Mxfp8KvCache* cache;
    const Mxfp8PageTable* pages;
    const int32_t* position;
    const ExactGqaWorkspace* scores;
    PagedDecodeBuffers buffers;
};
struct GqaPrefillRows {
    int32_t position, count;
};
struct PagedPrefillSequence {
    Mxfp8KvCache cache;
    Mxfp8PageTable pages{};
    int32_t position = 0, rows = 0;
    const SglangOpsSm100Bf16* queries = nullptr;
    SglangOpsSm100Bf16* output = nullptr;
};
}
}
