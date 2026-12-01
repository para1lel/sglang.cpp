#pragma once

#include "sglang/ops/deepseek_v41.h"

#include <cstddef>
#include <cstdint>

namespace sglang::deepseek_v41 {

struct FlashMlaAttention {
    CacheView cache;
    int32_t physical_pages;
    int32_t rows;
    int32_t top_k;
    float softmax_scale;
};

enum class FlashMlaMode { decode, prefill };

enum class FlashMlaOutputOrder { head_major, fused };

struct FlashMlaPackedActivation {
    uint8_t* values;
    uint8_t* scales;
};

struct FlashMlaIndices {
    const int32_t* selected;
    const int32_t* positions;
};

size_t flashmla_fused_workspace(int32_t rows, int32_t top_k, FlashMlaMode mode);

cudaError_t flashmla_rotary_rows(const int32_t* absolute_positions, const float* inv_freq,
                                 float* cos_sin, int32_t rows, cudaStream_t stream);

cudaError_t flashmla_fused(const void* unrotated_query, const float* sink, const QuerySpan* spans,
                           FlashMlaIndices indices, const float* cos_sin,
                           FlashMlaPackedActivation output, FlashMlaAttention plan,
                           FlashMlaMode mode, void* workspace, cudaStream_t stream);

cudaError_t flashmla_fused(const void* unrotated_query, const float* sink, const QuerySpan* spans,
                           FlashMlaIndices indices, const float* cos_sin,
                           FlashMlaPackedActivation output, FlashMlaAttention plan,
                           FlashMlaMode mode, void* workspace, cudaStream_t stream,
                           FlashMlaOutputOrder order);

struct FlashMlaGatherPage {
    int32_t physical;
    int32_t tokens;
};

struct FlashMlaGatheredCache {
    void* bank;
    const int32_t* page_slots;
    int32_t global_rows;
    int32_t ring_rows;
    int32_t chunk_rows;
};

size_t flashmla_gathered_workspace(int32_t rows, int32_t top_k);
cudaError_t flashmla_gather_owner_pages(CacheView cache, const FlashMlaGatherPage* pages,
                                        int32_t count, int32_t ratio, void* bank,
                                        cudaStream_t stream);
cudaError_t flashmla_gather_swa_rows(CacheView cache, const int32_t* ring_rows,
                                     FlashMlaGatheredCache gathered, cudaStream_t stream);
cudaError_t flashmla_gathered(const void* query, const float* sink, const QuerySpan* spans,
                              FlashMlaIndices indices, const float* rotary,
                              FlashMlaPackedActivation output, FlashMlaAttention plan,
                              FlashMlaGatheredCache gathered, void* workspace, cudaStream_t stream);
}
