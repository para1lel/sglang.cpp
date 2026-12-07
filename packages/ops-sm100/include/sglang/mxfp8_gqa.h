#pragma once

#include "sglang/ops/sm100/text_records.h"
#include "sglang/runtime/cache/mxfp8_cache_geometry.h"
#include "sglang/ops/sm100/gqa_records.h"
#include "sglang/text/gqa/geometry.cuh"

#include <cstddef>
#include <cstdint>
#include <optional>

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace sglang {

inline constexpr GqaGeometry gqa_full_geometry{mxfp8_query_heads, mxfp8_kv_heads};
inline constexpr GqaGeometry gqa_rank_geometry{mxfp8_query_heads / 2, mxfp8_kv_heads / 2};
static_assert(Mxfp8KvCache{}.kv_heads == mxfp8_kv_heads);

bool gqa_geometry_valid(GqaGeometry geometry);

bool gqa_geometry_matches(GqaGeometry geometry, const Mxfp8KvCache& cache);
int gqa_head_pairs(const Mxfp8KvCache& cache);

cudaError_t mxfp8_kv_append(Mxfp8KvCache cache, Mxfp8PageTable pages, int first_position,
                            int token_count, const __nv_bfloat16* keys, const __nv_bfloat16* values,
                            cudaStream_t stream, GqaGeometry geometry = gqa_full_geometry);

cudaError_t mxfp8_gqa_attention(Mxfp8KvCache cache, Mxfp8PageTable pages, int valid_tokens,
                                int first_query_position, int query_count,
                                const __nv_bfloat16* queries, __nv_bfloat16* output,
                                cudaStream_t stream, GqaGeometry geometry = gqa_full_geometry);

namespace decoder {

bool short_verify_supported(const PagedDecodeLane* lanes, int count);

cudaError_t short_verify_gqa(const PagedDecodeLane* lanes, int count, cudaStream_t stream);
cudaError_t short_verify_gqa_shared(const PagedDecodeLane* lanes, const void* const* requests,
                                    int count, cudaStream_t stream);
cudaError_t short_verify_gqa_shared(const PagedDecodeLane* device_lanes, const int* indices,
                                    const void* const* requests, int count, GqaGeometry geometry,
                                    cudaStream_t stream);
}

}
