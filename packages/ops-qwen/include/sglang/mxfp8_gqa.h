#pragma once
#include "sglang/ops/text_types.h"
#include "sglang/ops/sm100/gqa_records.h"
#include "sglang/runtime/cache/mxfp8_cache_geometry.h"
#include "sglang/text/gqa/geometry.cuh"
#include <cstddef>
namespace sglang {
inline constexpr GqaGeometry gqa_full_geometry{mxfp8_query_heads, mxfp8_kv_heads},
    gqa_rank_geometry{mxfp8_query_heads / 2, mxfp8_kv_heads / 2};
static_assert(Mxfp8KvCache{}.kv_heads == mxfp8_kv_heads);
bool gqa_geometry_valid(GqaGeometry g);
bool gqa_geometry_matches(GqaGeometry g, const Mxfp8KvCache& c);
int gqa_head_pairs(const Mxfp8KvCache& c);
CuErr mxfp8_kv_append(Mxfp8KvCache c, Mxfp8PageTable p, int fp, int n, const CuBf16* k,
                      const CuBf16* v, CuSt s, GqaGeometry g = gqa_full_geometry);
CuErr mxfp8_gqa_attention(Mxfp8KvCache c, Mxfp8PageTable p, int vt, int fqp, int qn,
                          const CuBf16* q, CuBf16* o, CuSt s, GqaGeometry g = gqa_full_geometry);
namespace decoder {
bool short_verify_supported(const PagedDecodeLane* l, int n);
CuErr short_verify_gqa(const PagedDecodeLane* l, int n, CuSt s);
CuErr short_verify_gqa_shared(const PagedDecodeLane* l, const void* const* r, int n, CuSt s);
CuErr short_verify_gqa_shared(const PagedDecodeLane* dl, const int* i, const void* const* r, int n,
                              GqaGeometry g, CuSt s);
}
}
