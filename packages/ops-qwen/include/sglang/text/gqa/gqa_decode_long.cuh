#pragma once
#include "sglang/text/gqa_decode_split.cuh"
namespace sglang::gqa_decode {
inline constexpr int long_rows = text_gdn_max_verify_rows,
                     long_requests = decoder::sm100_draft_batch_lanes, long_min_position = 4096,
                     long_single_rank_splits = 32, long_triple_rank_splits = 24,
                     long_quad_rank_splits = 18,
                     long_rank_wide_requests = 2 * decoder::sm100_wide_draft_lanes,
                     long_rank_wide_splits = 9, long_rank_wide_end = 36864;
static_assert(sizeof(Partial) * long_rank_wide_splits * mxfp8_query_heads <=
              decoder::paged_decode_scratch_bytes);
static_assert(sizeof(Partial) * long_single_rank_splits * gqa_rank_geometry.query_heads <=
              decoder::paged_decode_scratch_bytes);
static_assert(sizeof(Partial) * long_triple_rank_splits * gqa_rank_geometry.query_heads <=
              decoder::paged_decode_scratch_bytes);
static_assert(sizeof(Partial) * long_quad_rank_splits * gqa_rank_geometry.query_heads <=
              decoder::paged_decode_scratch_bytes);
struct LongRequest {
    Mxfp8KvCache cache;
    Mxfp8PageTable pages{};
    decoder::PagedDecodeBuffers rows[long_rows]{};
    int32_t first = 0, count = long_rows;
};
struct LongBatch {
    static constexpr int32_t end = text_attention_max_tokens;
    LongRequest requests[long_requests];
};
struct LongTensorMap {
    alignas(128) uint64_t opaque[128 / sizeof(uint64_t)];
};
struct LongTensorMaps {
    LongTensorMap payload[2], scale[2];
};
struct LongGraphBinding {
    LongRequest request;
    LongTensorMaps maps{};
};
struct BoundLongBatch {
    static constexpr int32_t end = text_attention_max_tokens;
    const LongGraphBinding* requests[long_requests];
};
SGLANG_GQA_HOST_DEVICE decoder::PagedDecodeLane long_request_lane(const LongRequest& r, int row);
struct LongDecodeShape {
    int splits;
    bool operator==(const LongDecodeShape& other) const;
};
CuErr long_decode_status(CuErr s);
OptErr launch_long_decode(LongBatch& b, int reqs, CuSt s);
LongDecodeShape long_decode_shape(const LongBatch& b, int reqs);
OptErr prepare_long_decode_binding(LongGraphBinding& b);
OptErr launch_long_decode(BoundLongBatch& b, int reqs, int kv_heads, LongDecodeShape sh, CuSt s);
CuErr combine_long_decode(const LongBatch& b, int reqs, int splits, CuSt s);
CuErr combine_long_decode(const BoundLongBatch& b, int reqs, int kvh, int splits, CuSt s);
#ifdef __CUDACC__
__device__ decoder::PagedDecodeLane resolve(const LongBatch& b);
__device__ decoder::PagedDecodeLane resolve(const BoundLongBatch& b);
#endif
}
namespace sglang::decoder {
CuErr target_split_gqa_graph(const BoundPagedDecodeLane* l, int n, gqa_decode::SplitVariant v,
                             int kvh, CuSt s);
}
