#pragma once
#include "sglang/text/gqa/device_geometry.cuh"
#include "sglang/text/gqa/gqa_decode_long.cuh"
namespace sglang::gqa_device {
inline constexpr int score_warps = 8, replay_tile = 32, replay_channels = 2 * mxfp8_group_size,
                     replay_threads = mxfp8_head_dim, vector_replay_threads = 4 * mxfp8_group_size,
                     vector_replay_channels = mxfp8_group_size,
                     queries_per_kv_head = mxfp8_queries_per_kv_head;
inline constexpr unsigned int warp_mask = 0xffffffffU;
inline constexpr float softmax_scale = 1.0F / 16.0F;
static_assert(mxfp8_page_size % replay_tile == 0 && replay_tile == mxfp8_group_size &&
              replay_threads % replay_channels == 0 && mxfp8_head_dim % replay_channels == 0);
struct QueryLane {
    int head, lane;
};
struct ReplayValueTile {
    int group, count;
};
struct ReplayChannel {
    int count, lane;
};
__device__ float decode(Mxfp8Element e);
__device__ float warp_sum(float v);
__device__ float decode_e8m0(std::uint8_t payload, std::uint8_t exp);
__device__ float warp_max(float v);
__device__ void load_query(int qh, const CuBf16* q, QueryLane l, float (&o)[mxfp8_groups]);
__device__ void exact_scores(Mxfp8KvCache c, const std::int32_t* p, int last, const CuBf16* q,
                             decoder::ExactGqaWorkspace ws);
template <int H>
__device__ void exact_scores(Mxfp8KvCache c, const std::int32_t* p, int last, const CuBf16* q,
                             decoder::ExactGqaWorkspace ws);
__device__ void load_replay_values(Mxfp8KvCache c, int pg, int tok, int kvh, ReplayValueTile r,
                                   float (&v)[replay_tile][vector_replay_channels]);
template <bool Unit>
__device__ float replay_vector_channel(const float (&v)[replay_tile][vector_replay_channels],
                                       const float2* w, ReplayChannel ch, float wt);
__device__ bool replay_tile_weights(float sc, float2* w, int cnt, int lane, float& mx);
__device__ float replay_tile_mass(float mass, const float2* w, int cnt);
__device__ __noinline__ void vector_replay_body(Mxfp8KvCache c, const std::int32_t* p, int last,
                                                decoder::ExactGqaWorkspace ws, CuBf16* out,
                                                int head, int grp);
template <int H>
__device__ void vector_replay_body(Mxfp8KvCache c, const std::int32_t* p, int last,
                                   decoder::ExactGqaWorkspace ws, CuBf16* out, int head, int grp);
__device__ __noinline__ void ordered_replay(Mxfp8KvCache c, const std::int32_t* p, int last,
                                            const CuBf16* q, CuBf16* out);
CuErr launch_draft_range_scores(Mxfp8KvCache c, const std::int32_t* p, int n, const CuBf16* q,
                                decoder::ExactGqaWorkspace ws, CuSt st);
CuErr launch_draft_vector_attention(Mxfp8KvCache c, const std::int32_t* p, int pos, const CuBf16* q,
                                    CuBf16* out, decoder::ExactGqaWorkspace ws, CuSt st);
CuErr combine_target_batch(const gqa_decode::EagerTargetBatch& b, int n, CuSt st);
CuErr combine_target_batch32(const gqa_decode::EagerTargetBatch& b, int n, CuSt st);
}
