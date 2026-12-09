#pragma once
#include "sglang/decoder_cuda.cuh"
namespace sglang::gqa_decode {
inline constexpr int max_splits = 16, split_chunk_tokens = 64, min_split_chunks = 4;
static_assert(mxfp8_page_size % split_chunk_tokens == 0);
struct alignas(16) Partial {
    float value[mxfp8_head_dim], maximum, mass;
};
static_assert(sizeof(Partial) * max_splits * mxfp8_query_heads <=
              decoder::paged_decode_scratch_bytes);
template <int Stride = max_splits> SGLANG_GQA_HOST_DEVICE Partial* partials(void* sc, int h);
SGLANG_GQA_HOST_DEVICE int split_count(int pos);
SGLANG_GQA_HOST_DEVICE bool readable(const decoder::PagedDecodeLane& l);
SGLANG_GQA_HOST_DEVICE bool tensor_aligned(const decoder::PagedDecodeLane& l);
bool supports_eager_wide_split(int pos);
bool valid_buffers(const decoder::PagedDecodeBuffers& b);
enum class SplitVariant { multi_stage, single_stage, reuse };
struct TargetLane {
    decoder::PagedDecodeLane eager{};
    decoder::BoundPagedDecodeLane bound{};
    int end = decoder::target_split_end_position;
};
struct TargetBatch {
    decoder::BoundPagedDecodeLane lanes[decoder::target_split_eager_max_rows]{};
    int end = 0, kv_heads = mxfp8_kv_heads;
    bool single_stage = false;
};
struct EagerTargetBatch {
    decoder::PagedDecodeLane lanes[decoder::target_split_eager_max_rows]{};
    int end = 0, position_bound = text_attention_max_tokens;
};
CuErr launch(TargetLane l, CuSt s);
CuErr launch(const TargetBatch& b, int count, CuSt s);
CuErr launch(const EagerTargetBatch& b, int count, CuSt s);
CuErr launch_short(const TargetBatch& b, int count, CuSt s);
CuErr launch_short(const EagerTargetBatch& b, int count, CuSt s);
CuErr launch_multistage(const EagerTargetBatch& b, int count, CuSt s);
CuErr launch_multistage32(const EagerTargetBatch& b, int count, CuSt s);
OptErr try_launch_reuse(const EagerTargetBatch& b, int count, CuSt s);
SplitVariant split_variant(const decoder::PagedDecodeLane* l, int count, int end,
                           bool reuse = true);
OptErr try_launch_reuse(const TargetBatch& b, int kv_heads, CuSt s);
#ifdef __CUDACC__
__device__ decoder::PagedDecodeLane resolve(TargetLane l);
__device__ decoder::PagedDecodeLane resolve(const TargetBatch& b);
__device__ decoder::PagedDecodeLane resolve(const EagerTargetBatch& b);
#endif
}
