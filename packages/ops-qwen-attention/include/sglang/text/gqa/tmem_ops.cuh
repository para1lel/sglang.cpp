#pragma once
#include "sglang/text/mxfp8_gqa_prefill_common.cuh"
#include <cooperative_groups.h>
#include <cuda.h>
namespace sglang::gqa_prefill::tmem {
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u64 = std::uint64_t;
using ull = unsigned long long;
struct PairMaps {
    CUtensorMap keys, values, key_scales, value_scales;
};
struct StagedPairMaps {
    CUtensorMap keys, values;
};
OptErr encode_pair_maps(Mxfp8KvCache c, PairMaps& m);
OptErr encode_flash_maps(Mxfp8KvCache c, CUtensorMap& km, CUtensorMap& vm, bool a);
inline constexpr int tmem_swizzle = 64, tmem_producers = 256, pair_key_rows = flash_keys / 2,
                     pair_value_channels = channels / 2, pair_value_swizzle = 128,
                     pair_page_halves = mxfp8_page_size / flash_keys,
                     pair_scale_bytes = mxfp8_page_size * mxfp8_groups, tmem_cols = 512,
                     tmem_scores = channels, tmem_threads = flash_queries + tmem_producers,
                     pair_threads = tmem_threads + 32, pipeline_members = 64,
                     pipeline_rows = pipeline_members / ordered_heads,
                     pipeline_threads = tmem_threads + 32, pipeline_query_rows = 256,
                     staged_planes = channels / tmem_swizzle,
                     staged_head_elements = channels * mxfp8_page_size,
                     staged_producers = tmem_producers / 2,
                     staged_value_leader = flash_queries + staged_producers,
                     staged_compact_threads = channels,
                     staged_compact_value_leader = flash_queries + 32,
                     staged_compact_issuer = staged_compact_value_leader + 32,
                     staged_single_score_slots = 3,
                     staged_single_probability =
                         tmem_scores + (staged_single_score_slots * flash_keys),
                     staged_page_keys = mxfp8_page_size;
inline constexpr std::size_t staged_alignment = 128;
struct alignas(128) PairPayload {
    uint4 key[pair_page_halves][pair_key_rows][channels / sizeof(uint4)];
    uint4 value[pair_page_halves][flash_keys][pair_value_channels / sizeof(uint4)];
    u8 key_scales[pair_scale_bytes], value_scales[pair_scale_bytes];
};
struct alignas(1024) PairTile {
    u16 query[staged_planes][flash_queries][tmem_swizzle];
    u16 key[staged_planes][pair_key_rows][tmem_swizzle];
    u16 value[2][pair_value_channels / tmem_swizzle][flash_keys][tmem_swizzle];
    u16 probability[2][flash_queries][flash_keys];
    PairPayload raw[2];
    int bad_query[flash_queries], bad_key;
    Word tmem;
    alignas(8) ull copy_ready, scores_ready[2], output_ready[2], operands_ready[2], key_ready;
};
struct alignas(128) FlashPayload {
    alignas(16) uint4 key[flash_keys][channels / sizeof(uint4)];
    alignas(16) uint4 value[flash_keys][channels / sizeof(uint4)];
};
struct alignas(1024) TmemFlashTile {
    u16 query[staged_planes][flash_queries][tmem_swizzle];
    u16 key[staged_planes][flash_keys][tmem_swizzle];
    u16 value[staged_planes][flash_keys][tmem_swizzle];
    u16 probability[flash_queries][flash_keys];
    FlashPayload raw[2];
    int bad_query[flash_queries], bad_key;
    Word tmem;
    alignas(8) ull copy_ready, mma_ready;
};
struct alignas(1024) TmemPipelineTile {
    u16 query[staged_planes][pipeline_members][tmem_swizzle];
    u16 key[staged_planes][flash_keys][tmem_swizzle];
    u16 value[2][staged_planes][flash_keys][tmem_swizzle];
    u16 probability[2][pipeline_members][flash_keys];
    FlashPayload raw[2];
    int bad_query[pipeline_members], bad_key;
    Word tmem;
    alignas(8) ull copy_ready, key_ready, scores_ready[2], output_ready[2], operands_ready[2];
};
struct alignas(1024) StagedPairTile {
    u16 query[staged_planes][flash_queries][tmem_swizzle];
    u16 key[2][staged_planes][pair_key_rows][tmem_swizzle];
    u16 value[2][pair_value_channels / tmem_swizzle][flash_keys][tmem_swizzle];
    u16 probability[2][flash_queries][flash_keys];
    int bad_query[flash_queries], bad_key;
    Word tmem;
    alignas(8) ull copy_ready, value_copy_ready, scores_ready[2], output_ready[2],
        operands_ready[2], key_ready[2];
};
template <int Count> struct StagedRequests {
    Attention items[Count];
    int rows[Count]{}, page_base[Count]{};
    __device__ int lane() const;
};
template <int Count> using GridStagedRequests = const StagedRequests<Count>;
using GridStagedPairMaps = const StagedPairMaps;
struct alignas(1024) StagedSingleTile {
    u16 query[staged_planes][flash_queries][tmem_swizzle];
    u16 key[2][staged_planes][flash_keys][tmem_swizzle];
    u16 value[2][staged_planes][flash_keys][tmem_swizzle];
    int bad_query[flash_queries], bad_key;
    Word tmem;
    ull key_ready[2], value_ready[2], scores_ready[3], output_ready[2], probability_ready[2];
};
struct alignas(1024) StagedPageTile {
    u16 query[staged_planes][flash_queries][tmem_swizzle];
    u16 key[staged_planes][staged_page_keys][tmem_swizzle];
    u16 value[2][staged_planes][flash_keys][tmem_swizzle];
    int bad_query[flash_queries], bad_key;
    Word tmem;
    ull key_ready[2], value_ready[2], scores_ready[2], output_ready[2], probability_ready[2];
};
static_assert(
    alignof(PairMaps) >= 64 && alignof(StagedPairMaps) >= 64 && sizeof(CUtensorMap) % 64 == 0 &&
    mxfp8_page_size == 2 * flash_keys && mxfp8_page_size == 2 * flash_rows &&
    flash_chunk % mxfp8_page_size == 0 && tmem_scores + (2 * flash_keys) <= tmem_cols &&
    staged_single_probability + flash_keys <= tmem_cols && staged_page_keys == 2 * flash_keys &&
    tmem_scores + (2 * staged_page_keys) == tmem_cols &&
    staged_compact_issuer + 32 <= staged_compact_threads &&
    tmem_swizzle * sizeof(u16) == staged_alignment &&
    staged_head_elements * sizeof(u16) % staged_alignment == 0 &&
    pair_value_channels == pair_value_swizzle && sizeof(PairPayload) % 1024 == 0 &&
    offsetof(PairPayload, key) % 128 == 0 && offsetof(PairPayload, value) % 1024 == 0 &&
    offsetof(PairPayload, key_scales) % 128 == 0 &&
    offsetof(PairPayload, value_scales) % 128 == 0 && offsetof(PairTile, raw) % 1024 == 0 &&
    offsetof(PairTile, key) % 1024 == 0 && offsetof(PairTile, value) % 1024 == 0 &&
    offsetof(PairTile, probability) % 1024 == 0 &&
    offsetof(TmemPipelineTile, raw) % alignof(FlashPayload) == 0 &&
    offsetof(TmemPipelineTile, key) % 1024 == 0 && offsetof(TmemPipelineTile, value) % 1024 == 0 &&
    offsetof(TmemPipelineTile, probability) % 1024 == 0 &&
    pipeline_query_rows % pipeline_rows == 0 && sizeof(TmemPipelineTile) == sizeof(TmemFlashTile) &&
    offsetof(StagedPairTile, key) % 1024 == 0 && offsetof(StagedPairTile, value) % 1024 == 0 &&
    offsetof(StagedPairTile, probability) % 1024 == 0 &&
    offsetof(StagedSingleTile, key) % 1024 == 0 && offsetof(StagedSingleTile, value) % 1024 == 0 &&
    offsetof(StagedPageTile, key) % 1024 == 0 && offsetof(StagedPageTile, value) % 1024 == 0 &&
    sizeof(StagedPageTile) == sizeof(StagedSingleTile));
struct TmemRows {
    int row{}, head{}, count = flash_rows;
};
struct TmemWait {
    Word barrier, phase;
};
struct TmemScore {
    Word row_address{};
    int member{}, visible{};
    Word score_column = tmem_scores, probability_column = 0;
};
struct TmemKey {
    Word mma{}, score_column = tmem_scores;
    int key_slot = -1;
};
struct TmemBarriers {
    Word copy, mma;
};
struct TmemCorrection {
    Word row_address;
    float history;
};
struct TmemSoftmaxChunk {
    Word row_address{};
    int position{}, first{};
    Word score_column = tmem_scores;
    int member = static_cast<int>(threadIdx.x);
};
struct StagedPlanes {
    u16 *keys, *values;
    int* invalid;
};
__device__ Word tmem_smem(const void* p);
template <int M = flash_queries, int W = tmem_threads / 32, typename T>
__device__ void tmem_stage_query(T& t, Attention r, TmemRows rows);
template <bool Mn = false> __device__ u64 tmem_descriptor(const void* p);
template <bool P = false> __device__ void tmem_commit(Word bar);
__device__ void tmem_mma_wait(TmemWait w);
__device__ void tmem_copy_wait(TmemWait w);
__device__ void pipeline_init(ull& bar, Word arr);
__device__ void tmem_load(Word p, float (&v)[32]);
__device__ void tmem_store(Word p, const float (&v)[32]);
__device__ void tmem_alloc(Word* p, int cols);
__device__ void tmem_free(const Word* p, int cols);
template <bool H, bool O, bool TP = false, typename P>
__device__ float tmem_probabilities(P& pt, TmemScore in, FlashSoftmax& st);
template <bool P = false, bool S = false, int M = flash_queries, typename T>
__device__ void tmem_query_key(T& t, TmemKey key);
template <bool P = false, int M = flash_queries, typename Pr, typename V>
__device__ void tmem_probability_value(Word tmem, const Pr& p, const V& v, Word mma, bool h);
template <bool P = false, bool S = false, typename T>
__device__ void tmem_initialize(T& t, int w, TmemBarriers b);
__device__ void tmem_correct_output(TmemCorrection c);
template <bool O, typename P>
__device__ float tmem_softmax_chunk(P& p, TmemSoftmaxChunk c, FlashSoftmax& st);
template <bool Pk = false>
__device__ void tmem_store_output(Word ra, FlashSoftmax st, Attention r, TmemRows rows,
                                  int m = static_cast<int>(threadIdx.x));
__device__ void pair_arrive(Word ready);
template <typename T> __device__ void pair_repair(T& t, Attention r, int row, int head);
template <int B, int N, int L> __device__ void pair_publish(Word ready);
template <bool S = false, typename T> __device__ void pair_issue_mmas(T& t, int end);
template <typename T> __device__ void tmem_repair_ordered(const T& t, Attention r, TmemRows rows);
__device__ int tmem_swizzled(int row, int ch);
__device__ void tmem_decode(u16* dst, uint4 pay, int sc, bool& bad);
__device__ void tmem_decode_scaled(u16* dst, uint4 pay, int sc, bool& bad);
template <bool K>
__device__ void pair_decode_tail(u16* o, const Mxfp8KvCache& c, int pg, int t, int kh, int ch,
                                 bool& bad);
template <int N, bool P = false>
__global__ void pair_predecode(__grid_constant__ GridStagedRequests<N> r, StagedPlanes pl);
template <bool PP, int N>
__launch_bounds__(N > 1 ? staged_compact_threads : pair_threads,
                  1) __attribute__((cluster_dims(2, 1, 1)))
__global__ void tmem_staged_pair_attention(__grid_constant__ GridStagedRequests<N> r,
                                           __grid_constant__ GridStagedPairMaps m, const int* inv);
template <int N>
__global__ __launch_bounds__(256, 1) void tmem_staged_single_attention(
    __grid_constant__ GridStagedRequests<N> r, __grid_constant__ GridStagedPairMaps m,
    const int* inv);
template <int N, bool L = false>
__global__
__launch_bounds__(256, 1) void tmem_staged_page_attention(__grid_constant__ GridStagedRequests<N> r,
                                                          __grid_constant__ GridStagedPairMaps m,
                                                          const int* inv);
OptErr prepare_flash_kernel(const void* k, std::size_t dyn, const cudaDeviceProp& p, bool a);
OptErr validate_paired_request(const Attention& r, Mxfp8PageTable pages, int rows = flash_chunk);
cudaLaunchConfig_t paired_config(std::size_t shared, int hp, CuSt st);
OptErr prepare_paired_kernel(const void* k, const cudaLaunchConfig_t& cfg);
CuErr consume_prefill_submission(CuErr st);
}
