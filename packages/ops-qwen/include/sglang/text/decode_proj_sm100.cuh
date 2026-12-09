#pragma once
#include "sglang/ops/text_types.h"
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
namespace sglang::decode_proj {
inline constexpr int warp_size = 32, tile_rows = 128, tile_cols = 64, stages = 8,
                     consumer_warps = tile_rows / warp_size, mma_warp = consumer_warps,
                     copy_warp = consumer_warps + 1, threads = (consumer_warps + 2) * warp_size,
                     max_splits = 8, weight_bytes = tile_rows * 128, bf16_chunk_elements = 64,
                     bf16_small_columns = 16;
template <int Columns> inline constexpr int stage_bytes = weight_bytes + (Columns * 128);
int bf16_columns(int rows);
template <int Slots> struct DecodePipeline {
    unsigned long long copy_ready[Slots], copy_empty[Slots], accum_ready[Slots], accum_empty[Slots];
    unsigned tmem;
};
using Pipeline = DecodePipeline<stages>;
struct TileCoordinate {
    int column, row;
};
struct TileOperands {
    const CUtensorMap *weight, *activation;
};
struct TileWork {
    int weight_row, activation_row, first, count;
};
template <int Required, int Capacity, bool Fits = (Capacity >= Required)>
inline constexpr int tmem_capacity = tmem_capacity<Required, Capacity * 2>;
template <int Required, int Capacity>
inline constexpr int tmem_capacity<Required, Capacity, true> = Capacity;
template <int Columns, int Slots>
inline constexpr int tmem_columns = tmem_capacity<Columns * Slots, 32>;
template <int Columns>
inline constexpr unsigned fp8_instruction =
    ((static_cast<unsigned>(tile_rows) / 16) << 24) | ((static_cast<unsigned>(Columns) / 8) << 17) |
    (1U << 4);
template <int Columns>
inline constexpr unsigned bf16_instruction = fp8_instruction<Columns> | (1U << 10) | (1U << 7);
__device__ unsigned shared_address(const void* p);
__device__ void init_barrier(unsigned long long* b, int a);
__device__ void wait_barrier(const unsigned long long* b, unsigned ph);
__device__ void expect_bytes(unsigned long long* b, unsigned bytes);
__device__ void commit_mma(unsigned long long* b);
__device__ void copy_tile(const CUtensorMap* m, unsigned sh, unsigned long long* b,
                          TileCoordinate c);
__device__ std::uint64_t matrix_desc(unsigned s);
__device__ void fence_after_sync();
__device__ void fence_before_sync();
__device__ void allocate_tmem(unsigned* a, int cols);
__device__ void free_tmem(const unsigned* a, int cols);
template <int C, int A = 0, int S> __device__ void allocate_tmem(DecodePipeline<S>& p);
template <int C, int A = 0, int S> __device__ void free_tmem(const DecodePipeline<S>& p);
template <bool PS = false, int S> __device__ void init_pipeline(DecodePipeline<S>& p);
__device__ void load_tmem16(unsigned src, unsigned* out);
__device__ void load_tmem8(unsigned src, unsigned* out);
__device__ float load_tmem1(unsigned src);
__device__ void wait_dependencies();
__device__ void consumer_sync();
__device__ void release_slot(unsigned long long* b);
template <int E, int C, bool PS = false, int S>
__device__ void produce(DecodePipeline<S>& p, unsigned sh, TileOperands op, TileWork w);
template <unsigned I, bool PS, int C, int S>
__device__ void multiply(unsigned sh, DecodePipeline<S>& p, int n);
template <int C, int S = stages>
__device__ void bf16_tile(DecodePipeline<S>& p, unsigned char* t, const CUtensorMap* w,
                          const CUtensorMap* x, int wr, int ar, int first, int n, int act,
                          float (&res)[C]);
template <int C, int S>
__device__ void bf16_tile_scatter(DecodePipeline<S>& p, unsigned char* t, const CUtensorMap* w,
                                  const CUtensorMap* x, int rb, int n, int act, float (&res)[C]);
__device__ void cluster_sync();
__device__ void reduce_store(const float* pt, int sp, int act, int rb, int ow, CuBf16* const* o);
template <int C>
__device__ void store_result(const float (&res)[C], float* pt, int sp, int act, int rb, int ow,
                             CuBf16* const* o);
template <int C>
__device__ void store_result(const float (&res)[C], float* pt, int sp, int act, int rb, int ow,
                             int ar, CuBf16* o);
}
