#pragma once
#include "sglang/mxfp8_gqa.h"
#include "sglang/text/gqa/device_geometry.cuh"
#include "sglang/text/prefill_attn_sm100.h"
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <optional>
namespace sglang {
namespace decoder {
OptErr launch_batched_ragged_tmem(const PagedPrefillSequence* s, int count, CuSt st);
}
OptErr launch_tmem_prefill(Mxfp8KvCache c, Mxfp8PageTable p, int pos, const CuBf16* q, CuBf16* o,
                           CuSt st, int rows);
OptErr launch_paired_tmem_prefill(Mxfp8KvCache c, Mxfp8PageTable p, int pos, const CuBf16* q,
                                  CuBf16* o, CuSt st);
OptErr launch_staged_tmem_prefill(Mxfp8KvCache c, Mxfp8PageTable p, int pos, const CuBf16* q,
                                  CuBf16* o, CuSt st, decoder::PairedPrefillScratch sc);
namespace gqa_prefill {
using Bf16 = CuBf16;
using Word = unsigned int;
inline constexpr int channels = mxfp8_head_dim, ratio = mxfp8_query_heads / mxfp8_kv_heads,
                     ordered_heads = 2, keys_per_tile = 32, flash_vector_elements = 16,
                     flash_token_lanes = channels / flash_vector_elements, flash_rows = 64,
                     flash_queries = flash_rows * ordered_heads, flash_keys = 64,
                     flash_chunk = 1024, flash_wide_rows = 88, flash_short_rows = 32,
                     flash_medium_rows = 48, paged_batch_sequences = 32,
                     head_pairs = mxfp8_query_heads / ordered_heads, min_flash_rows = 144,
                     default_ragged_min_position = 8192, max_multirow_visible_tokens = 32768;
inline constexpr Word warp_mask = 0xffffffffU;
inline constexpr float softmax_scale = 1.0F / 16.0F;
static_assert(channels == 256 && ratio == 6 && mxfp8_page_size % keys_per_tile == 0 &&
              keys_per_tile == mxfp8_group_size && ratio % ordered_heads == 0 &&
              mxfp8_page_size % flash_keys == 0);
template <typename Real, int Heads = ordered_heads> struct OrderedTile {
    Real scores[Heads][keys_per_tile], history_weight[Heads][keys_per_tile],
        token_weight[Heads][keys_per_tile], denominator[Heads];
};
struct OrderedScratch {
    OrderedTile<float> ordered;
    OrderedTile<double> wide;
};
struct Attention {
    Mxfp8KvCache cache;
    const std::int32_t* pages{};
    int position{};
    const Bf16* queries{};
    Bf16* output{};
};
using gqa_device::payload_offset;
using gqa_device::scale_offset;
template <int Tokens> struct PrefillPayload {
    alignas(16) std::uint8_t key[Tokens][channels], value[Tokens][channels];
    alignas(8) std::uint8_t key_scale[Tokens][mxfp8_groups], value_scale[Tokens][mxfp8_groups];
};
struct PagedAttentionBatch {
    Attention requests[paged_batch_sequences];
    int rows[paged_batch_sequences]{}, tile_end[paged_batch_sequences]{}, count{};
    __device__ int locate(int tile) const;
    __device__ int row(int tile, int index, int tile_rows) const;
};
struct FlashSoftmax {
    float maximum, mass;
};
struct PrefetchRange {
    int first, visible;
};
struct WarpLane {
    int warp, lane;
};
struct PrefillQuery {
    int row, head;
};
__device__ std::size_t row_offset(int qh, int row, int head);
template <int Tokens, int Threads>
__device__ void prefetch_payload(PrefillPayload<Tokens>& raw, Attention r, PrefetchRange rng,
                                 int kvh);
__device__ float ordered_decode(gqa_device::Mxfp8Element e);
template <typename Real> __device__ Real ordered_prefix(Real p, int lane);
template <int Heads> __device__ int score_recovery_mask(WarpLane c, bool inv);
template <typename Real, bool recover_scores = false>
__device__ int ordered_attention(OrderedTile<Real>& s, Attention r, PrefillQuery q, int inv = 0);
#ifdef __NVCC__
    #if defined(__CUDA_ARCH_FEAT_SM100_ALL) ||                                                     \
        (defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ == 1000)
constexpr int recover_wide_max_registers = 128;
    #else
constexpr int recover_wide_max_registers = 64;
    #endif
__device__ __noinline__ __local_maxnreg__(recover_wide_max_registers) void recover_wide(
    OrderedTile<double>& s, Attention r, int row, int head, int inv);
#else
__device__ __noinline__ void recover_wide(OrderedTile<double>& s, Attention r, int row, int head,
                                          int inv);
#endif
__device__ void protected_attention(OrderedScratch& s, Attention r, int row, int head);
template <bool CommonScale>
__device__ void flash_store_vector(std::uint16_t* dst, uint4 pay, int sc, bool& bad);
bool raw_pipeline_before_flash(Mxfp8KvCache c, int rows, int vis);
bool default_ragged_prefill(Mxfp8KvCache c, int pos, int rows);
int long_flash_tile_rows(int rows, int tph);
OptErr flash_setup_error(CuErr st, bool unavail);
bool paired_kernel_unavailable(CuErr st);
bool valid_paged_prefill_sequence(const decoder::PagedPrefillSequence& sq, int min_r, int max_v);
bool default_ragged_prefill_tail(const decoder::PagedPrefillSequence& sq, int max_v);
OptErr launch_flash_prefill(Attention r, int rows, CuSt st);
}
}
