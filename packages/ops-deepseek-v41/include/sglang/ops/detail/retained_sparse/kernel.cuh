#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cutlass/bfloat16.h>
#include <cutlass/fast_math.h>
#include <cutlass/float8.h>
#include <utility>
#include "sglang/ops/detail/mega_prefill_intrinsics.cuh"
namespace sglang::deepseek_v41::retained_sparse::core {
using bf16 = cutlass::bfloat16_t;
using fp8_e4m3 = cutlass::float_e4m3_t;
using cutlass::arch::fence_barrier_init;
using cutlass::arch::fence_view_async_shared;
using cutlass::arch::NamedBarrier;
using ku::transac_bar_t;
using QueryScoreLayout = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_INTER_Atom<bf16>{},
                        cute::Shape<cute::_64, cute::_64>{}, cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));
using KeyLayout = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<bf16>{},
                        cute::Shape<cute::_128, cute::_256>{}, cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));
using ValueLayout = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_MN_SW128_Atom<bf16>{},
                        cute::Shape<cute::_512, cute::_64>{}, cute::Step<cute::_2, cute::_1>{}),
    cute::Shape<cute::_1, cute::_1>{}));
using DecodeLayout = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<bf16>{},
                        cute::Shape<cute::_64, cute::_512>{}, cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));
struct Params {
    int s_q;
    int num_blocks;
    int extra_num_blocks;
    int page_block_size;
    int extra_page_block_size;
    int topk;
    float sm_scale_div_log2;
    const bf16* q;
    const bf16* kv;
    const bf16* extra_kv;
    const int* indices;
    const int* extra_indices;
    const float* attn_sink;
    const int64_t* token_positions;
    const float* cos_sin_cache;
    float* lse;
    fp8_e4m3* out_fp8;
    uint32_t* out_sf;
    int stride_q_s_q;
    int stride_kv_block;
    int stride_extra_kv_block;
    int stride_indices_s_q;
    int stride_extra_indices_s_q;
    uint32_t stride_out_sf_wv_group;
    uint32_t stride_out_sf_head_dim;
    cudaStream_t stream;
};
struct TMAParams {
    CUtensorMap window;
    CUtensorMap compressed;
};
struct AuxParams {
    cutlass::FastDivmod fast_divmod_page_block_size;
    cutlass::FastDivmod fast_divmod_extra_page_block_size;
};
struct RingBufferState {
    uint32_t cur_block_idx = 0;
    __device__ void update();
    __device__ std::pair<uint32_t, bool> get(uint32_t stages) const;
};
enum class ModelType { V41, V41_FP4 };
template <ModelType Type> struct KVFormat {
    static constexpr bool IS_FP4 = Type == ModelType::V41_FP4;
    static constexpr uint32_t QUANT_DIMS = 512;
    static constexpr uint32_t QUANT_BYTES = IS_FP4 ? 256 : 512;
    static constexpr uint32_t QUANT_TILE_SIZE = IS_FP4 ? 16 : 32;
    static constexpr uint32_t CHUNK_ELEMS = IS_FP4 ? 32 : 16;
    static constexpr uint32_t NUM_QUANT_CHUNKS_PER_ROW = QUANT_BYTES / 16;
    static constexpr uint32_t NUM_QUANT_CHUNKS_PER_LANE = NUM_QUANT_CHUNKS_PER_ROW / 4;
    static constexpr uint32_t NUM_SCALES_EACH_TOKEN = QUANT_DIMS / QUANT_TILE_SIZE;
    static constexpr uint32_t RAW_TOKEN_SMEM_STRIDE = IS_FP4 ? 304 : 528;
    static constexpr uint32_t SCALE_OFFSET = QUANT_BYTES;
    static constexpr uint32_t BYTES_PER_TOKEN = QUANT_BYTES + NUM_SCALES_EACH_TOKEN;
};
struct Kernel {
    static constexpr uint32_t H_Q = 64;
    static constexpr uint32_t D_QK = 512;
    static constexpr uint32_t D_VO = D_QK;
    static constexpr uint32_t D_ROPE = 64;
    static constexpr uint32_t B_TOPK = 64;
    static constexpr uint32_t WINDOW_BLOCKS = 2;
    static constexpr uint32_t COMPRESSED_KEYS = 512;
    static constexpr uint32_t NUM_KV_BLOCKS = WINDOW_BLOCKS + (COMPRESSED_KEYS / B_TOPK);
    static constexpr uint32_t WV_GROUP_SIZE = 8;
    static constexpr uint32_t O_QUANT_TILE_SIZE = 32;
    static constexpr uint32_t FOLD_FACTOR = 128 / H_Q;
    static constexpr uint32_t NUM_MRGEMM_RAILS = 2;
    static constexpr uint32_t NUM_P_ELEMS_PER_THREAD = H_Q * B_TOPK / 128;
    static constexpr uint32_t NUM_THREADS = 512;
    static constexpr uint32_t NUM_WORKING_THREADS = 128 + 128 + 1 + 1 + 32 + 128 + 32;
    static constexpr uint32_t NUM_KV_SLOTS = 3;
    static constexpr uint32_t NUM_INDICES_BUFS = 4;
    static constexpr uint32_t NUM_RAW_BARS = 2;
    static constexpr uint32_t NUM_P_BUFS = 2;
    static constexpr uint32_t WG0_REGS = 184;
    static constexpr uint32_t WG1_REGS = 128;
    static constexpr uint32_t WG2_REGS = 72;
    static constexpr uint32_t WG3_REGS = 128;
    static constexpr uint32_t RAW_KV_GROUP_BYTES = 2176;
    using OrigKVFormat = KVFormat<ModelType::V41>;
    using ExtraKVFormat = KVFormat<ModelType::V41_FP4>;
    struct tmem_cols {
        static constexpr uint32_t O = 0;
        static constexpr uint32_t Q = O + (D_VO / FOLD_FACTOR);
        static constexpr uint32_t P_0 = Q + (D_QK / NUM_MRGEMM_RAILS / 2);
        static constexpr uint32_t P_1 = P_0 + (B_TOPK * NUM_MRGEMM_RAILS / FOLD_FACTOR);
        __device__ static uint32_t get_p(uint32_t p_buf_idx);
    };
    struct barrier_ids {
        static constexpr int WG0_SYNC = 0;
        static constexpr int WG3_WARP02_SYNC = 2;
        static constexpr int WG3_WARP13_SYNC = 3;
        static constexpr int WG1_DEQUANT_SYNC = 7;
    };
    struct SharedMemoryPlan {
        alignas(1024) bf16 kv_slots[NUM_KV_SLOTS][B_TOPK * D_QK];
        alignas(1024) bf16 s[H_Q * B_TOPK];
        alignas(1024) float p_exchange_buf[4][32 * NUM_P_ELEMS_PER_THREAD];
        alignas(1024) uint8_t is_k_valid[NUM_INDICES_BUFS][B_TOPK / 8];
        alignas(16) int decode_tma_coords[NUM_INDICES_BUFS][B_TOPK];
        float rowwise_max_buf[128];
        float rowwise_mi_buf[H_Q];
        float rowwise_li_buf[128];
        transac_bar_t bar_kv_slot_full[NUM_KV_SLOTS];
        transac_bar_t bar_kv_slot_empty[NUM_KV_SLOTS];
        transac_bar_t bar_indices_full[NUM_INDICES_BUFS];
        transac_bar_t bar_indices_empty[NUM_INDICES_BUFS];
        transac_bar_t bar_tQ_empty;
        transac_bar_t bar_tQ_full;
        transac_bar_t bar_tO_empty;
        transac_bar_t bar_tO_full;
        transac_bar_t bar_tP_full[NUM_P_BUFS];
        transac_bar_t bar_SO_full;
        transac_bar_t bar_SO_empty;
        transac_bar_t bar_clc_full;
        transac_bar_t bar_clc_empty;
        transac_bar_t bar_li_mi_full;
        transac_bar_t bar_li_mi_empty;
        transac_bar_t bar_raw_kv_full[NUM_RAW_BARS];
        transac_bar_t bar_wg1_past_raw[NUM_RAW_BARS];
        ku::CLCResponseObj clc_response_obj;
        alignas(16) uint32_t tmem_start_addr[1];
    };
};
struct RetainedWork : Kernel {
    const Params* params;
    const TMAParams* tma_params;
    const AuxParams* aux_params;
    SharedMemoryPlan* smem;
    uint32_t warp_idx;
    uint32_t idx_in_warpgroup;
    uint32_t lane_idx;
    struct OuterloopArgs {
        bool is_valid;
        uint32_t s_q_idx;
        uint32_t job_idx_mod_2;
    };
    struct Rotary {
        float cos;
        float sin;
    };
    __device__ static OuterloopArgs get_first_job();
    __device__ OuterloopArgs get_next_job(const OuterloopArgs& cur_args) const;
    __device__ void initialize() const;
    __device__ Rotary load_query(const OuterloopArgs& cur_job, uint32_t rail) const;
    __device__ void pack_tile(const OuterloopArgs& cur_job, uint32_t mma_atom_idx,
                              uint32_t tile_idx, float* output, float output_scale,
                              Rotary rotary) const;
    __device__ void store_output(const OuterloopArgs& cur_job, bool is_last_job,
                                 Rotary rotary) const;
    __device__ void query_and_output() const;
    __device__ void normalize_job(const OuterloopArgs& cur_job, uint32_t local_warp_idx,
                                  bf16* sS_base, RingBufferState& rs) const;
    __device__ void normalize() const;
    __device__ void mma() const;
    __device__ void schedule() const;
    __device__ void metadata() const;
    __device__ void gather() const;
    __device__ void dequantize() const;
};
__device__ float reduce_max32(const float* p, bool do_abs);
cudaError_t run_retained_kernel(const Params& params);
}
