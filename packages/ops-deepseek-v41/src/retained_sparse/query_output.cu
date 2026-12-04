#include "sglang/ops/detail/retained_sparse/work.cuh"
#include <cute/tensor.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <math_constants.h>

namespace sglang::deepseek_v41::retained_sparse::core {

using namespace cute;

template <int NUM_ELEMS_PER_THREAD, bool DO_ABS = false>
static __device__ __forceinline__ float get_max(const float p[NUM_ELEMS_PER_THREAD]) {

    float local_max0 = -CUDART_INF_F;
    float local_max1 = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < NUM_ELEMS_PER_THREAD / 2; ++i) {
        float t = p[i];
        if constexpr (DO_ABS)
            t = fabsf(t);
        local_max0 = max(local_max0, t);
    }
#pragma unroll
    for (int i = 0; i < NUM_ELEMS_PER_THREAD - (NUM_ELEMS_PER_THREAD / 2); ++i) {
        float t = p[i + (NUM_ELEMS_PER_THREAD / 2)];
        if constexpr (DO_ABS)
            t = fabsf(t);
        local_max1 = max(local_max1, t);
    }
    return max(local_max0, local_max1);
}

static __device__ void load_tmem_max_abs(uint32_t address, float* values, float& max_abs) {
    auto* data = reinterpret_cast<uint32_t*>(values);
    asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x32.max.abs.NaN.f32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
                 "%32, [%33];"
                 : "=r"(data[0]), "=r"(data[1]), "=r"(data[2]), "=r"(data[3]), "=r"(data[4]),
                   "=r"(data[5]), "=r"(data[6]), "=r"(data[7]), "=r"(data[8]), "=r"(data[9]),
                   "=r"(data[10]), "=r"(data[11]), "=r"(data[12]), "=r"(data[13]), "=r"(data[14]),
                   "=r"(data[15]), "=r"(data[16]), "=r"(data[17]), "=r"(data[18]), "=r"(data[19]),
                   "=r"(data[20]), "=r"(data[21]), "=r"(data[22]), "=r"(data[23]), "=r"(data[24]),
                   "=r"(data[25]), "=r"(data[26]), "=r"(data[27]), "=r"(data[28]), "=r"(data[29]),
                   "=r"(data[30]), "=r"(data[31]), "=f"(max_abs)
                 : "r"(address));
}

static __device__ __forceinline__ void arrive_barrier(transac_bar_t& bar) {
    bar.arrive();
}
static __device__ __forceinline__ void umma_barrier(transac_bar_t& bar) {
    ku::umma_arrive_noelect(bar);
}

static constexpr float O_QUANT_CLAMP_MIN_VALUE = 1e-4;

#ifdef KERUTILS_ENABLE_SM103A
static constexpr bool IS_TMEM_LD_WITH_RED_AVAILABLE = true;
#else
static constexpr bool IS_TMEM_LD_WITH_RED_AVAILABLE = false;
#endif

static __device__
__forceinline__ float2 apply_rope(const float2& x, const float& cur_cos, const float& cur_sin) {
    float2 a = {x.x, x.x};
    float2 b = {cur_cos, cur_sin};
    float2 c = {-x.y * cur_sin, +x.y * cur_cos};
    float2 y = ku::float2_fma(a, b, c);
    return y;
}

__device__ RetainedWork::Rotary RetainedWork::load_query(const OuterloopArgs& cur_job,
                                                         uint32_t rail) const {
    static constexpr uint32_t NUM_CACHED_Q_BF16_PER_THREAD = D_QK / NUM_MRGEMM_RAILS;
    static constexpr uint32_t NUM_BF16_PER_LOAD = 256 / 16;
    alignas(32) bf16 cached_q[NUM_CACHED_Q_BF16_PER_THREAD];

    int64_t cur_q_position = __ldg(params->token_positions + cur_job.s_q_idx);
    const Rotary rotary{
        __ldg(params->cos_sin_cache + (cur_q_position * D_ROPE) + lane_idx),
        __ldg(params->cos_sin_cache + (cur_q_position * D_ROPE) + (D_ROPE / 2) + lane_idx),
    };

    const bf16* q_token_base =
        params->q + (static_cast<uint64_t>(cur_job.s_q_idx) * params->stride_q_s_q);

    static constexpr uint32_t TILE_SIZE = 64;

    uint32_t q_load_dep = 0;
    const uint32_t q_zero = static_cast<uint32_t>(params->topk) >> 31;
#pragma unroll
    for (uint32_t local_tile_idx = 3; local_tile_idx != 0xFFFFFFFF; --local_tile_idx) {

        uint32_t tile_idx =
            CLUSTER_SIZE == 1 ? (local_tile_idx * 2) + rail : (rail * 4) + local_tile_idx;
        auto* cached_tile = cached_q + (size_t{local_tile_idx} * TILE_SIZE);
#pragma unroll
        for (uint32_t i = 0; i < TILE_SIZE / NUM_BF16_PER_LOAD; ++i) {
            uint32_t h_q_idx = idx_in_warpgroup % H_Q_PER_CTA;
            uint32_t d_q_idx = (tile_idx * TILE_SIZE) + (i * NUM_BF16_PER_LOAD);
            const auto* input = q_token_base + (size_t{h_q_idx} * NUM_BF16_PER_LOAD) +
                                (size_t{d_q_idx} * H_Q) + q_load_dep;
            auto* output = cached_tile + (size_t{i} * NUM_BF16_PER_LOAD);
            *reinterpret_cast<ku::Words256*>(output) = ku::ld_global_256(input);
        }
        {
            uint32_t tile_words = 0;
#pragma unroll
            for (uint32_t i = 0; i < TILE_SIZE / NUM_BF16_PER_LOAD; ++i) {
                tile_words ^= *reinterpret_cast<const uint32_t*>(
                    cached_tile + (size_t{i} * NUM_BF16_PER_LOAD) + NUM_BF16_PER_LOAD - 2);
            }
            q_load_dep = tile_words & q_zero;
        }

        if (local_tile_idx == 3 && tile_idx == (D_VO / TILE_SIZE) - 1) {
#pragma unroll
            for (uint32_t j = 0; j < TILE_SIZE; j += 2) {
                const auto x =
                    __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(cached_tile + j));
                const auto src_lane = static_cast<int>(j / 2);
                float cur_cos = __shfl_sync(0xFFFFFFFF, rotary.cos, src_lane);
                float cur_sin = __shfl_sync(0xFFFFFFFF, rotary.sin, src_lane);
                float2 y = apply_rope(x, cur_cos, cur_sin);
                *reinterpret_cast<nv_bfloat162*>(cached_tile + j) =
                    nv_bfloat162{__float2bfloat16_rn(y.x), __float2bfloat16_rn(y.y)};
            }
        }
    }

    smem->bar_tQ_empty.wait(cur_job.job_idx_mod_2 ^ 1);
    ku::tcgen05_after_thread_sync();

    static constexpr uint32_t NUM_CACHED_UINT32 = NUM_CACHED_Q_BF16_PER_THREAD / 2;
    ku::tmem_st_32dp32b64x(tmem_cols::Q, cached_q);
    ku::tmem_st_32dp32b64x(tmem_cols::Q + (NUM_CACHED_UINT32 / 2), cached_q + NUM_CACHED_UINT32);
    cutlass::arch::fence_view_async_tmem_store();

    ku::tcgen05_before_thread_sync();
    arrive_barrier(smem->bar_tQ_full);
    return rotary;
}

__device__ void RetainedWork::pack_tile(const OuterloopArgs& cur_job, uint32_t mma_atom_idx,
                                        uint32_t epilogue_tile_idx_in_atom, float* output,
                                        float output_scale, float reduced, Rotary rotary) const {
    static constexpr uint32_t MMA_ATOM_N = 256;
    static constexpr uint32_t NUM_MMA_ATOMS = D_VO / MMA_ATOM_N;
    static constexpr uint32_t NUM_O_TMEM_COLS_PER_ATOM = MMA_ATOM_N / FOLD_FACTOR;
    static constexpr uint32_t EPILOGUE_TILE_SIZE = O_QUANT_TILE_SIZE;
    static constexpr uint32_t NUM_EPILOGUE_TILES_PER_ATOM =
        NUM_O_TMEM_COLS_PER_ATOM / EPILOGUE_TILE_SIZE;
    static_assert(NUM_O_TMEM_COLS_PER_ATOM % EPILOGUE_TILE_SIZE == 0);

    static constexpr uint32_t OUTPUT_SAVE_AS_SCALE_GRAN = 32;
    static_assert(EPILOGUE_TILE_SIZE == OUTPUT_SAVE_AS_SCALE_GRAN,
                  "one tile = one 32 B output store + one sf byte");
    uint32_t head_idx = idx_in_warpgroup % H_Q_PER_CTA;
    uint32_t wv_group_idx = head_idx / WV_GROUP_SIZE;
    uint32_t head_idx_in_wv_group = head_idx % WV_GROUP_SIZE;
    static_assert(D_ROPE % EPILOGUE_TILE_SIZE == 0);
    static_assert(D_ROPE / EPILOGUE_TILE_SIZE == 2 && NUM_EPILOGUE_TILES_PER_ATOM >= 2);
    const bool should_perform_rope =
        mma_atom_idx + 1 == NUM_MMA_ATOMS &&
        epilogue_tile_idx_in_atom >= NUM_EPILOGUE_TILES_PER_ATOM - (D_ROPE / EPILOGUE_TILE_SIZE) &&
        warp_idx >= (FOLD_FACTOR - 1) * (H_Q_PER_CTA / 32);
    {
        if (should_perform_rope) {
#pragma unroll
            for (uint32_t j = 0; j < EPILOGUE_TILE_SIZE; j += 2) {
                float2 x = *reinterpret_cast<float2*>(output + j);
                uint32_t src_lane =
                    (j / 2) + (epilogue_tile_idx_in_atom + 1 == NUM_EPILOGUE_TILES_PER_ATOM
                                   ? EPILOGUE_TILE_SIZE / 2
                                   : 0);
                float cur_cos = __shfl_sync(0xFFFFFFFF, rotary.cos, static_cast<int>(src_lane));
                float cur_sin = __shfl_sync(0xFFFFFFFF, rotary.sin, static_cast<int>(src_lane));
                float2 y = apply_rope(x, cur_cos, cur_sin);
                *reinterpret_cast<float2*>(output + j) = y;
            }
        }
    }

    float output_abs_max = (!IS_TMEM_LD_WITH_RED_AVAILABLE || should_perform_rope
                                ? get_max<EPILOGUE_TILE_SIZE, true>(output)
                                : reduced) *
                           output_scale;
    output_abs_max = max(O_QUANT_CLAMP_MIN_VALUE, output_abs_max);
    float sf = output_abs_max / 448.0F;
    uint32_t sf_as_uint32 = *reinterpret_cast<uint32_t*>(&sf);
    uint32_t exp_sf = static_cast<int32_t>((sf_as_uint32 - 1) >> 23) + (1 - 127);
    uint32_t sf_inv_as_uint32 = (127 - exp_sf) << 23;
    float sf_inv = *reinterpret_cast<float*>(&sf_inv_as_uint32);
    float cur_multiplier = output_scale * sf_inv;
    auto cur_multiplier_float2 = float2(cur_multiplier, cur_multiplier);

    alignas(32) fp8_e4m3 tile_fp8[EPILOGUE_TILE_SIZE];
#pragma unroll
    for (uint32_t j = 0; j < EPILOGUE_TILE_SIZE; j += 2) {
        float2 x = *reinterpret_cast<float2*>(output + j);
        x = ku::float2_mul(x, cur_multiplier_float2);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(tile_fp8 + j) =
            __nv_cvt_float2_to_fp8x2(x, __NV_SATFINITE, __nv_fp8_interpretation_t::__NV_E4M3);
    }

    uint32_t head_dim_idx_base =
        CLUSTER_SIZE == 1 ? (mma_atom_idx * MMA_ATOM_N) +
                                ((warp_idx / (H_Q_PER_CTA / 32)) * (MMA_ATOM_N / FOLD_FACTOR))
                          : (mma_atom_idx * NUM_O_TMEM_COLS_PER_ATOM) +
                                ((warp_idx / (H_Q_PER_CTA / 32)) * MMA_ATOM_N);
    uint32_t head_dim_idx = head_dim_idx_base + (epilogue_tile_idx_in_atom * EPILOGUE_TILE_SIZE);
    uint32_t sf_block_idx =
        head_idx_in_wv_group + ((head_dim_idx / OUTPUT_SAVE_AS_SCALE_GRAN) * WV_GROUP_SIZE);
    auto* scales = params->out_sf + cur_job.s_q_idx +
                   (size_t{wv_group_idx} * params->stride_out_sf_wv_group) +
                   (size_t{sf_block_idx / 4} * params->stride_out_sf_head_dim);
    reinterpret_cast<uint8_t*>(scales)[sf_block_idx % 4] = static_cast<uint8_t>(exp_sf + 127);
    const auto row_offset = static_cast<uint64_t>(cur_job.s_q_idx) * H_Q * D_VO;
    auto* target = params->out_fp8 + row_offset + (size_t{wv_group_idx} * WV_GROUP_SIZE * D_VO) +
                   (size_t{head_idx_in_wv_group} * 32) + (size_t{head_dim_idx} * WV_GROUP_SIZE);
    ku::st_global_256(target, *reinterpret_cast<ku::Words256*>(tile_fp8));
}

__device__ void RetainedWork::store_output(const OuterloopArgs& cur_job, bool is_last_job,
                                           Rotary rotary) const {
    smem->bar_li_mi_full.wait(cur_job.job_idx_mod_2);
    float mi = smem->rowwise_mi_buf[idx_in_warpgroup % H_Q_PER_CTA];

    float li = smem->rowwise_li_buf[idx_in_warpgroup] + smem->rowwise_li_buf[idx_in_warpgroup ^ 64];
    smem->bar_li_mi_empty.arrive();

    if (idx_in_warpgroup < H_Q_PER_CTA) {
        uint32_t global_index = (cur_job.s_q_idx * H_Q) + idx_in_warpgroup;
        float cur_lse = fmaf(mi, CUDART_LN2_F, logf(li));
        cur_lse = cur_lse == -CUDART_INF_F ? +CUDART_INF_F : cur_lse;
        params->lse[global_index] = cur_lse;
    }

    float attn_sink =
        (params->attn_sink == nullptr)
            ? -CUDART_INF_F
            : __ldg(params->attn_sink + (idx_in_warpgroup % H_Q_PER_CTA)) * CUDART_L2E_F;
    float output_scale = li == 0.0F ? 0.0F : __fdividef(1.0F, li + exp2f(attn_sink - mi));

    smem->bar_tO_full.wait(cur_job.job_idx_mod_2);
    ku::tcgen05_after_thread_sync();
    static constexpr uint32_t MMA_ATOM_N = 256;
    static constexpr uint32_t NUM_MMA_ATOMS = D_VO / MMA_ATOM_N;
    static constexpr uint32_t NUM_O_TMEM_COLS_PER_ATOM = MMA_ATOM_N / FOLD_FACTOR;
    static constexpr uint32_t EPILOGUE_TILE_SIZE = O_QUANT_TILE_SIZE;
    static constexpr uint32_t NUM_EPILOGUE_TILES_PER_ATOM =
        NUM_O_TMEM_COLS_PER_ATOM / EPILOGUE_TILE_SIZE;
    static_assert(NUM_O_TMEM_COLS_PER_ATOM % EPILOGUE_TILE_SIZE == 0);

    static constexpr uint32_t OUTPUT_SAVE_AS_SCALE_GRAN = 32;
    static_assert(EPILOGUE_TILE_SIZE == OUTPUT_SAVE_AS_SCALE_GRAN,
                  "one tile = one 32 B output store + one sf byte");
    {

#pragma unroll 1
        for (uint32_t mma_atom_idx = 0; mma_atom_idx < NUM_MMA_ATOMS; ++mma_atom_idx) {
#pragma unroll 1
            for (uint32_t epilogue_tile_idx_in_atom = 0;
                 epilogue_tile_idx_in_atom < NUM_EPILOGUE_TILES_PER_ATOM;
                 ++epilogue_tile_idx_in_atom) {
                const bool is_last_tile =
                    mma_atom_idx + 1 == NUM_MMA_ATOMS &&
                    epilogue_tile_idx_in_atom + 1 == NUM_EPILOGUE_TILES_PER_ATOM;

                uint32_t tmem_col_base = tmem_cols::O + (mma_atom_idx * NUM_O_TMEM_COLS_PER_ATOM) +
                                         (epilogue_tile_idx_in_atom * EPILOGUE_TILE_SIZE);
                float output[EPILOGUE_TILE_SIZE];
                float reduce_result_by_tmem_ld = 0.0F;
                if constexpr (IS_TMEM_LD_WITH_RED_AVAILABLE) {
                    load_tmem_max_abs(tmem_col_base, output, reduce_result_by_tmem_ld);
                } else {
                    ku::tmem_ld_32dp32b32x(tmem_col_base, output);
                }
                cutlass::arch::fence_view_async_tmem_load();

                if (is_last_tile) {
                    ku::tcgen05_before_thread_sync();
                    if (!is_last_job) {

                        arrive_barrier(smem->bar_tO_empty);
                    }
                }
                pack_tile(cur_job, mma_atom_idx, epilogue_tile_idx_in_atom, output, output_scale,
                          reduce_result_by_tmem_ld, rotary);
            }
        }
    }
}

__device__ void RetainedWork::query_and_output() const {
    cutlass::arch::warpgroup_reg_alloc<WG0_REGS>();

    static_assert(NUM_MRGEMM_RAILS == 2, "rail = warp_idx / 2 below");
    const uint32_t rail = warp_idx / 2;

    OuterloopArgs cur_job = get_first_job();
    Rotary cached_rotary = load_query(cur_job, rail);
    while (cur_job.is_valid) {
        OuterloopArgs next_job = get_next_job(cur_job);
        const Rotary inverse{cached_rotary.cos, -cached_rotary.sin};
        if (next_job.is_valid)
            cached_rotary = load_query(next_job, rail);
        store_output(cur_job, !next_job.is_valid, inverse);
        cur_job = next_job;
    }

    NamedBarrier::arrive_and_wait(128, barrier_ids::WG0_SYNC);
    if (warp_idx == 0) {
        cute::TMEM::Allocator1Sm().free(0, 512);
    }
}

}
