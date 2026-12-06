#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/cluster_launch.hpp>
#include <math_constants.h>
#include <cstdint>
#include "sglang/ops/detail/internal.h"
#include "sglang/ops/detail/retained_sparse/kernel.cuh"
namespace sglang::deepseek_v41::retained_sparse::core {
using namespace cute;
namespace {
constexpr float kQuantClampMin = 1e-4F;
constexpr uint32_t kMmaAtomN = 256;
constexpr uint32_t kNumMmaAtoms = Kernel::D_VO / kMmaAtomN;
constexpr uint32_t kColsPerAtom = kMmaAtomN / Kernel::FOLD_FACTOR;
constexpr uint32_t kTileSize = Kernel::O_QUANT_TILE_SIZE;
constexpr uint32_t kTilesPerAtom = kColsPerAtom / kTileSize;
__device__ __forceinline__ float2 apply_rope(const float2& x, float cur_cos, float cur_sin) {
    return ku::float2_fma({x.x, x.x}, {cur_cos, cur_sin}, {-x.y * cur_sin, x.y * cur_cos});
}
struct CacheShape {
    uint64_t rows;
    uint64_t record_bytes;
    uint32_t shared_stride;
};
CUresult make_cache_map(CUtensorMap& map, const void* data, CacheShape cache) {
    const uint64_t shape[] = {cache.record_bytes / 4, cache.rows};
    const uint64_t strides[] = {cache.record_bytes};
    const uint32_t tile[] = {cache.shared_stride / 4, 1};
    const uint32_t element_strides[] = {1, 1};
    return cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2,
        reinterpret_cast<void*>(reinterpret_cast<CUdeviceptr>(data)), shape, strides, tile,
        element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1)
    retained_decode_kernel(__grid_constant__ const Params params,
                           __grid_constant__ const TMAParams tma_params,
                           __grid_constant__ const AuxParams aux_params) {
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t warpgroup_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
    extern __shared__ char smem_buf[];
    auto& smem = *reinterpret_cast<Kernel::SharedMemoryPlan*>(smem_buf);
    const RetainedWork work{
        {}, &params, &tma_params, &aux_params, &smem, warp_idx, threadIdx.x % 128, threadIdx.x % 32,
    };
    work.initialize();
    if (warpgroup_idx == 0) {
        work.query_and_output();
    } else if (warpgroup_idx == 3) {
        work.normalize();
    } else if (warpgroup_idx == 2) {
        cutlass::arch::warpgroup_reg_dealloc<Kernel::WG2_REGS>();
        if (warp_idx == 8 && elect_one_sync() != 0U)
            work.mma();
        else if (warp_idx == 9 && elect_one_sync() != 0U)
            work.schedule();
        else if (warp_idx == 10)
            work.metadata();
        else if (warp_idx == 11)
            work.gather();
    } else if (warpgroup_idx == 1) {
        work.dequantize();
    }
}
}
__device__ float reduce_max32(const float* p, bool do_abs) {
    float m0 = -CUDART_INF_F;
    float m1 = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        m0 = max(m0, do_abs ? fabsf(p[i]) : p[i]);
        m1 = max(m1, do_abs ? fabsf(p[i + 16]) : p[i + 16]);
    }
    return max(m0, m1);
}
__device__ uint32_t Kernel::tmem_cols::get_p(uint32_t buffer) {
    return buffer != 0U ? P_1 : P_0;
}
__device__ void RingBufferState::update() {
    ++cur_block_idx;
}
__device__ std::pair<uint32_t, bool> RingBufferState::get(uint32_t stages) const {
    return {cur_block_idx % stages, ((cur_block_idx / stages) & 1U) != 0U};
}
__device__ RetainedWork::OuterloopArgs RetainedWork::get_first_job() {
    return {true, blockIdx.x, 0};
}
__device__ RetainedWork::OuterloopArgs
RetainedWork::get_next_job(const OuterloopArgs& cur_args) const {
    smem->bar_clc_full.wait(cur_args.job_idx_mod_2);
    ku::CLCResult next_cta0_idx = ku::get_clc_query_response(smem->clc_response_obj);
    smem->bar_clc_empty.arrive();
    if (next_cta0_idx.is_valid == 0)
        return {};
    return {true, static_cast<uint32_t>(next_cta0_idx.x), cur_args.job_idx_mod_2 ^ 1U};
}
__device__ void RetainedWork::initialize() const {
    if (warp_idx == 1 && elect_one_sync() != 0U) {
#pragma unroll
        for (uint32_t i = 0; i < NUM_KV_SLOTS; ++i) {
            smem->bar_kv_slot_full[i].init(129);
            smem->bar_kv_slot_empty[i].init(1);
        }
#pragma unroll
        for (uint32_t i = 0; i < NUM_INDICES_BUFS; ++i) {
            smem->bar_indices_full[i].init(32);
            smem->bar_indices_empty[i].init(288);
        }
#pragma unroll
        for (auto& barrier : smem->bar_tP_full)
            barrier.init(1);
        smem->bar_clc_full.init(1);
        smem->bar_clc_empty.init(NUM_WORKING_THREADS);
        smem->bar_tQ_full.init(128);
        smem->bar_tQ_empty.init(129);
        smem->bar_tO_full.init(1);
        smem->bar_tO_empty.init(128);
        smem->bar_SO_full.init(128);
        smem->bar_SO_empty.init(1);
        smem->bar_li_mi_full.init(128);
        smem->bar_li_mi_empty.init(128);
#pragma unroll
        for (uint32_t i = 0; i < NUM_RAW_BARS; ++i) {
            smem->bar_raw_kv_full[i].init(1);
            smem->bar_wg1_past_raw[i].init(4);
        }
        fence_barrier_init();
    } else if (warp_idx == 3) {
        cute::TMEM::Allocator1Sm().allocate(512, smem->tmem_start_addr);
        cute::TMEM::Allocator1Sm().release_allocation_lock();
        if (smem->tmem_start_addr[0] != 0)
            asm("trap;");
    }
    __syncthreads();
}
__device__ void RetainedWork::schedule() const {
    uint32_t phase = 0;
    while (true) {
        smem->bar_clc_empty.wait(phase ^ 1U);
        ku::issue_clc_query_multicast_cluster_all(smem->bar_clc_full, smem->clc_response_obj);
        smem->bar_clc_full.arrive_and_expect_tx(sizeof(smem->clc_response_obj));
        smem->bar_clc_full.wait(phase);
        ku::CLCResult clc_result = ku::get_clc_query_response(smem->clc_response_obj);
        smem->bar_clc_empty.arrive();
        if (clc_result.is_valid == 0)
            break;
        phase ^= 1U;
    }
}
__device__ RetainedWork::Rotary RetainedWork::load_query(const OuterloopArgs& cur_job,
                                                         uint32_t rail) const {
    constexpr uint32_t kCachedBf16 = D_QK / NUM_MRGEMM_RAILS;
    constexpr uint32_t kBf16PerLoad = 16;
    constexpr uint32_t kTile = 64;
    alignas(32) bf16 cached_q[kCachedBf16];
    const int64_t pos = __ldg(params->token_positions + cur_job.s_q_idx);
    const Rotary rotary{
        __ldg(params->cos_sin_cache + (pos * D_ROPE) + lane_idx),
        __ldg(params->cos_sin_cache + (pos * D_ROPE) + (D_ROPE / 2) + lane_idx),
    };
    const bf16* q_base =
        params->q + (static_cast<uint64_t>(cur_job.s_q_idx) * params->stride_q_s_q);
    uint32_t q_load_dep = 0;
    const uint32_t q_zero = static_cast<uint32_t>(params->topk) >> 31;
#pragma unroll
    for (uint32_t local_tile = 3; local_tile != 0xFFFFFFFF; --local_tile) {
        const uint32_t tile_idx = (local_tile * 2) + rail;
        auto* cached_tile = cached_q + (size_t{local_tile} * kTile);
#pragma unroll
        for (uint32_t i = 0; i < kTile / kBf16PerLoad; ++i) {
            const uint32_t h_q = idx_in_warpgroup % H_Q;
            const uint32_t d_q = (tile_idx * kTile) + (i * kBf16PerLoad);
            const auto* src =
                q_base + (size_t{h_q} * kBf16PerLoad) + (size_t{d_q} * H_Q) + q_load_dep;
            *reinterpret_cast<ku::Words256*>(cached_tile + (size_t{i} * kBf16PerLoad)) =
                ku::ld_global_256(src);
        }
        uint32_t tile_words = 0;
#pragma unroll
        for (uint32_t i = 0; i < kTile / kBf16PerLoad; ++i)
            tile_words ^= *reinterpret_cast<const uint32_t*>(
                cached_tile + (size_t{i} * kBf16PerLoad) + kBf16PerLoad - 2);
        q_load_dep = tile_words & q_zero;
        if (local_tile == 3 && tile_idx == (D_VO / kTile) - 1) {
#pragma unroll
            for (uint32_t j = 0; j < kTile; j += 2) {
                const auto x =
                    __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(cached_tile + j));
                const auto lane = static_cast<int>(j / 2);
                const float2 y = apply_rope(x, __shfl_sync(0xFFFFFFFF, rotary.cos, lane),
                                            __shfl_sync(0xFFFFFFFF, rotary.sin, lane));
                *reinterpret_cast<nv_bfloat162*>(cached_tile + j) =
                    nv_bfloat162{__float2bfloat16_rn(y.x), __float2bfloat16_rn(y.y)};
            }
        }
    }
    smem->bar_tQ_empty.wait(cur_job.job_idx_mod_2 ^ 1);
    ku::tcgen05_after_thread_sync();
    constexpr uint32_t kCachedU32 = kCachedBf16 / 2;
    ku::tmem_st_32dp32b64x(tmem_cols::Q, cached_q);
    ku::tmem_st_32dp32b64x(tmem_cols::Q + (kCachedU32 / 2), cached_q + kCachedU32);
    cutlass::arch::fence_view_async_tmem_store();
    ku::tcgen05_before_thread_sync();
    smem->bar_tQ_full.arrive();
    return rotary;
}
__device__ void RetainedWork::pack_tile(const OuterloopArgs& cur_job, uint32_t mma_atom_idx,
                                        uint32_t tile_idx, float* output, float output_scale,
                                        Rotary rotary) const {
    const uint32_t head_idx = idx_in_warpgroup % H_Q;
    const uint32_t wv_group = head_idx / WV_GROUP_SIZE;
    const uint32_t head_in_group = head_idx % WV_GROUP_SIZE;
    const bool do_rope = mma_atom_idx + 1 == kNumMmaAtoms &&
                         tile_idx >= kTilesPerAtom - (D_ROPE / kTileSize) &&
                         warp_idx >= (FOLD_FACTOR - 1) * (H_Q / 32);
    if (do_rope) {
#pragma unroll
        for (uint32_t j = 0; j < kTileSize; j += 2) {
            const uint32_t src_lane = (j / 2) + (tile_idx + 1 == kTilesPerAtom ? kTileSize / 2 : 0);
            *reinterpret_cast<float2*>(output + j) =
                apply_rope(*reinterpret_cast<float2*>(output + j),
                           __shfl_sync(0xFFFFFFFF, rotary.cos, static_cast<int>(src_lane)),
                           __shfl_sync(0xFFFFFFFF, rotary.sin, static_cast<int>(src_lane)));
        }
    }
    const float abs_max = max(kQuantClampMin, reduce_max32(output, true) * output_scale);
    float sf = abs_max / 448.0F;
    const uint32_t exp_sf =
        static_cast<int32_t>((*reinterpret_cast<uint32_t*>(&sf) - 1) >> 23) + (1 - 127);
    const uint32_t sf_inv_bits = (127 - exp_sf) << 23;
    const float mult = output_scale * *reinterpret_cast<const float*>(&sf_inv_bits);
    const float2 mult2{mult, mult};
    alignas(32) fp8_e4m3 tile_fp8[kTileSize];
#pragma unroll
    for (uint32_t j = 0; j < kTileSize; j += 2) {
        const float2 x = ku::float2_mul(*reinterpret_cast<float2*>(output + j), mult2);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(tile_fp8 + j) =
            __nv_cvt_float2_to_fp8x2(x, __NV_SATFINITE, __nv_fp8_interpretation_t::__NV_E4M3);
    }
    const uint32_t head_dim = (mma_atom_idx * kMmaAtomN) +
                              ((warp_idx / (H_Q / 32)) * kColsPerAtom) + (tile_idx * kTileSize);
    const uint32_t sf_block = head_in_group + ((head_dim / kTileSize) * WV_GROUP_SIZE);
    auto* scales = params->out_sf + cur_job.s_q_idx +
                   (size_t{wv_group} * params->stride_out_sf_wv_group) +
                   (size_t{sf_block / 4} * params->stride_out_sf_head_dim);
    reinterpret_cast<uint8_t*>(scales)[sf_block % 4] = static_cast<uint8_t>(exp_sf + 127);
    auto* target = params->out_fp8 + (static_cast<uint64_t>(cur_job.s_q_idx) * H_Q * D_VO) +
                   (size_t{wv_group} * WV_GROUP_SIZE * D_VO) + (size_t{head_in_group} * 32) +
                   (size_t{head_dim} * WV_GROUP_SIZE);
    ku::st_global_256(target, *reinterpret_cast<ku::Words256*>(tile_fp8));
}
__device__ void RetainedWork::store_output(const OuterloopArgs& cur_job, bool is_last_job,
                                           Rotary rotary) const {
    smem->bar_li_mi_full.wait(cur_job.job_idx_mod_2);
    const float mi = smem->rowwise_mi_buf[idx_in_warpgroup % H_Q];
    const float li =
        smem->rowwise_li_buf[idx_in_warpgroup] + smem->rowwise_li_buf[idx_in_warpgroup ^ 64];
    smem->bar_li_mi_empty.arrive();
    if (idx_in_warpgroup < H_Q) {
        const float cur_lse = fmaf(mi, CUDART_LN2_F, logf(li));
        params->lse[(cur_job.s_q_idx * H_Q) + idx_in_warpgroup] =
            cur_lse == -CUDART_INF_F ? +CUDART_INF_F : cur_lse;
    }
    const float sink = params->attn_sink == nullptr
                           ? -CUDART_INF_F
                           : __ldg(params->attn_sink + (idx_in_warpgroup % H_Q)) * CUDART_L2E_F;
    const float output_scale = li == 0.0F ? 0.0F : __fdividef(1.0F, li + exp2f(sink - mi));
    smem->bar_tO_full.wait(cur_job.job_idx_mod_2);
    ku::tcgen05_after_thread_sync();
#pragma unroll 1
    for (uint32_t atom = 0; atom < kNumMmaAtoms; ++atom) {
#pragma unroll 1
        for (uint32_t tile = 0; tile < kTilesPerAtom; ++tile) {
            float output[kTileSize];
            ku::tmem_ld_32dp32b32x(tmem_cols::O + (atom * kColsPerAtom) + (tile * kTileSize),
                                   output);
            cutlass::arch::fence_view_async_tmem_load();
            if (atom + 1 == kNumMmaAtoms && tile + 1 == kTilesPerAtom) {
                ku::tcgen05_before_thread_sync();
                if (!is_last_job)
                    smem->bar_tO_empty.arrive();
            }
            pack_tile(cur_job, atom, tile, output, output_scale, rotary);
        }
    }
}
__device__ void RetainedWork::query_and_output() const {
    cutlass::arch::warpgroup_reg_alloc<WG0_REGS>();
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
    if (warp_idx == 0)
        cute::TMEM::Allocator1Sm().free(0, 512);
}
cudaError_t run_retained_kernel(const Params& params) {
    TMAParams maps{};
    const CacheShape window{
        uint64_t{static_cast<uint32_t>(params.num_blocks)} * params.page_block_size,
        Kernel::OrigKVFormat::BYTES_PER_TOKEN,
        Kernel::OrigKVFormat::RAW_TOKEN_SMEM_STRIDE,
    };
    const CacheShape compressed{
        uint64_t{static_cast<uint32_t>(params.extra_num_blocks)} * params.extra_page_block_size,
        Kernel::ExtraKVFormat::BYTES_PER_TOKEN,
        Kernel::ExtraKVFormat::RAW_TOKEN_SMEM_STRIDE,
    };
    if (make_cache_map(maps.window, params.kv, window) != CUDA_SUCCESS ||
        make_cache_map(maps.compressed, params.extra_kv, compressed) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    const AuxParams aux{
        cutlass::FastDivmod(params.page_block_size),
        cutlass::FastDivmod(params.extra_page_block_size),
    };
    constexpr auto shared_bytes = sizeof(Kernel::SharedMemoryPlan);
    if (const auto s = cudaFuncSetAttribute(
            retained_decode_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
        s != cudaSuccess)
        return s;
    const cutlass::ClusterLaunchParams launch{
        dim3(params.s_q), dim3(Kernel::NUM_THREADS), dim3(1), shared_bytes, params.stream,
    };
    if (cutlass::launch_kernel_on_cluster(launch, reinterpret_cast<void*>(retained_decode_kernel),
                                          params, maps, aux) != cutlass::Status::kSuccess)
        return cudaErrorLaunchFailure;
    return cudaPeekAtLastError();
}
}
namespace sglang::deepseek_v41 {
namespace {
namespace mla = sglang::deepseek_v41::retained_sparse::core;
using Span = SglangDeepSeekV41QuerySpanV1;
using Cache = SglangDeepSeekV41CacheViewV1;
constexpr int32_t kHeads = 64;
constexpr int32_t kHeadWidth = 512;
constexpr int32_t kQueryElems = kHeads * kHeadWidth;
constexpr int32_t kScaleWords = kQueryElems / 128;
constexpr int32_t kQueryBlock = 256;
constexpr int32_t kQueryBlocks = kQueryElems / (8 * kQueryBlock);
constexpr int32_t kWindow = 128;
constexpr int32_t kTop = 512;
constexpr int32_t kLaneRows = 6;
constexpr int32_t kLaneRecords = 136;
constexpr int32_t kSwaBytes = 528;
constexpr int32_t kGlobalBytes = 288;
constexpr int32_t kWindowTile = 4;
constexpr int32_t kWindowBlocks = kLaneRecords / kWindowTile;
constexpr float kLog2E = 1.4426950408889634074F;
struct Scratch {
    uint4* query;
    uint8_t* window_records;
    int32_t* window_ids;
    int32_t* global_ids;
    int64_t* rotary_rows;
    uint32_t* scales;
};
__device__ __forceinline__ int32_t physical_row(Cache cache, Span span, int32_t index,
                                                int32_t physical_pages) {
    if (index < 0 || index >= span.global_visible)
        return -1;
    const int32_t page = cache.pages[span.page_offset + (index / cache.page_rows)];
    return page >= 0 && page < physical_pages ? (page * cache.page_rows) + (index % cache.page_rows)
                                              : -1;
}
bool supported(int32_t rows) {
    return rows == 6 || rows == 12 || rows == 48 || rows == 64 || rows == 72 || rows == 96;
}
size_t scratch_bytes(int32_t rows) {
    return (static_cast<size_t>(rows) *
            ((kQueryElems * sizeof(uint16_t)) + ((kWindow + kTop) * sizeof(int32_t)) +
             sizeof(int64_t) + (kScaleWords * sizeof(uint32_t)))) +
           (static_cast<size_t>(rows / kLaneRows) * kLaneRecords * kSwaBytes);
}
Scratch scratch_at(void* workspace, int32_t rows) {
    auto* base = static_cast<uint8_t*>(workspace);
    auto* staged = base + (static_cast<int64_t>(rows) * kQueryElems * sizeof(uint16_t));
    auto* win_ids = reinterpret_cast<int32_t*>(
        staged + (static_cast<int64_t>(rows / kLaneRows) * kLaneRecords * kSwaBytes));
    auto* glob_ids = win_ids + (static_cast<int64_t>(rows) * kWindow);
    auto* rot = reinterpret_cast<int64_t*>(glob_ids + (static_cast<int64_t>(rows) * kTop));
    return {
        reinterpret_cast<uint4*>(base),          staged, win_ids, glob_ids, rot,
        reinterpret_cast<uint32_t*>(rot + rows),
    };
}
struct PrepareShape {
    int32_t rows;
    int32_t physical_pages;
};
struct QueryCoord {
    int32_t block;
    int32_t thread;
};
__device__ void prepare_query_block(const uint4* __restrict__ query, const Span* __restrict__ spans,
                                    const int32_t* __restrict__ selected, Cache cache,
                                    int32_t physical_pages, Scratch scratch, QueryCoord coord) {
    constexpr int32_t vecs_head = kHeadWidth / 8;
    constexpr int32_t vecs_row = kQueryElems / 8;
    const int32_t row = coord.block / kQueryBlocks;
    const int32_t tile = coord.block % kQueryBlocks;
    const int32_t dst = (tile * kQueryBlock) + coord.thread;
    const int32_t head = (dst / 2) % kHeads;
    const int32_t col = ((dst / (2 * kHeads)) * 2) + (dst % 2);
    const auto off = static_cast<int64_t>(row) * vecs_row;
    const auto span = spans[row];
    const bool active = span.attention_phase == SGLANG_DEEPSEEK_V41_ATTENTION_DECODE;
    scratch.query[off + dst] = active ? query[off + (int64_t{head} * vecs_head) + col] : uint4{};
    if (tile >= kTop / kQueryBlock)
        return;
    const auto id = (static_cast<int64_t>(row) * kTop) +
                    (static_cast<int64_t>(tile) * kQueryBlock) + coord.thread;
    scratch.global_ids[id] = active ? physical_row(cache, span, selected[id], physical_pages) : -1;
    if (tile == 0 && coord.thread < kWindow) {
        int32_t idx = -1;
        if (active) {
            const int32_t lane = row / kLaneRows;
            const int32_t pos = span.swa_first + coord.thread;
            const int32_t slot = pos - spans[int64_t{lane} * kLaneRows].swa_first;
            if (pos < span.swa_end && slot >= 0 && slot < kLaneRecords)
                idx = (lane * kLaneRecords) + slot;
        }
        scratch.window_ids[(static_cast<int64_t>(row) * kWindow) + coord.thread] = idx;
    }
    if (tile == 0 && coord.thread == 0)
        scratch.rotary_rows[row] = active ? row : 0;
}
__global__ void prepare(const uint4* __restrict__ query, const Span* __restrict__ spans,
                        const int32_t* __restrict__ selected, Cache cache, PrepareShape shape,
                        Scratch scratch) {
    const auto block = static_cast<int32_t>(blockIdx.x);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    if (block < shape.rows * kQueryBlocks) {
        prepare_query_block(query, spans, selected, cache, shape.physical_pages, scratch,
                            {block, thread});
        return;
    }
    const int32_t wblock = block - (shape.rows * kQueryBlocks);
    const int32_t lane = wblock / kWindowBlocks;
    const int32_t first_row = lane * kLaneRows;
    const auto first = spans[first_row];
    constexpr int32_t vecs_rec = kSwaBytes / sizeof(uint4);
    if (first.attention_phase != SGLANG_DEEPSEEK_V41_ATTENTION_DECODE ||
        thread >= vecs_rec * kWindowTile)
        return;
    const int32_t slot = ((wblock % kWindowBlocks) * kWindowTile) + (thread / vecs_rec);
    const int32_t pos = first.swa_first + slot;
    if (pos < spans[first_row + kLaneRows - 1].swa_end) {
        const bool ring = pos < first.swa_chunk_first;
        const uint8_t* src = ring ? cache.swa_ring : cache.swa_chunk;
        const int64_t rec = ring ? first.swa_ring_base + (pos % first.swa_ring_rows)
                                 : first.swa_chunk_base + pos - first.swa_chunk_first;
        const int64_t idx = (static_cast<int64_t>(lane) * kLaneRecords) + slot;
        reinterpret_cast<uint4*>(scratch.window_records)[(idx * vecs_rec) + (thread % vecs_rec)] =
            reinterpret_cast<const uint4*>(src)[(rec * vecs_rec) + (thread % vecs_rec)];
    }
}
__global__ void scatter_scales(const uint32_t* __restrict__ src, uint32_t* __restrict__ out,
                               int32_t rows) {
    __shared__ uint32_t tile[32][33];
    const auto x = static_cast<int32_t>(threadIdx.x);
    const auto y = static_cast<int32_t>(threadIdx.y);
    const int32_t row = (static_cast<int32_t>(blockIdx.x) * 32) + x;
    const int32_t word = (static_cast<int32_t>(blockIdx.y) * 32) + y;
    for (int32_t i = 0; i < 32; i += 8)
        if (row < rows)
            tile[y + i][x] = src[(static_cast<int64_t>(word + i) * rows) + row];
    __syncthreads();
    const int32_t tw = (static_cast<int32_t>(blockIdx.y) * 32) + x;
    const int32_t tr = (static_cast<int32_t>(blockIdx.x) * 32) + y;
    for (int32_t i = 0; i < 32 && tr + i < rows; i += 8)
        out[(static_cast<int64_t>(tr + i) * kScaleWords) + tw] = tile[x][y + i];
}
}
uint64_t retained_sparse_workspace(int32_t rows) {
    return supported(rows)
               ? scratch_bytes(rows) + (static_cast<size_t>(rows) * kHeads * sizeof(float))
               : 0;
}
cudaError_t retained_sparse_attention(SglangDeepSeekV41RetainedBatchV1 batch, cudaStream_t stream) {
    const auto rows = batch.plan.rows;
    const auto& cache = batch.plan.cache;
    if (batch.plan.top_k != kTop || !supported(rows) || batch.physical_pages <= 0 ||
        (cache.page_rows != 128 && cache.page_rows != 256) ||
        batch.physical_pages > INT32_MAX / cache.page_rows)
        return cudaErrorInvalidValue;
    const auto scratch = scratch_at(batch.workspace, rows);
    prepare<<<(rows * kQueryBlocks) + ((rows / kLaneRows) * kWindowBlocks), kQueryBlock, 0,
              stream>>>(static_cast<const uint4*>(batch.query), batch.spans, batch.selected, cache,
                        {rows, batch.physical_pages}, scratch);
    if (const auto s = cudaPeekAtLastError(); s != cudaSuccess)
        return s;
    mla::Params p{};
    p.s_q = rows;
    p.num_blocks = rows / kLaneRows;
    p.extra_num_blocks = batch.physical_pages;
    p.page_block_size = kLaneRecords;
    p.extra_page_block_size = cache.page_rows;
    p.topk = kWindow;
    p.sm_scale_div_log2 = batch.plan.scale * kLog2E;
    p.q = reinterpret_cast<const mla::bf16*>(scratch.query);
    p.kv = reinterpret_cast<const mla::bf16*>(scratch.window_records);
    p.extra_kv = reinterpret_cast<const mla::bf16*>(cache.global);
    p.indices = scratch.window_ids;
    p.extra_indices = scratch.global_ids;
    p.attn_sink = batch.sink;
    p.token_positions = scratch.rotary_rows;
    p.cos_sin_cache = batch.rotary;
    p.lse = reinterpret_cast<float*>(static_cast<uint8_t*>(batch.workspace) + scratch_bytes(rows));
    p.out_fp8 = reinterpret_cast<mla::fp8_e4m3*>(batch.output.values);
    p.out_sf = scratch.scales;
    p.stride_q_s_q = kQueryElems;
    p.stride_kv_block = kLaneRecords * kSwaBytes;
    p.stride_extra_kv_block = cache.page_rows * kGlobalBytes;
    p.stride_indices_s_q = kWindow;
    p.stride_extra_indices_s_q = kTop;
    p.stride_out_sf_wv_group = rows * (kScaleWords / 8);
    p.stride_out_sf_head_dim = rows;
    p.stream = stream;
    if (const auto s = mla::run_retained_kernel(p); s != cudaSuccess)
        return s;
    scatter_scales<<<dim3((rows + 31) / 32, kScaleWords / 32), dim3(32, 8), 0, stream>>>(
        scratch.scales, reinterpret_cast<uint32_t*>(batch.output.scales), rows);
    return cudaPeekAtLastError();
}
}
