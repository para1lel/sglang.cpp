#include "sglang/ops/detail/retained_sparse/work.cuh"
#include <cute/tensor.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/cluster_launch.hpp>

namespace sglang::deepseek_v41::retained_sparse::core {

using namespace cute;

static __device__ __forceinline__ void arrive_barrier(transac_bar_t& bar) {
    bar.arrive();
}
static __device__ __forceinline__ void umma_barrier(transac_bar_t& bar) {
    ku::umma_arrive_noelect(bar);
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
    arrive_barrier(smem->bar_clc_empty);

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
        smem->bar_tQ_full.init(128 * CLUSTER_SIZE);
        smem->bar_tQ_empty.init(1 + 128);
        smem->bar_tO_full.init(1);
        smem->bar_tO_empty.init(128 * CLUSTER_SIZE);
        smem->bar_SO_full.init(128 * CLUSTER_SIZE);
        smem->bar_SO_empty.init(1);
        smem->bar_li_mi_full.init(128);
        smem->bar_li_mi_empty.init(128);
        {
#pragma unroll
            for (uint32_t i = 0; i < NUM_RAW_BARS; ++i) {
                smem->bar_raw_kv_full[i].init(1);
                smem->bar_wg1_past_raw[i].init(4);
            }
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
        {
            smem->bar_clc_empty.wait(phase ^ 1U);
            ku::issue_clc_query_multicast_cluster_all(smem->bar_clc_full, smem->clc_response_obj);
        }
        smem->bar_clc_full.arrive_and_expect_tx(sizeof(smem->clc_response_obj));

        smem->bar_clc_full.wait(phase);
        ku::CLCResult clc_result = ku::get_clc_query_response(smem->clc_response_obj);
        arrive_barrier(smem->bar_clc_empty);
        if (clc_result.is_valid == 0)
            break;

        phase ^= 1U;
    }
}

static __global__ void __launch_bounds__(Kernel::NUM_THREADS, 1)
    retained_decode_kernel(__grid_constant__ const Params params,
                           __grid_constant__ const TMAParams tma_params,
                           __grid_constant__ const AuxParams aux_params) {
    using SharedMemoryPlan = Kernel::SharedMemoryPlan;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t warpgroup_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
    extern __shared__ char smem_buf[];
    auto& smem = *reinterpret_cast<SharedMemoryPlan*>(smem_buf);
    const RetainedWork work{
        &params, &tma_params, &aux_params, &smem, warp_idx, threadIdx.x % 128, threadIdx.x % 32,
    };
    work.initialize();
    if (warpgroup_idx == 0) {
        work.query_and_output();
    } else if (warpgroup_idx == 3) {
        work.normalize();
    } else if (warpgroup_idx == 2) {
        cutlass::arch::warpgroup_reg_dealloc<Kernel::WG2_REGS>();
        if (warp_idx == 8 && elect_one_sync() != 0U) {
            work.mma();
        } else if (warp_idx == 9 && elect_one_sync() != 0U) {
            work.schedule();
        } else if (warp_idx == 10) {
            work.metadata();
        } else if (warp_idx == 11) {
            work.gather();
        }
    } else if (warpgroup_idx == 1) {
        work.dequantize();
    }
}

namespace {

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
    const auto address = reinterpret_cast<CUdeviceptr>(data);
    return cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, reinterpret_cast<void*>(address), shape, strides,
        tile, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

}

cudaError_t run_retained_kernel(const Params& params) {
    using Window = Kernel::OrigKVFormat;
    using Compressed = Kernel::ExtraKVFormat;
    TMAParams maps{};
    const CacheShape window{
        uint64_t{static_cast<uint32_t>(params.num_blocks)} * params.page_block_size,
        Window::BYTES_PER_TOKEN,
        Window::RAW_TOKEN_SMEM_STRIDE,
    };
    const CacheShape compressed{
        uint64_t{static_cast<uint32_t>(params.extra_num_blocks)} * params.extra_page_block_size,
        Compressed::BYTES_PER_TOKEN,
        Compressed::RAW_TOKEN_SMEM_STRIDE,
    };
    if (make_cache_map(maps.window, params.kv, window) != CUDA_SUCCESS ||
        make_cache_map(maps.compressed, params.extra_kv, compressed) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    const AuxParams aux{
        cutlass::FastDivmod(params.page_block_size),
        cutlass::FastDivmod(params.extra_page_block_size),
    };
    constexpr auto shared_bytes = sizeof(Kernel::SharedMemoryPlan);
    auto status = cudaFuncSetAttribute(retained_decode_kernel,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
    if (status != cudaSuccess)
        return status;
    const cutlass::ClusterLaunchParams launch{
        dim3(params.s_q), dim3(Kernel::NUM_THREADS), dim3(1), shared_bytes, params.stream,
    };
    if (cutlass::launch_kernel_on_cluster(launch, reinterpret_cast<void*>(retained_decode_kernel),
                                          params, maps, aux) != cutlass::Status::kSuccess)
        return cudaErrorLaunchFailure;
    return cudaPeekAtLastError();
}

}
