#include "sglang/ops/detail/expert_projection.h"

#include <cuda.h>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>

#include <cstring>

namespace sglang::deepseek_v41::packed_pipeline {
namespace {

constexpr int columns = 128;
constexpr int stage_k = 128;
constexpr int scale_width = 32;
constexpr int warp_size = 32;
constexpr int scale_columns = columns / warp_size;

template <int Rows> struct alignas(1024) OperandTile {
    uint8_t activation[Rows][stage_k];
    uint8_t weight[columns][stage_k];
    unsigned activation_scales[warp_size][scale_columns];
    unsigned weight_scales[warp_size][scale_columns];
};

struct Pipeline {
    unsigned long long barrier;
    unsigned long long ready;
    unsigned tmem;
};

struct Projection {
    ExpertFp8Input input;
    RoutedExpertBank bank;
    __nv_bfloat16* output;
    ExpertFp8Jobs jobs;
    const int32_t* active_jobs;
};

struct Tile {
    ExpertTile job;
    int column;
    Matrix weight;
};

__device__ int swizzled_column(int row, int column) {
    return static_cast<int>(static_cast<unsigned>(column) ^ (static_cast<unsigned>(row % 8) * 16U));
}

__device__ unsigned shared_address(const void* pointer) {
    return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}

template <int Bytes>
__device__ void copy_segment(unsigned address, const uint8_t* source, bool present = true) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;"
                 :
                 : "r"(address), "l"(source), "n"(Bytes), "r"(present ? Bytes : 0)
                 : "memory");
}

template <int Rows>
__device__ void stage_operands(OperandTile<Rows>& operands, ExpertFp8Input input, Tile tile,
                               int k) {
    constexpr int activation_bytes = sizeof(uint4);
    constexpr int lanes_per_row = stage_k / activation_bytes;
    constexpr int row_stride = columns / lanes_per_row;
    const auto thread = static_cast<int>(threadIdx.x);
    const int lane = thread % lanes_per_row;
    const int first = thread / lanes_per_row;
    const int column = lane * activation_bytes;
    for (int row = first; row < Rows; row += row_stride) {
        const bool present = tile.job.first_row + row < tile.job.end_row;
        const auto offset =
            present ? (static_cast<int64_t>(tile.job.first_row + row) * tile.weight.cols) + k : 0;
        copy_segment<activation_bytes>(
            shared_address(&operands.activation[row][swizzled_column(row, column)]),
            input.values + offset + column, present);
    }
    const auto scale_stride = tile.weight.cols / scale_width;
    const auto scale_offset =
        (static_cast<int64_t>(tile.column + thread) * scale_stride) + (k / scale_width);
    copy_segment<sizeof(unsigned)>(
        shared_address(&operands.weight_scales[thread % warp_size][thread / warp_size]),
        tile.weight.scales + scale_offset);
    if (thread < Rows) {
        const bool present = tile.job.first_row + thread < tile.job.end_row;
        const auto offset =
            present ? (static_cast<int64_t>(tile.job.first_row + thread) * scale_stride) +
                          (k / scale_width)
                    : 0;
        copy_segment<sizeof(unsigned)>(
            shared_address(&operands.activation_scales[thread % warp_size][thread / warp_size]),
            input.scales + offset, present);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Rows>
__device__ void stage_weight(unsigned ready, OperandTile<Rows>& operands, const CUtensorMap* map,
                             Tile tile, int k) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(shared_address(operands.weight)), "l"(map), "r"(k), "r"(tile.column),
                   "r"(ready)
                 : "memory");
}

struct StageRange {
    int k;
    int count;
};

template <int Rows, int Stages>
__device__ __forceinline__ void load_weights(unsigned ready, OperandTile<Rows> (&operands)[Stages],
                                             const CUtensorMap* map, Tile tile, StageRange range) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(ready), "r"(range.count * columns * stage_k / 2)
                 : "memory");
#pragma unroll
    for (int slot = 0; slot < Stages; ++slot) {
        if (slot < range.count) {
            stage_weight(ready, operands[slot], map, tile, range.k + (slot * stage_k));
        }
    }
}

__device__ uint64_t operand_descriptor(const void* address) {
    constexpr uint64_t swizzle = uint64_t{2} << 61;
    constexpr uint64_t version = uint64_t{1} << 46;
    constexpr uint64_t stride = uint64_t{8 * stage_k / 16} << 32;
    constexpr uint64_t leading = uint64_t{1} << 16;
    return swizzle | version | stride | leading | (__cvta_generic_to_shared(address) >> 4);
}

__device__ void copy_scales(unsigned destination, const void* source) {
    constexpr uint64_t version = uint64_t{1} << 46;
    constexpr uint64_t stride = uint64_t{8} << 32;
    const uint64_t descriptor = version | stride | (__cvta_generic_to_shared(source) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(destination),
                 "l"(descriptor)
                 : "memory");
}

template <int Rows>
__device__ void multiply(const OperandTile<Rows>& operands, unsigned tmem, unsigned slot,
                         bool accumulate) {
    constexpr unsigned ue8m0 = 1U << 23;
    constexpr unsigned e2m1_a = 5U << 7;
    constexpr unsigned size = (columns / 16U << 24) | (Rows / 8U << 17);
    const unsigned scale_a = tmem + Rows + (slot * 2 * scale_columns);
    const unsigned scale_b = scale_a + scale_columns;
    copy_scales(scale_a, operands.weight_scales);
    copy_scales(scale_b, operands.activation_scales);
#pragma unroll
    for (unsigned chunk = 0; chunk < stage_k / scale_width; ++chunk) {
        const auto offset = static_cast<size_t>(chunk) * scale_width;
        const auto a = operand_descriptor(operands.weight[0] + offset);
        const auto b = operand_descriptor(operands.activation[0] + offset);
        const auto descriptor = size | ue8m0 | e2m1_a | (chunk << 29) | (chunk << 4);
        asm volatile("{ .reg .pred accumulate;\n"
                     "setp.ne.u32 accumulate, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
                     "[%0], %1, %2, %3, [%5], [%6], accumulate; }" ::"r"(tmem),
                     "l"(a), "l"(b), "r"(descriptor),
                     "r"(static_cast<unsigned>(accumulate || chunk != 0)), "r"(scale_a),
                     "r"(scale_b)
                     : "memory");
    }
}

__device__ void wait_for_stage(unsigned barrier, bool phase) {
    asm volatile("{ .reg .pred ready;\n"
                 "WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 ready, [%0], %1;\n"
                 "@!ready bra.uni WAIT; }" ::"r"(barrier),
                 "r"(static_cast<unsigned>(phase))
                 : "memory");
    cuda::ptx::tcgen05_fence_after_thread_sync();
}

template <int Rows>
__device__ void store_projection(__nv_bfloat16* output, Tile tile, unsigned tmem) {
    constexpr int fragment = Rows < 16 ? Rows : 16;
    const unsigned fragment_address = tmem + ((threadIdx.x / warp_size) << 21);
#pragma unroll
    for (int base = 0; base < Rows; base += fragment) {
        unsigned values[fragment];
        cuda::ptx::tcgen05_ld_32x32b(values, fragment_address + base);
        cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < fragment; ++i) {
            const int row = tile.job.first_row + base + i;
            if (row < tile.job.end_row) {
                const int column = tile.column + static_cast<int>(threadIdx.x);
                const auto offset = (static_cast<int64_t>(row) * tile.weight.rows) + column;
                output[offset] = __float2bfloat16(__uint_as_float(values[i]));
            }
        }
    }
}

template <int Rows, int Stages>
__device__ void project(Projection projection, Tile tile, OperandTile<Rows> (&operands)[Stages],
                        Pipeline& pipeline) {
    constexpr int tmem_columns = 64;
    const auto barrier = static_cast<unsigned>(__cvta_generic_to_shared(&pipeline.barrier));
    const auto ready = static_cast<unsigned>(__cvta_generic_to_shared(&pipeline.ready));
    const auto* weight_map =
        reinterpret_cast<const CUtensorMap*>(projection.bank.maps + tile.job.expert);
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                     "mbarrier.init.shared::cta.b64 [%1], 1;\n"
                     "fence.proxy.async.shared::cta;"
                     :
                     : "r"(barrier), "r"(ready)
                     : "memory");
    }
    if (threadIdx.x < warp_size) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &pipeline.tmem, tmem_columns);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    __syncthreads();
    bool phase = false;
    for (int k = 0; k < tile.weight.cols; k += Stages * stage_k) {
        const int count = min(Stages, (tile.weight.cols - k) / stage_k);
        if (threadIdx.x == 0) {
            load_weights(ready, operands, weight_map, tile, {k, count});
        }
#pragma unroll
        for (int slot = 0; slot < Stages; ++slot) {
            if (slot < count) {
                stage_operands(operands[slot], projection.input, tile, k + (slot * stage_k));
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        wait_for_stage(ready, phase);
        cuda::ptx::tcgen05_fence_before_thread_sync();
        __syncthreads();
        cuda::ptx::tcgen05_fence_after_thread_sync();
        if (threadIdx.x == 0) {
#pragma unroll
            for (int slot = 0; slot < Stages; ++slot) {
                if (slot < count) {
                    multiply(operands[slot], pipeline.tmem, static_cast<unsigned>(slot),
                             k != 0 || slot != 0);
                }
            }
            asm volatile(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(barrier)
                : "memory");
        }
        wait_for_stage(barrier, phase);
        phase = !phase;
    }
    store_projection<Rows>(projection.output, tile, pipeline.tmem);
    __syncthreads();
    if (threadIdx.x < warp_size) {
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, pipeline.tmem, tmem_columns);
    }
}

template <int Rows, int Stages>
__device__ void project_with_storage(Projection projection, Tile tile, void* storage,
                                     Pipeline& pipeline) {
    using Operands = OperandTile<Rows>[Stages];
    project(projection, tile, *static_cast<Operands*>(storage), pipeline);
}

template <int Stages, bool Bounded>
__global__ __launch_bounds__(columns) void packed_expert_tma_kernel(Projection projection) {
    const int column_tiles = projection.jobs.output_width / columns;
    const auto block = static_cast<int>(blockIdx.x);
    const int index = block / column_tiles;
    if constexpr (Bounded) {
        if (index >= *projection.active_jobs)
            return;
    }
    auto job = projection.jobs.tiles[index];
    job.end_row = min(job.end_row, job.first_row + expert_tile_rows);
    const Tile tile{job, (block % column_tiles) * columns, projection.bank.weights[job.expert]};
    alignas(1024) __shared__ unsigned char operands[sizeof(OperandTile<32>[Stages])];
    __shared__ Pipeline pipeline;
    const int valid_rows = job.end_row - job.first_row;
    if (valid_rows <= 8) {
        project_with_storage<8, Stages>(projection, tile, operands, pipeline);
    } else if (valid_rows <= 16) {
        project_with_storage<16, Stages>(projection, tile, operands, pipeline);
    } else {
        project_with_storage<32, Stages>(projection, tile, operands, pipeline);
    }
}

template <bool Bounded>
void launch_tma(Projection projection, int64_t blocks, cudaStream_t stream) {
    constexpr int intermediate = 2304;
    if (projection.input.width == intermediate) {
        packed_expert_tma_kernel<2, Bounded><<<blocks, columns, 0, stream>>>(projection);
    } else {
        packed_expert_tma_kernel<3, Bounded><<<blocks, columns, 0, stream>>>(projection);
    }
}

}

cudaError_t launch_expert_tma(ExpertFp8Input input, RoutedExpertBank bank, void* output,
                              ExpertFp8Jobs jobs, int64_t blocks, const int32_t* active_jobs,
                              cudaStream_t stream) {
    const Projection projection{
        input, bank, static_cast<__nv_bfloat16*>(output), jobs, active_jobs,
    };
    if (active_jobs == nullptr) {
        launch_tma<false>(projection, blocks, stream);
    } else {
        launch_tma<true>(projection, blocks, stream);
    }
    return cudaGetLastError();
}

}

namespace sglang::deepseek_v41 {
namespace {

PFN_cuTensorMapEncodeTiled_v12000 get_encoder() {
    void* symbol = nullptr;
    cudaDriverEntryPointQueryResult query{};
    const auto status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &symbol, 12000,
                                                         cudaEnableDefault, &query);
    return status == cudaSuccess && query == cudaDriverEntryPointSuccess
               ? reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(symbol)
               : nullptr;
}

}

cudaError_t encode_routed_mxfp4_map(Matrix weight, RoutedTensorMap* map) {
    static_assert(sizeof(RoutedTensorMap) == sizeof(CUtensorMap));
    constexpr int tile = 128;
    constexpr int input_alignment = 32;
    if (map == nullptr || weight.data == nullptr || weight.scales == nullptr)
        return cudaErrorInvalidValue;
    if (weight.format != WeightFormat::mxfp4 || weight.rows <= 0 || weight.rows % tile != 0 ||
        weight.cols <= 0 || weight.cols % tile != 0 ||
        reinterpret_cast<uintptr_t>(weight.data) % input_alignment != 0 ||
        reinterpret_cast<uintptr_t>(weight.scales) % sizeof(unsigned) != 0) {
        return cudaErrorNotSupported;
    }
    static const auto encode = get_encoder();
    if (encode == nullptr)
        return cudaErrorNotSupported;
    CUtensorMap descriptor{};
    const cuuint64_t dimensions[]{
        static_cast<cuuint64_t>(weight.cols),
        static_cast<cuuint64_t>(weight.rows),
    };
    const cuuint64_t strides[]{static_cast<cuuint64_t>(weight.cols / 2)};
    const cuuint32_t box[]{tile, tile};
    const cuuint32_t element_strides[]{1, 1};
    const auto address = reinterpret_cast<CUdeviceptr>(weight.data);
    const auto status =
        encode(&descriptor, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 2,
               reinterpret_cast<void*>(address), dimensions, strides, box, element_strides,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS)
        return cudaErrorNotSupported;
    std::memcpy(map, &descriptor, sizeof(descriptor));
    return cudaSuccess;
}

}
