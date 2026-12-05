#include "sglang/ops/detail/expert_projection.h"

#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstring>

namespace sglang::deepseek_v41::packed_pipeline {
namespace {

constexpr int columns = 128;
constexpr int stage_k = 128;
constexpr int scale_width = 32;
constexpr int warp_size = 32;
constexpr int scale_columns = columns / warp_size;
constexpr int stages = 2;
constexpr int tmem_columns = 64;

struct alignas(1024) OperandTile {
    uint8_t activation[expert_tile_rows][stage_k];
    uint8_t weight[columns][stage_k];
    unsigned activation_scales[warp_size][scale_columns];
    unsigned weight_scales[warp_size][scale_columns];
};

struct Pipeline {
    unsigned long long barrier;
    unsigned tmem;
};

struct Projection {
    ExpertFp8Input input;
    const Matrix* weights;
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

template <bool Async, int Bytes>
__device__ void copy_segment(void* destination, const void* source, bool present = true) {
    if constexpr (Async) {
        const auto address = static_cast<unsigned>(__cvta_generic_to_shared(destination));
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;"
                     :
                     : "r"(address), "l"(source), "n"(Bytes), "r"(present ? Bytes : 0)
                     : "memory");
    } else if (present) {
        memcpy(destination, source, Bytes);
    } else {
        memset(destination, 0, Bytes);
    }
}

template <bool Async>
__device__ void stage_operands(OperandTile& operands, ExpertFp8Input input, Tile tile, int k) {
    constexpr int activation_bytes = sizeof(uint4);
    constexpr int weight_bytes = sizeof(uint64_t);
    constexpr int lanes_per_row = stage_k / activation_bytes;
    constexpr int row_stride = columns / lanes_per_row;
    const auto thread = static_cast<int>(threadIdx.x);
    const int lane = thread % lanes_per_row;
    const int first = thread / lanes_per_row;
    const int column = lane * activation_bytes;
    for (int row = first; row < expert_tile_rows; row += row_stride) {
        const bool present = tile.job.first_row + row < tile.job.end_row;
        const auto offset =
            present ? (static_cast<int64_t>(tile.job.first_row + row) * tile.weight.cols) + k : 0;
        copy_segment<Async, activation_bytes>(
            &operands.activation[row][swizzled_column(row, column)], input.values + offset + column,
            present);
    }
    const auto* data = static_cast<const uint8_t*>(tile.weight.data);
    for (int row = first; row < columns; row += row_stride) {
        const auto offset =
            (static_cast<int64_t>(tile.column + row) * tile.weight.cols) + k + column;
        copy_segment<Async, weight_bytes>(&operands.weight[row][swizzled_column(row, column)],
                                          data + (offset / 2));
    }
    const auto scale_stride = tile.weight.cols / scale_width;
    const auto scale_offset =
        (static_cast<int64_t>(tile.column + thread) * scale_stride) + (k / scale_width);
    copy_segment<Async, sizeof(unsigned)>(
        &operands.weight_scales[thread % warp_size][thread / warp_size],
        tile.weight.scales + scale_offset);
    if (thread < expert_tile_rows) {
        const bool present = tile.job.first_row + thread < tile.job.end_row;
        const auto offset =
            present ? (static_cast<int64_t>(tile.job.first_row + thread) * scale_stride) +
                          (k / scale_width)
                    : 0;
        copy_segment<Async, sizeof(unsigned)>(&operands.activation_scales[thread][0],
                                              input.scales + offset, present);
    }
    if constexpr (Async) {
        asm volatile("cp.async.commit_group;" ::: "memory");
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

__device__ void multiply(const OperandTile& operands, unsigned tmem, unsigned slot,
                         bool accumulate) {
    constexpr unsigned ue8m0 = 1U << 23;
    constexpr unsigned e2m1_a = 5U << 7;
    constexpr unsigned size = (columns / 16U << 24) | (expert_tile_rows / 8U << 17);
    const unsigned scale_a = tmem + expert_tile_rows + (slot * 2 * scale_columns);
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

__device__ void store_projection(__nv_bfloat16* output, Tile tile, unsigned tmem) {
    constexpr int fragment = 16;
    const unsigned fragment_address = tmem + ((threadIdx.x / warp_size) << 21);
#pragma unroll
    for (int base = 0; base < expert_tile_rows; base += fragment) {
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

template <bool Async>
__device__ void project(Projection projection, Tile tile, OperandTile (&operands)[stages],
                        Pipeline& pipeline) {
    constexpr int batch_stages = Async ? stages : 1;
    const auto barrier = static_cast<unsigned>(__cvta_generic_to_shared(&pipeline.barrier));
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(barrier) : "memory");
    }
    if (threadIdx.x < warp_size) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &pipeline.tmem, tmem_columns);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    bool phase = false;
    for (int k = 0; k < tile.weight.cols; k += batch_stages * stage_k) {
#pragma unroll
        for (int slot = 0; slot < batch_stages; ++slot) {
            if (k + (slot * stage_k) < tile.weight.cols) {
                stage_operands<Async>(operands[slot], projection.input, tile, k + (slot * stage_k));
            }
        }
        if constexpr (Async) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        } else {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        cuda::ptx::tcgen05_fence_before_thread_sync();
        __syncthreads();
        cuda::ptx::tcgen05_fence_after_thread_sync();
        if (threadIdx.x == 0) {
#pragma unroll
            for (int slot = 0; slot < batch_stages; ++slot) {
                if (k + (slot * stage_k) < tile.weight.cols) {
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
    store_projection(projection.output, tile, pipeline.tmem);
    __syncthreads();
    if (threadIdx.x < warp_size) {
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, pipeline.tmem, tmem_columns);
    }
}

__device__ bool supports_async(ExpertFp8Input input, Matrix weight) {
    return weight.format == WeightFormat::mxfp4 && weight.cols >= stage_k &&
           weight.cols % stage_k == 0 &&
           reinterpret_cast<uintptr_t>(input.values) % sizeof(uint4) == 0 &&
           reinterpret_cast<uintptr_t>(input.scales) % sizeof(unsigned) == 0 &&
           reinterpret_cast<uintptr_t>(weight.data) % sizeof(uint64_t) == 0 &&
           reinterpret_cast<uintptr_t>(weight.scales) % sizeof(unsigned) == 0;
}

template <bool Bounded>
__global__ __launch_bounds__(columns) void packed_expert_kernel(Projection projection) {
    const int column_tiles = projection.jobs.output_width / columns;
    const auto block = static_cast<int>(blockIdx.x);
    const int index = block / column_tiles;
    if constexpr (Bounded) {
        if (index >= *projection.active_jobs)
            return;
    }
    const auto job = projection.jobs.tiles[index];
    const Tile tile{job, (block % column_tiles) * columns, projection.weights[job.expert]};
    __shared__ OperandTile operands[stages];
    __shared__ Pipeline pipeline;
    if (supports_async(projection.input, tile.weight)) {
        project<true>(projection, tile, operands, pipeline);
    } else {
        project<false>(projection, tile, operands, pipeline);
    }
}
}

cudaError_t launch_expert(ExpertFp8Input input, const Matrix* weights, void* output,
                          ExpertFp8Jobs jobs, int64_t blocks, const int32_t* active_jobs,
                          cudaStream_t stream) {
    const Projection projection{
        input, weights, static_cast<__nv_bfloat16*>(output), jobs, active_jobs,
    };
    if (active_jobs == nullptr) {
        packed_expert_kernel<false><<<blocks, columns, 0, stream>>>(projection);
    } else {
        packed_expert_kernel<true><<<blocks, columns, 0, stream>>>(projection);
    }
    return cudaGetLastError();
}
}
