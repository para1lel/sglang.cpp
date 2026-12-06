#include "sglang/ops/deepseek_v41.h"

#include <cuda.h>
#include <cuda/ptx>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>

#include <bit>
#include <optional>
#include <type_traits>

namespace sglang::deepseek_v41::bf16_projection {
namespace {

constexpr int columns = 128;
constexpr int threads = 128;
constexpr int warp_size = 32;
constexpr int depth = 32;
constexpr int values_per_mma = 16;
constexpr int shared_alignment = 512;
constexpr int compact_width = 512;
constexpr int compact_reduction = 5120;
constexpr int compact_three_way_depth = 1728;

struct TensorMaps {
    CUtensorMap input;
    CUtensorMap weight;
};

struct Tile {
    int row;
    int column;
};

struct Extent {
    int rows;
    int width;
    int reduction;
};

struct StageBarrier {
    unsigned long long loaded;
    unsigned long long consumed;
};

template <int Rows> struct alignas(shared_alignment) Stage {
    __nv_bfloat16 weight[columns][depth];
    __nv_bfloat16 input[Rows][depth];
};

__device__ void initialize(StageBarrier& barrier) {
    const auto loaded = static_cast<unsigned>(__cvta_generic_to_shared(&barrier.loaded));
    const auto consumed = static_cast<unsigned>(__cvta_generic_to_shared(&barrier.consumed));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                 "mbarrier.init.shared::cta.b64 [%1], 1;" ::"r"(loaded),
                 "r"(consumed)
                 : "memory");
}

__device__ void wait_for(const unsigned long long* barrier, bool phase) {
    const auto address = static_cast<unsigned>(__cvta_generic_to_shared(barrier));
    asm volatile("{ .reg .pred complete;\n"
                 "WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 complete, [%0], %1;\n"
                 "@!complete bra.uni WAIT; }" ::"r"(address),
                 "r"(static_cast<unsigned>(phase))
                 : "memory");
}

template <int Rows>
__device__ void load_stage(Stage<Rows>& stage, const TensorMaps& maps, Tile origin, int k,
                           StageBarrier& barrier) {
    constexpr unsigned bytes = (columns + Rows) * depth * uint32_t{sizeof(__nv_bfloat16)};
    const auto loaded = static_cast<unsigned>(__cvta_generic_to_shared(&barrier.loaded));
    const auto weight = static_cast<unsigned>(__cvta_generic_to_shared(stage.weight));
    const auto input = static_cast<unsigned>(__cvta_generic_to_shared(stage.input));
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%2], [%3, {%4, %5}], [%0];\n"
                 "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%6], [%7, {%4, %8}], [%0];" ::"r"(loaded),
                 "r"(bytes), "r"(weight), "l"(&maps.weight), "r"(k), "r"(origin.column), "r"(input),
                 "l"(&maps.input), "r"(origin.row)
                 : "memory");
}

__device__ uint64_t operand_descriptor(const void* address) {
    constexpr uint64_t layout = uint64_t{4} << 61;
    constexpr uint64_t version = uint64_t{1} << 46;
    constexpr uint64_t stride = ((8 * uint64_t{depth} * sizeof(__nv_bfloat16)) / 16) << 32;
    constexpr uint64_t leading = uint64_t{1} << 16;
    return layout | version | stride | leading | (__cvta_generic_to_shared(address) >> 4);
}

template <int Rows>
__device__ void multiply(Stage<Rows>& stage, unsigned tmem, bool accumulate,
                         StageBarrier& barrier) {
    constexpr unsigned shape = (columns / 16U << 24) | (Rows / 8U << 17);
    constexpr unsigned bf16 = (1U << 4) | (1U << 7) | (1U << 10);
#pragma unroll
    for (int k = 0; k < depth; k += values_per_mma) {
        const auto weight = operand_descriptor(stage.weight[0] + k);
        const auto input = operand_descriptor(stage.input[0] + k);
        asm volatile(
            "{ .reg .pred accumulate;\n"
            "setp.ne.u32 accumulate, %4, 0;\n"
            "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, accumulate; }" ::"r"(tmem),
            "l"(weight), "l"(input), "r"(shape | bf16),
            "r"(static_cast<unsigned>(accumulate || k != 0))
            : "memory");
    }
    const auto consumed = static_cast<unsigned>(__cvta_generic_to_shared(&barrier.consumed));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(consumed)
                 : "memory");
}

template <int Rows, int Stages, int Splits>
__device__ void run_pipeline(Stage<Rows> (&stages)[Stages], StageBarrier (&barriers)[Stages],
                             const TensorMaps& maps, Extent extent, Tile origin, unsigned tmem) {
    const auto count = extent.reduction / depth;
#pragma unroll
    for (int slot = 0; slot < Stages; ++slot) {
        load_stage(stages[slot], maps, origin, slot * depth, barriers[slot]);
    }
    for (int tile = 0; tile < count; ++tile) {
        const int slot = tile % Stages;
        const bool phase = (tile / Stages) % 2 != 0;
        wait_for(&barriers[slot].loaded, phase);
        if constexpr (Splits == 1) {
            multiply(stages[slot], tmem, tile != 0, barriers[slot]);
        } else {
            constexpr int split_depth =
                Splits == 2 ? compact_reduction / 2 : compact_three_way_depth;
            constexpr int tiles_per_split = split_depth / depth;
            const auto split = static_cast<unsigned>(tile / tiles_per_split);
            multiply(stages[slot], tmem + (split * Rows), tile % tiles_per_split != 0,
                     barriers[slot]);
        }
        const int following = tile + Stages;
        if (following < count) {
            wait_for(&barriers[slot].consumed, phase);
            load_stage(stages[slot], maps, origin, following * depth, barriers[slot]);
        }
    }
    const bool final_phase = ((count / Stages) - 1) % 2 != 0;
#pragma unroll
    for (int slot = 0; slot < Stages; ++slot) {
        wait_for(&barriers[slot].consumed, final_phase);
    }
}

template <int Splits, int Rows, int Fragment>
__device__ void load_results(float (&results)[Fragment], unsigned address) {
    unsigned values[Fragment];
    cuda::ptx::tcgen05_ld_32x32b(values, address);
    cuda::ptx::tcgen05_wait_ld();
#pragma unroll
    for (int i = 0; i < Fragment; ++i) {
        results[i] = __uint_as_float(values[i]);
    }
#pragma unroll
    for (int split = 1; split < Splits; ++split) {
        cuda::ptx::tcgen05_ld_32x32b(values, address + static_cast<unsigned>(split * Rows));
        cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < Fragment; ++i) {
            results[i] = __fadd_rn(results[i], __uint_as_float(values[i]));
        }
    }
}

template <int Rows, int Splits, typename Output>
__device__ void store(Output* output, Extent extent, Tile origin, unsigned tmem) {
    constexpr int fragment = 8;
    const auto address = tmem + ((threadIdx.x / warp_size) << 21);
    const int column = origin.column + static_cast<int>(threadIdx.x);
#pragma unroll
    for (int base = 0; base < Rows; base += fragment) {
        float results[fragment];
        load_results<Splits, Rows>(results, address + base);
#pragma unroll
        for (int i = 0; i < fragment; ++i) {
            const int row = origin.row + base + i;
            if (row < extent.rows && column < extent.width) {
                const auto offset = (static_cast<int64_t>(row) * extent.width) + column;
                const auto value = results[i];
                if constexpr (std::is_same_v<Output, float>) {
                    output[offset] = value;
                } else {
                    output[offset] = __float2bfloat16(value);
                }
            }
        }
    }
}

template <int Rows, int Splits, typename Output>
__global__ __launch_bounds__(threads) void project(const __grid_constant__ TensorMaps maps,
                                                   Output* output, Extent extent) {
    constexpr int stages = Rows <= 32 ? 4 : 2;
    constexpr unsigned tmem_size = Rows * Splits;
    constexpr int tmem_columns = static_cast<int>(std::bit_ceil(tmem_size < 32U ? 32U : tmem_size));
    __shared__ Stage<Rows> buffers[stages];
    __shared__ StageBarrier barriers[stages];
    __shared__ unsigned tmem;
    const Tile origin{
        static_cast<int>(blockIdx.y) * Rows,
        static_cast<int>(blockIdx.x) * columns,
    };
    if (threadIdx.x == 0) {
#pragma unroll
        for (auto& barrier : barriers) {
            initialize(barrier);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (threadIdx.x < warp_size) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &tmem, tmem_columns);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        run_pipeline<Rows, stages, Splits>(buffers, barriers, maps, extent, origin, tmem);
    }
    cuda::ptx::tcgen05_fence_before_thread_sync();
    __syncthreads();
    cuda::ptx::tcgen05_fence_after_thread_sync();
    store<Rows, Splits>(output, extent, origin, tmem);
    __syncthreads();
    if (threadIdx.x < warp_size) {
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, tmem, tmem_columns);
    }
}

PFN_cuTensorMapEncodeTiled_v12000 get_encoder() {
    void* symbol = nullptr;
    const auto status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &symbol, 12000,
                                                         cudaEnableDefault, nullptr);
    return status == cudaSuccess ? reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(symbol)
                                 : nullptr;
}

struct OperandShape {
    int rows;
    int tile_rows;
    int reduction;
};

bool encode_operand(PFN_cuTensorMapEncodeTiled_v12000 encoder, CUtensorMap& map, const void* input,
                    OperandShape shape) {
    const cuuint64_t dimensions[]{
        static_cast<cuuint64_t>(shape.reduction),
        static_cast<cuuint64_t>(shape.rows),
    };
    const cuuint64_t strides[]{dimensions[0] * sizeof(__nv_bfloat16)};
    const cuuint32_t tile[]{depth, static_cast<cuuint32_t>(shape.tile_rows)};
    const cuuint32_t element_strides[]{1, 1};
    const auto address = reinterpret_cast<CUdeviceptr>(input);
    return encoder(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(address),
                   dimensions, strides, tile, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                   CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

struct Projection {
    const void* input;
    Matrix weight;
    void* output;
    Scalar output_type;
    int rows;
};

template <int Rows, int Splits = 1>
std::optional<cudaError_t> launch_tile(const Projection& operands, cudaStream_t stream) {
    static const auto encoder = get_encoder();
    TensorMaps maps{};
    const Extent extent{operands.rows, operands.weight.rows, operands.weight.cols};
    if (encoder == nullptr ||
        !encode_operand(encoder, maps.input, operands.input,
                        {extent.rows, Rows, extent.reduction}) ||
        !encode_operand(encoder, maps.weight, operands.weight.data,
                        {extent.width, columns, extent.reduction})) {
        return std::nullopt;
    }
    const dim3 grid(((extent.width - 1) / columns) + 1, ((extent.rows - 1) / Rows) + 1);
    if constexpr (Splits == 1) {
        if (operands.output_type != Scalar::fp32) {
            project<Rows, Splits><<<grid, threads, 0, stream>>>(
                maps, static_cast<__nv_bfloat16*>(operands.output), extent);
            return cudaGetLastError();
        }
    }
    project<Rows, Splits>
        <<<grid, threads, 0, stream>>>(maps, static_cast<float*>(operands.output), extent);
    return cudaGetLastError();
}

std::optional<cudaError_t> launch_compact(const Projection& operands, cudaStream_t stream) {
    const int rows = operands.rows;
    if (rows <= 8) {
        return launch_tile<8, 3>(operands, stream);
    }
    if (rows < 16) {
        return launch_tile<16, 2>(operands, stream);
    }
    if (rows == 16) {
        return launch_tile<16, 3>(operands, stream);
    }
    if (rows <= 24) {
        return launch_tile<32, 2>(operands, stream);
    }
    return launch_tile<32, 3>(operands, stream);
}
}

extern std::optional<cudaError_t> launch(const void* input, Matrix weight, void* output,
                                         int32_t rows, Scalar output_type, cudaStream_t stream) {
    const auto pointers =
        reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(weight.data);
    if (rows <= 0 || rows > 65535 * 128 || weight.format != WeightFormat::bf16 ||
        weight.rows < columns || weight.cols < depth * 4 || weight.cols % (depth * 4) != 0 ||
        (pointers & 15U) != 0 || input == nullptr || weight.data == nullptr || output == nullptr) {
        return std::nullopt;
    }
    const Projection operands{input, weight, output, output_type, rows};
    const bool compact_split = rows <= 24 || rows == 32;
    if (compact_split && weight.rows == compact_width && weight.cols == compact_reduction &&
        output_type == Scalar::fp32) {
        return launch_compact(operands, stream);
    }
    if (rows <= 8) {
        return launch_tile<8>(operands, stream);
    }
    if (rows <= 16) {
        return launch_tile<16>(operands, stream);
    }
    if (rows <= 32) {
        return launch_tile<32>(operands, stream);
    }
    if (rows <= 64) {
        return launch_tile<64>(operands, stream);
    }
    return launch_tile<128>(operands, stream);
}
}
