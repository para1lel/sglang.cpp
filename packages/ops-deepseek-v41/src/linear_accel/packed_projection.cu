#include "sglang/ops/deepseek_v41.h"

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <cuda_fp8.h>
#include <cuda/ptx>

#include <optional>

#include <bit>
#include <cstdint>

namespace sglang::deepseek_v41::packed_pipeline {
namespace {

constexpr int warp_size = 32;
constexpr int columns = 128;
constexpr int depth = 128;
constexpr int scale_group = 32;
constexpr int scale_columns = columns / scale_group;
constexpr int threads = 128;
constexpr int prefill_rows = 128;

template <int Rows> constexpr int standard_stage_count = Rows == prefill_rows ? 3 : 4;

template <int Rows, bool CompactOutput = false>
constexpr int stage_count = CompactOutput ? 8 : standard_stage_count<Rows>;

constexpr int packed_bf16_stages = 8;

struct Operands {
    const uint8_t* values;
    const uint8_t* scales;
    uint8_t* output;
    uint8_t* output_scales;
    __nv_bfloat16* bf16;
};

struct Tile {
    int row;
    int end_row;
    int column;
    int end_column;
    int group;
    int groups;
};

template <int Rows> struct alignas(1024) Stage {
    uint8_t activation[Rows][depth];
    uint8_t weight[columns][depth];
    unsigned activation_scales[warp_size][scale_columns];
    unsigned weight_scales[warp_size][scale_columns];
};

struct Pipeline {
    unsigned long long barrier;
    unsigned long long ready;
    unsigned tmem;
};

__device__ uint64_t operand_descriptor(const void* address) {
    constexpr uint64_t swizzle = uint64_t{2} << 61;
    constexpr uint64_t version = uint64_t{1} << 46;
    constexpr uint64_t stride = uint64_t{8 * depth / 16} << 32;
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

__device__ void wait_for_stage(unsigned barrier, bool phase) {
    asm volatile("{ .reg .pred ready;\n"
                 "WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 ready, [%0], %1;\n"
                 "@!ready bra.uni WAIT; }" ::"r"(barrier),
                 "r"(static_cast<unsigned>(phase))
                 : "memory");
}

struct TensorMaps {
    CUtensorMap activations;
    CUtensorMap weights;
};

struct OperandMaps {
    const CUtensorMap* activations;
    const CUtensorMap* weights;
};

template <int Rows>
__device__ void stage_operands(Stage<Rows>& stage, OperandMaps maps, unsigned barrier, Tile tile,
                               int k) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
                     static_cast<unsigned>(__cvta_generic_to_shared(stage.activation))),
                 "l"(maps.activations), "r"(k), "r"(tile.group), "r"(tile.row), "r"(barrier)
                 : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"(
                     static_cast<unsigned>(__cvta_generic_to_shared(stage.weight))),
                 "l"(maps.weights), "r"(k), "r"(tile.column), "r"(barrier)
                 : "memory");
}

template <int Rows, bool CoalescedScales>
__device__ void stage_scales(Stage<Rows>& stage, Operands operands, Matrix weight, Tile tile,
                             int k) {
    const auto lane = static_cast<int>(threadIdx.x);
    const auto row =
        CoalescedScales ? (lane / scale_columns) + ((lane % scale_columns) * warp_size) : lane;
    const int weight_row = tile.column + row;
    const auto stride = weight.cols / scale_group;
    const auto scale_offset =
        (static_cast<int64_t>(weight_row / scale_group) * stride) + (k / scale_group);
    stage.weight_scales[row % warp_size][row / warp_size] =
        weight_row < tile.end_column
            ? *reinterpret_cast<const unsigned*>(weight.scales + scale_offset)
            : 0x7f7f7f7fU;
    if (row < Rows) {
        const auto group_row = (static_cast<int64_t>(tile.row + row) * tile.groups) + tile.group;
        const auto offset = (group_row * stride) + (k / scale_group);
        stage.activation_scales[row % warp_size][row / warp_size] =
            tile.row + row < tile.end_row
                ? *reinterpret_cast<const unsigned*>(operands.scales + offset)
                : 0x7f7f7f7fU;
    }
}

template <int Rows>
__device__ void multiply(Stage<Rows>& stage, unsigned tmem, int slot, bool accumulate) {
    constexpr unsigned instruction = (columns / 16U << 24) | (Rows / 8U << 17) | (1U << 23);
    const auto scale_a = tmem + Rows + (static_cast<unsigned>(slot) * (2 * scale_columns));
    const auto scale_b = scale_a + scale_columns;
    copy_scales(scale_a, stage.weight_scales);
    copy_scales(scale_b, stage.activation_scales);
#pragma unroll
    for (unsigned chunk = 0; chunk < depth / scale_group; ++chunk) {
        const auto a = operand_descriptor(stage.weight[0] + chunk * scale_group);
        const auto b = operand_descriptor(stage.activation[0] + chunk * scale_group);
        const auto descriptor = instruction | (chunk << 29) | (chunk << 4);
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

__device__ unsigned scale_exponent(float maximum) {
    const auto bits = __float_as_uint(fmaxf(maximum, 1.e-4F) * (1.0F / 448.0F));
    return ((bits + 0x007fffffU) & 0x7f800000U) >> 23;
}

__device__ float reciprocal_scale(unsigned exponent) {
    return exponent == 255 ? 0.0F : __uint_as_float((254U - exponent) << 23);
}

__device__ void quantize(Operands operands, int64_t offset, __nv_bfloat16 rounded, bool present) {
    const float value = __bfloat162float(rounded);
    float maximum = fabsf(value);
#pragma unroll
    for (int delta = warp_size / 2; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, delta));
    }
    if (present) {
        const auto exponent = scale_exponent(maximum);
        const float inverse = reciprocal_scale(exponent);
        operands.output[offset] = __nv_fp8_e4m3(value * inverse).__x;
        if (threadIdx.x % warp_size == 0) {
            operands.output_scales[offset / scale_group] = static_cast<uint8_t>(exponent);
        }
    }
}

template <int Rows, bool Quantize>
__device__ void store(Operands operands, Matrix weight, Tile tile, unsigned tmem) {
    constexpr int fragment = 8;
    const unsigned address = tmem + ((threadIdx.x / warp_size) << 21);
#pragma unroll
    for (int base = 0; base < Rows; base += fragment) {
        unsigned values[fragment];
        cuda::ptx::tcgen05_ld_32x32b(values, address + base);
        cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < fragment; ++i) {
            const int row = tile.row + base + i;
            const int column = tile.column + static_cast<int>(threadIdx.x);
            const auto offset = (static_cast<int64_t>(row) * weight.rows) + column;
            const bool present = row < tile.end_row && column < tile.end_column;
            const auto rounded = __float2bfloat16(__uint_as_float(values[i]));
            if constexpr (Quantize) {
                quantize(operands, offset, rounded, present);
            } else if (present) {
                operands.bf16[offset] = rounded;
            }
        }
    }
}

template <int Rows>
__device__ void store_split(unsigned tmem, Operands operands, Matrix weight, Tile tile, int slice) {
    __shared__ float partial[Rows * columns];
    constexpr int fragment = 8;
    const auto lane = static_cast<int>(threadIdx.x);
    const unsigned address = tmem + ((threadIdx.x / warp_size) << 21);
#pragma unroll
    for (int base = 0; base < Rows; base += fragment) {
        unsigned values[fragment];
        cuda::ptx::tcgen05_ld_32x32b(values, address + base);
        cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < fragment; ++i) {
            partial[((base + i) * columns) + lane] = __uint_as_float(values[i]);
        }
    }
    using Cluster = cooperative_groups::cluster_group;
    Cluster::sync();
    if (slice == 0) {
        const float* peer = Cluster::map_shared_rank(partial, 1);
        const int column = tile.column + lane;
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const int row = tile.row + i;
            const int index = (i * columns) + lane;
            if (row < tile.end_row && column < tile.end_column) {
                const auto offset = (static_cast<int64_t>(row) * weight.rows) + column;
                operands.bf16[offset] = __float2bfloat16(__fadd_rn(partial[index], peer[index]));
            }
        }
    }
    Cluster::sync();
}

template <int Rows, bool Quantize, bool CompactOutput = false, int Slices = 1,
          int Stages = stage_count<Rows, CompactOutput>>
__device__ void project_tile(OperandMaps maps, Operands operands, Matrix weight, Tile tile,
                             Stage<Rows> (&buffers)[Stages], Pipeline& pipeline, int slice = 0) {
    constexpr int stages = Stages;
    constexpr unsigned required_columns = Rows + (2 * scale_columns * stages);
    constexpr int tmem_columns = static_cast<int>(std::bit_ceil(required_columns));
    constexpr bool coalesced_scales = !CompactOutput && stages != standard_stage_count<Rows>;
    const unsigned barrier = __cvta_generic_to_shared(&pipeline.barrier);
    const unsigned ready = __cvta_generic_to_shared(&pipeline.ready);
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                     "mbarrier.init.shared::cta.b64 [%1], 1;\n"
                     "fence.proxy.async.shared::cta;" ::"r"(barrier),
                     "r"(ready)
                     : "memory");
    }
    if (threadIdx.x < warp_size) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &pipeline.tmem, tmem_columns);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    bool phase = false;
    constexpr int step = stages * depth;
    const int slice_width = weight.cols / Slices;
    const int begin = slice * slice_width;
    const int end = begin + slice_width;
    for (int k = begin; k < end; k += step) {
        const int active_stages = CompactOutput ? stages : min(stages, (end - k) / depth);
        if (threadIdx.x == 0) {
            const unsigned bytes = active_stages * depth * (Rows + columns);
            asm volatile(
                "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(ready),
                "r"(bytes)
                : "memory");
#pragma unroll
            for (int i = 0; i < active_stages; ++i) {
                stage_operands(buffers[i], maps, ready, tile, k + (i * depth));
            }
        }
#pragma unroll
        for (int i = 0; i < active_stages; ++i) {
            stage_scales<Rows, coalesced_scales>(buffers[i], operands, weight, tile,
                                                 k + (i * depth));
        }
        wait_for_stage(ready, phase);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        cuda::ptx::tcgen05_fence_before_thread_sync();
        __syncthreads();
        cuda::ptx::tcgen05_fence_after_thread_sync();
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < active_stages; ++i) {
                multiply(buffers[i], pipeline.tmem, i, k != begin || i != 0);
            }
            asm volatile(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(barrier)
                : "memory");
        }
        wait_for_stage(barrier, phase);
        phase = !phase;
        cuda::ptx::tcgen05_fence_after_thread_sync();
    }
    if constexpr (Slices == 2) {
        store_split<Rows>(pipeline.tmem, operands, weight, tile, slice);
    } else {
        store<Rows, Quantize>(operands, weight, tile, pipeline.tmem);
    }
    __syncthreads();
    if (threadIdx.x < warp_size) {
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, pipeline.tmem, tmem_columns);
    }
}

template <int Rows, bool Quantize, bool CompactOutput = false, int Slices = 1,
          int Stages = stage_count<Rows, CompactOutput>>
__global__ __launch_bounds__(threads) void project(const __grid_constant__ TensorMaps maps,
                                                   Operands operands, Matrix weight, int rows) {
    __shared__ Stage<Rows> buffers[Stages];
    __shared__ Pipeline pipeline;
    const auto groups = static_cast<int>(gridDim.z);
    const auto group = static_cast<int>(blockIdx.z);
    const int group_columns = weight.rows / groups;
    const int row = static_cast<int>(blockIdx.y) * Rows;
    const auto slice = static_cast<int>(blockIdx.x) % Slices;
    const int column = (group * group_columns) + (static_cast<int>(blockIdx.x) / Slices * columns);
    const Tile tile{row, rows, column, (group + 1) * group_columns, group, groups};
    project_tile<Rows, Quantize, CompactOutput, Slices>(
        {&maps.activations, &maps.weights}, operands, weight, tile, buffers, pipeline, slice);
}

struct JoinedWeights {
    CUtensorMap second_map;
    Bf16Projection first;
    Bf16Projection second;
};

template <int Rows, int Slices = 1, int Stages = stage_count<Rows>, bool RowTiles = false>
__global__ __launch_bounds__(threads) void project_pair(const __grid_constant__ TensorMaps maps,
                                                        const __grid_constant__ JoinedWeights pair,
                                                        Operands operands, int rows) {
    __shared__ Stage<Rows> buffers[Stages];
    __shared__ Pipeline pipeline;
    const auto slice = static_cast<int>(blockIdx.x) % Slices;
    const auto column = (static_cast<int>(blockIdx.x) / Slices) * columns;
    const bool first = column < pair.first.weight.rows;
    const auto projection = first ? pair.first : pair.second;
    const auto offset = first ? column : column - pair.first.weight.rows;
    const int row = RowTiles ? static_cast<int>(blockIdx.y) * Rows : 0;
    const Tile tile{row, rows, offset, projection.weight.rows, 0, 1};
    const OperandMaps operands_maps{&maps.activations, first ? &maps.weights : &pair.second_map};
    operands.bf16 = static_cast<__nv_bfloat16*>(projection.output);
    project_tile<Rows, false, false, Slices, Stages>(operands_maps, operands, projection.weight,
                                                     tile, buffers, pipeline, slice);
}

PFN_cuTensorMapEncodeTiled_v12000 get_encoder() {
    void* symbol = nullptr;
    const auto status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &symbol, 12000,
                                                         cudaEnableDefault, nullptr);
    return status == cudaSuccess ? reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(symbol)
                                 : nullptr;
}

struct Shape {
    int rows;
    int groups;
};

struct PrefillInput {
    const __nv_bfloat16* input;
    uint8_t* packed;
    uint8_t* scales;
};

__global__ void quantize_prefill(PrefillInput prefill, int64_t groups) {
    const auto i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    constexpr int lanes_per_group = 8;
    const auto group = i / lanes_per_group;
    if (group >= groups) {
        return;
    }
    const uint2 value = reinterpret_cast<const uint2*>(prefill.input)[i];
    const float a = __uint_as_float(value.x << 16);
    const float b = __uint_as_float(value.x & 0xffff0000U);
    const float c = __uint_as_float(value.y << 16);
    const float d = __uint_as_float(value.y & 0xffff0000U);
    auto maximum = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    const unsigned mask = 0xffU << (threadIdx.x & 24U);
    for (int delta = 4; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, delta));
    }
    const auto exponent = scale_exponent(maximum);
    const float inverse = reciprocal_scale(exponent);
    const unsigned lo =
        __nv_cvt_float2_to_fp8x2({a * inverse, b * inverse}, __NV_SATFINITE, __NV_E4M3);
    const unsigned hi =
        __nv_cvt_float2_to_fp8x2({c * inverse, d * inverse}, __NV_SATFINITE, __NV_E4M3);
    reinterpret_cast<unsigned*>(prefill.packed)[i] = lo | (hi << 16);
    if (i % lanes_per_group == 0) {
        prefill.scales[group] = static_cast<uint8_t>(exponent);
    }
}

template <int Rows>
bool encode_activations(PFN_cuTensorMapEncodeTiled_v12000 encode, CUtensorMap& map, uint8_t* values,
                        Shape shape, int32_t reduction) {
    const auto [rows, groups] = shape;
    const auto width = static_cast<cuuint64_t>(reduction);
    const cuuint64_t a_shape[]{
        width,
        static_cast<cuuint64_t>(groups),
        static_cast<cuuint64_t>(rows),
    };
    const cuuint64_t a_stride[]{width, width * static_cast<cuuint64_t>(groups)};
    const cuuint32_t a_tile[]{depth, 1, Rows};
    const cuuint32_t strides[]{1, 1, 1};
    return encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, values, a_shape, a_stride, a_tile,
                  strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                  CU_TENSOR_MAP_L2_PROMOTION_NONE,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool encode_weight(PFN_cuTensorMapEncodeTiled_v12000 encode, CUtensorMap& map, Matrix weight) {
    const auto width = static_cast<cuuint64_t>(weight.cols);
    const cuuint64_t shape[]{width, static_cast<cuuint64_t>(weight.rows)};
    const cuuint64_t stride[]{width};
    const cuuint32_t tile[]{depth, columns};
    const cuuint32_t strides[]{1, 1};
    const auto address = reinterpret_cast<CUdeviceptr>(weight.data);
    return encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, reinterpret_cast<void*>(address), shape,
                  stride, tile, strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                  CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

cudaError_t pack_activation(PrefillInput prefill, int64_t values, cudaStream_t stream) {
    constexpr int quantize_threads = 256;
    constexpr int64_t values_per_block = static_cast<int64_t>(quantize_threads) * 4;
    const auto blocks = ((values - 1) / values_per_block) + 1;
    quantize_prefill<<<blocks, quantize_threads, 0, stream>>>(prefill, values / scale_group);
    return cudaGetLastError();
}

constexpr int narrow_features = 16;
constexpr int narrow_rows = 8;
constexpr int narrow_reduction = 5120;
constexpr int narrow_chunk = 512;
constexpr int narrow_warps = 4;
constexpr int narrow_stages = 3;

struct NarrowTile {
    unsigned weight[narrow_features][depth / sizeof(unsigned)];
    unsigned activation[narrow_rows][depth / sizeof(unsigned)];
};

__device__ uint2 unpack_fp8(unsigned packed) {
    uint2 result;
    asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2;"
        "cvt.rn.f16x2.e4m3x2 %0, lo; cvt.rn.f16x2.e4m3x2 %1, hi; }"
        : "=r"(result.x), "=r"(result.y)
        : "r"(packed));
    return result;
}

__device__ uint2 load_fp8(const unsigned* row, uint2 position) {
    const unsigned swizzle = (position.x % 8) * 4;
    return unpack_fp8(row[position.y ^ swizzle]);
}

__device__ float4 narrow_dot(uint2 w0, uint2 w1, uint2 w2, uint2 w3, uint2 x0, uint2 x1) {
    float4 sum;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{0f00000000,0f00000000,0f00000000,0f00000000};"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%10,%11,%12,%13}, {%14,%15}, {%0,%1,%2,%3};"
        : "=&f"(sum.x), "=&f"(sum.y), "=&f"(sum.z), "=&f"(sum.w)
        : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "r"(x0.x), "r"(x0.y), "r"(w2.x), "r"(w3.x),
          "r"(w2.y), "r"(w3.y), "r"(x1.x), "r"(x1.y));
    return sum;
}

__device__ float narrow_scale(uint8_t byte) {
    if (byte == 0) {
        return __uint_as_float(0x00400000U);
    }
    if (byte == 255) {
        return __uint_as_float(0x7fffffffU);
    }
    return __uint_as_float(static_cast<unsigned>(byte) << 23);
}

__device__ void load_narrow_tile(void* output, const CUtensorMap* map, int2 coord,
                                 unsigned barrier) {
    const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(output));
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2,%3}], [%4];" ::"r"(shared),
                 "l"(map), "r"(coord.x), "r"(coord.y), "r"(barrier)
                 : "memory");
}

constexpr int narrow_chunks = narrow_reduction / narrow_chunk;
constexpr int narrow_tiles = narrow_chunk / depth;
struct NarrowWork {
    NarrowTile operands[narrow_stages][narrow_tiles];
    unsigned long long ready[narrow_stages];
    unsigned long long consumed[narrow_stages];
};

struct NarrowScales {
    const uint8_t* weight;
    const uint8_t* activation0;
    const uint8_t* activation1;
};

__device__ __forceinline__ void load_narrow_pair(NarrowWork& work, OperandMaps maps, int2 origin) {
    constexpr int stage_bytes = narrow_tiles * sizeof(NarrowTile);
    for (int chunk = 0; chunk < narrow_chunks; ++chunk) {
        const int stage = chunk % narrow_stages;
        const bool phase = ((chunk / narrow_stages) % 2) != 0;
        if (chunk >= narrow_stages) {
            wait_for_stage(__cvta_generic_to_shared(work.consumed + stage), !phase);
        }
        const auto barrier = static_cast<unsigned>(__cvta_generic_to_shared(work.ready + stage));
        asm volatile(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(barrier),
            "r"(stage_bytes)
            : "memory");
#pragma unroll
        for (int tile = 0; tile < narrow_tiles; ++tile) {
            auto& shared = work.operands[stage][tile];
            const int k = (chunk * narrow_chunk) + (tile * depth);
            load_narrow_tile(shared.weight, maps.weights, {k, origin.x}, barrier);
            load_narrow_tile(shared.activation, maps.activations, {k, origin.y}, barrier);
        }
    }
}

__device__ __forceinline__ float4 accumulate_narrow(NarrowWork& work, NarrowScales scales) {
    float4 sum{};
    const auto lane = threadIdx.x % warp_size;
    const auto warp = threadIdx.x / warp_size;
    const auto feature_lane = lane / 4;
    const auto k_lane = lane % 4;
    for (int chunk = 0; chunk < narrow_chunks; ++chunk) {
        const int stage = chunk % narrow_stages;
        const bool phase = ((chunk / narrow_stages) % 2) != 0;
        wait_for_stage(__cvta_generic_to_shared(work.ready + stage), phase);
        const auto& shared = work.operands[stage][warp];
#pragma unroll
        for (unsigned group = 0; group < depth / scale_group; ++group) {
            constexpr unsigned word_elements = scale_group / sizeof(unsigned);
            const auto k = (group * word_elements) + k_lane;
            const auto scale = (((chunk * narrow_chunk) + (warp * depth)) / scale_group) + group;
            const auto w0 = load_fp8(shared.weight[feature_lane], {feature_lane, k});
            const auto w1 = load_fp8(shared.weight[feature_lane + 8], {feature_lane + 8, k});
            const auto w2 = load_fp8(shared.weight[feature_lane], {feature_lane, k + 4});
            const auto w3 = load_fp8(shared.weight[feature_lane + 8], {feature_lane + 8, k + 4});
            const auto x0 = load_fp8(shared.activation[feature_lane], {feature_lane, k});
            const auto x1 = load_fp8(shared.activation[feature_lane], {feature_lane, k + 4});
            const float4 dot = narrow_dot(w0, w1, w2, w3, x0, x1);
            const float weight_scale = narrow_scale(scales.weight[scale]);
            const float scale0 = __fmul_rn(weight_scale, narrow_scale(scales.activation0[scale]));
            const float scale1 = __fmul_rn(weight_scale, narrow_scale(scales.activation1[scale]));
            sum.x = __fmaf_rn(dot.x, scale0, sum.x);
            sum.y = __fmaf_rn(dot.y, scale1, sum.y);
            sum.z = __fmaf_rn(dot.z, scale0, sum.z);
            sum.w = __fmaf_rn(dot.w, scale1, sum.w);
        }
        __syncwarp();
        if (lane == 0) {
            const auto done =
                static_cast<unsigned>(__cvta_generic_to_shared(work.consumed + stage));
            asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(done)
                         : "memory");
        }
    }
    return sum;
}

__global__ void project_narrow_pair(const __grid_constant__ TensorMaps maps,
                                    const __grid_constant__ JoinedWeights pair,
                                    const uint8_t* activation_scales, int rows) {
    alignas(1024) __shared__ NarrowWork work;
    __shared__ float partial[narrow_warps][narrow_rows][narrow_features];
    const int lane = static_cast<int>(threadIdx.x) % warp_size;
    const int warp = static_cast<int>(threadIdx.x) / warp_size;
    const int row = static_cast<int>(blockIdx.y) * narrow_rows;
    const int feature = static_cast<int>(blockIdx.x) * narrow_features;
    const bool first = feature < pair.first.weight.rows;
    const Bf16Projection projection = first ? pair.first : pair.second;
    const int column = first ? feature : feature - pair.first.weight.rows;
    if (threadIdx.x < narrow_stages) {
        const auto fill = static_cast<unsigned>(__cvta_generic_to_shared(work.ready + threadIdx.x));
        const auto done =
            static_cast<unsigned>(__cvta_generic_to_shared(work.consumed + threadIdx.x));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                     "mbarrier.init.shared::cta.b64 [%1], %2;\n"
                     "fence.proxy.async.shared::cta;" ::"r"(fill),
                     "r"(done), "r"(narrow_warps)
                     : "memory");
    }
    __syncthreads();
    if (warp == narrow_warps) {
        if (lane == 0) {
            load_narrow_pair(work, {&maps.activations, first ? &maps.weights : &pair.second_map},
                             {column, row});
        }
        return;
    }
    const int feature_lane = lane / 4;
    const int token = 2 * (lane % 4);
    constexpr int scales = narrow_reduction / scale_group;
    const auto weight_group = static_cast<int64_t>(column / scale_group);
    const int row0 = row + token;
    const int row1 = row0 + 1;
    const NarrowScales inputs{
        projection.weight.scales + (weight_group * scales),
        activation_scales + (static_cast<int64_t>(row0 < rows ? row0 : 0) * scales),
        activation_scales + (static_cast<int64_t>(row1 < rows ? row1 : 0) * scales),
    };
    const auto sum = accumulate_narrow(work, inputs);
    partial[warp][token][feature_lane] = sum.x;
    partial[warp][token + 1][feature_lane] = sum.y;
    partial[warp][token][feature_lane + 8] = sum.z;
    partial[warp][token + 1][feature_lane + 8] = sum.w;
    asm volatile("bar.sync 1, %0;" ::"n"(narrow_warps * warp_size) : "memory");
#pragma unroll
    for (int token_row = warp; token_row < narrow_rows; token_row += narrow_warps) {
        const int output_row = row + token_row;
        if (output_row >= rows || lane >= narrow_features) {
            continue;
        }
        float result = 0.0F;
#pragma unroll
        for (const auto& part : partial) {
            result = __fadd_rn(result, part[token_row][lane]);
        }
        auto* output = static_cast<__nv_bfloat16*>(projection.output);
        output[(output_row * projection.weight.rows) + column + lane] = __float2bfloat16(result);
    }
}

template <unsigned Height>
bool encode_narrow(PFN_cuTensorMapEncodeTiled_v12000 encode, CUdeviceptr source, CUtensorMap& map,
                   int rows) {
    const cuuint64_t shape[]{narrow_reduction, static_cast<cuuint64_t>(rows)};
    const cuuint64_t stride[]{narrow_reduction};
    const cuuint32_t tile[]{depth, Height};
    const cuuint32_t strides[]{1, 1};
    return encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, reinterpret_cast<void*>(source), shape,
                  stride, tile, strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                  CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

std::optional<cudaError_t> launch_narrow_pair(PrefillInput source, Bf16Projection first,
                                              Bf16Projection second, int rows,
                                              cudaStream_t stream) {
    static const auto encode = get_encoder();
    TensorMaps maps{};
    JoinedWeights pair{{}, first, second};
    if (encode == nullptr ||
        !encode_narrow<narrow_rows>(encode, reinterpret_cast<CUdeviceptr>(source.packed),
                                    maps.activations, rows) ||
        !encode_narrow<narrow_features>(encode, reinterpret_cast<CUdeviceptr>(first.weight.data),
                                        maps.weights, first.weight.rows) ||
        !encode_narrow<narrow_features>(encode, reinterpret_cast<CUdeviceptr>(second.weight.data),
                                        pair.second_map, second.weight.rows)) {
        return std::nullopt;
    }
    if (const auto status =
            pack_activation(source, static_cast<int64_t>(rows) * narrow_reduction, stream);
        status != cudaSuccess) {
        return status;
    }
    const auto blocks = (first.weight.rows + second.weight.rows) / narrow_features;
    const dim3 grid(blocks, ((rows - 1) / narrow_rows) + 1);
    project_narrow_pair<<<grid, (narrow_warps + 1) * warp_size, 0, stream>>>(maps, pair,
                                                                             source.scales, rows);
    return cudaGetLastError();
}

template <int Rows, bool CompactOutput = false, int Slices = 1,
          int Stages = stage_count<Rows, CompactOutput>>
std::optional<cudaError_t> launch_tile(Operands operands, Matrix weight, Shape shape,
                                       cudaStream_t stream, PrefillInput prefill = PrefillInput{}) {
    static const auto encode = get_encoder();
    TensorMaps maps{};
    const auto address = reinterpret_cast<CUdeviceptr>(operands.values);
    if (encode == nullptr ||
        !encode_activations<Rows>(encode, maps.activations, reinterpret_cast<uint8_t*>(address),
                                  shape, weight.cols) ||
        !encode_weight(encode, maps.weights, weight)) {
        return std::nullopt;
    }
    const auto [rows, groups] = shape;
    const auto columns_per_group = weight.rows / groups;
    const dim3 grid(((columns_per_group - 1) / columns) + 1, ((rows - 1) / Rows) + 1, groups);
    if (prefill.input != nullptr) {
        if (const auto status =
                pack_activation(prefill, static_cast<int64_t>(rows) * weight.cols, stream);
            status != cudaSuccess) {
            return status;
        }
    }
    if constexpr (Slices == 2) {
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim = {Slices, 1, 1};
        const cudaLaunchConfig_t config{
            dim3(grid.x * Slices, grid.y, grid.z), dim3(threads), 0, stream, &attribute, 1,
        };
        return cudaLaunchKernelEx(&config, project<Rows, false, false, Slices, Stages>, maps,
                                  operands, weight, rows);
    } else if (operands.bf16 == nullptr) {
        project<Rows, true, CompactOutput>
            <<<grid, threads, 0, stream>>>(maps, operands, weight, rows);
    } else {
        project<Rows, false, CompactOutput, Slices, Stages>
            <<<grid, threads, 0, stream>>>(maps, operands, weight, rows);
    }
    return cudaGetLastError();
}

template <int Rows, int Slices = 1, int Stages = stage_count<Rows>, bool RowTiles = false>
std::optional<cudaError_t> launch_pair(PrefillInput source, Bf16Projection first,
                                       Bf16Projection second, int rows, cudaStream_t stream) {
    static const auto encode = get_encoder();
    TensorMaps maps{};
    JoinedWeights pair{{}, first, second};
    if (encode == nullptr ||
        !encode_activations<Rows>(encode, maps.activations, source.packed, {rows, 1},
                                  first.weight.cols) ||
        !encode_weight(encode, maps.weights, first.weight) ||
        !encode_weight(encode, pair.second_map, second.weight)) {
        return std::nullopt;
    }
    if (const auto status =
            pack_activation(source, static_cast<int64_t>(rows) * first.weight.cols, stream);
        status != cudaSuccess) {
        return status;
    }
    const auto blocks = (first.weight.rows / columns) + (second.weight.rows / columns);
    const dim3 grid(blocks * Slices, RowTiles ? ((rows - 1) / Rows) + 1 : 1);
    const Operands operands{source.packed, source.scales, nullptr, nullptr, nullptr};
    if constexpr (Slices == 2) {
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim = {Slices, 1, 1};
        const cudaLaunchConfig_t config{
            grid, dim3(threads), 0, stream, &attribute, 1,
        };
        return cudaLaunchKernelEx(&config, project_pair<Rows, Slices, Stages, RowTiles>, maps, pair,
                                  operands, rows);
    }
    project_pair<Rows, Slices, Stages, RowTiles>
        <<<grid, threads, 0, stream>>>(maps, pair, operands, rows);
    return cudaGetLastError();
}

bool retained_pair_width(int rows) {
    return rows == 48 || rows == 96;
}

bool is_qkv_pair(Bf16Projection first, Bf16Projection second) {
    return first.weight.rows == 1280 && second.weight.rows == 512 &&
           first.weight.cols == narrow_reduction && second.weight.cols == narrow_reduction;
}

std::optional<cudaError_t> joined(const void* input, Bf16Projection first, Bf16Projection second,
                                  int32_t rows, uint8_t* packed, uint8_t* scales,
                                  cudaStream_t stream) {
    const PrefillInput source{static_cast<const __nv_bfloat16*>(input), packed, scales};
    const bool qkv = is_qkv_pair(first, second);
    if (retained_pair_width(rows) && qkv) {
        return launch_pair<16, 1, packed_bf16_stages, true>(source, first, second, rows, stream);
    }
    if (rows <= 16 && qkv) {
        if (const auto status = launch_narrow_pair(source, first, second, rows, stream)) {
            return status;
        }
    }
    if (rows <= 8) {
        return launch_pair<8>(source, first, second, rows, stream);
    }
    if (rows <= 16) {
        return launch_pair<16>(source, first, second, rows, stream);
    }
    if (rows <= 32 && qkv) {
        return launch_pair<32, 2>(source, first, second, rows, stream);
    }
    return launch_pair<32>(source, first, second, rows, stream);
}
}

extern std::optional<cudaError_t> launch(const uint8_t* input, const uint8_t* input_scales,
                                         Matrix weight, uint8_t* output, uint8_t* output_scales,
                                         void* bf16, int rows, int groups, cudaStream_t stream) {
    const Operands operands{
        input, input_scales, output, output_scales, static_cast<__nv_bfloat16*>(bf16),
    };
    const Shape shape{rows, groups};
    constexpr int output_width = 5120;
    constexpr int output_input_width = 8192;
    if (rows <= 32 && groups == 1 && bf16 != nullptr && weight.rows == output_width &&
        weight.cols == output_input_width) {
        constexpr int compact_output_stages = 8;
        if (rows == 6) {
            return launch_tile<8, false, 2, compact_output_stages>(operands, weight, shape, stream);
        }
        if (rows == 12) {
            return launch_tile<16, false, 2, compact_output_stages>(operands, weight, shape,
                                                                    stream);
        }
        if (rows <= 8) {
            return launch_tile<8, false, 2>(operands, weight, shape, stream);
        }
        if (rows <= 16) {
            return launch_tile<16, false, 2>(operands, weight, shape, stream);
        }
        return launch_tile<32, false, 2>(operands, weight, shape, stream);
    }
    constexpr int row_tile = 32;
    constexpr int max_row_tiles = 3;
    constexpr int max_blocks = 128;
    const auto column_tiles = ((weight.rows - 1) / columns) + 1;
    const auto row_tiles = ((rows - 1) / row_tile) + 1;
    if (rows > row_tile && row_tiles <= max_row_tiles && groups == 1 && bf16 != nullptr &&
        weight.cols >= 4 * packed_bf16_stages * depth &&
        weight.cols % (packed_bf16_stages * depth) == 0 && column_tiles <= max_blocks / row_tiles) {
        return launch_tile<row_tile, false, 1, packed_bf16_stages>(operands, weight, shape, stream);
    }
    constexpr int minimum_packed_prefill_rows = 512;
    constexpr int maximum_packed_prefill_rows = 1024;
    if (rows >= minimum_packed_prefill_rows && rows <= maximum_packed_prefill_rows) {
        if (const auto status = launch_tile<prefill_rows>(operands, weight, shape, stream)) {
            return status;
        }
    }
    const bool output_a =
        groups == 8 && weight.rows == 8192 && weight.cols == 4096 && bf16 == nullptr;
    if (rows <= 16 && output_a) {
        return rows <= 8 ? launch_tile<8, true>(operands, weight, shape, stream)
                         : launch_tile<16, true>(operands, weight, shape, stream);
    }
    if (rows <= 8) {
        return launch_tile<8>(operands, weight, shape, stream);
    }
    if (rows <= 16) {
        return launch_tile<16>(operands, weight, shape, stream);
    }
    return launch_tile<32>(operands, weight, shape, stream);
}

extern std::optional<cudaError_t> prefill(const void* input, Matrix weight, void* output,
                                          int32_t rows, uint8_t* packed, uint8_t* scales,
                                          cudaStream_t stream) {
    const Operands operands{packed, scales, nullptr, nullptr, static_cast<__nv_bfloat16*>(output)};
    const PrefillInput source{static_cast<const __nv_bfloat16*>(input), packed, scales};
    const Shape shape{rows, 1};
    if (rows <= 8) {
        return launch_tile<8>(operands, weight, shape, stream, source);
    }
    if (rows <= 16) {
        return launch_tile<16>(operands, weight, shape, stream, source);
    }
    return launch_tile<prefill_rows>(operands, weight, shape, stream, source);
}
}

namespace sglang::deepseek_v41 {

namespace {

cudaError_t prefill_projection(const void* input, Matrix weight, void* output, int32_t rows,
                               uint8_t* packed, uint8_t* scales, cudaStream_t stream,
                               int32_t maximum_rows) {
    constexpr int tile = 128;
    if (rows > 0 && rows <= maximum_rows && weight.rows > 0 && weight.cols >= tile &&
        weight.cols % tile == 0 && weight.format == WeightFormat::mxfp8 && input != nullptr &&
        output != nullptr && packed != nullptr && scales != nullptr && weight.data != nullptr &&
        weight.scales != nullptr && reinterpret_cast<uintptr_t>(input) % sizeof(uint2) == 0 &&
        reinterpret_cast<uintptr_t>(scales) % sizeof(unsigned) == 0 &&
        reinterpret_cast<uintptr_t>(weight.scales) % sizeof(unsigned) == 0) {
        if (const auto status =
                packed_pipeline::prefill(input, weight, output, rows, packed, scales, stream)) {
            return *status;
        }
    }
    return linear(input, weight, output, rows, Scalar::bf16, Scalar::bf16, stream);
}

}

cudaError_t linear_prefill_mxfp8(const void* input, Matrix weight, void* output, int32_t rows,
                                 uint8_t* packed, uint8_t* scales, cudaStream_t stream) {
    constexpr int32_t maximum_rows = 256;
    return prefill_projection(input, weight, output, rows, packed, scales, stream, maximum_rows);
}

cudaError_t linear_pair_mxfp8(const void* input, Bf16Projection first, Bf16Projection second,
                              int32_t rows, uint8_t* packed, uint8_t* scales, cudaStream_t stream) {
    constexpr int32_t tile = 128;
    const auto can_join = [](Bf16Projection projection) {
        const auto& weight = projection.weight;
        return weight.rows > 0 && weight.rows % tile == 0 && weight.cols >= tile &&
               weight.cols % tile == 0 && weight.format == WeightFormat::mxfp8 &&
               projection.output != nullptr && weight.data != nullptr && weight.scales != nullptr &&
               reinterpret_cast<uintptr_t>(weight.scales) % sizeof(unsigned) == 0;
    };
    const bool wide_qkv =
        packed_pipeline::retained_pair_width(rows) && packed_pipeline::is_qkv_pair(first, second);
    if (rows > 0 && (rows <= compact_projection_pair_rows || wide_qkv) &&
        first.weight.cols == second.weight.cols && input != nullptr && packed != nullptr &&
        scales != nullptr && reinterpret_cast<uintptr_t>(input) % sizeof(uint2) == 0 &&
        reinterpret_cast<uintptr_t>(scales) % sizeof(unsigned) == 0 && can_join(first) &&
        can_join(second)) {
        if (const auto status =
                packed_pipeline::joined(input, first, second, rows, packed, scales, stream)) {
            return *status;
        }
    }
    if (const auto status =
            linear_prefill_mxfp8(input, first.weight, first.output, rows, packed, scales, stream);
        status != cudaSuccess) {
        return status;
    }
    return linear_prefill_mxfp8(input, second.weight, second.output, rows, packed, scales, stream);
}

cudaError_t linear_prefill_mxfp8_wide(const void* input, Matrix weight, void* output, int32_t rows,
                                      uint8_t* packed, uint8_t* scales, cudaStream_t stream) {
    constexpr int32_t maximum_rows = 1024;
    return prefill_projection(input, weight, output, rows, packed, scales, stream, maximum_rows);
}
}
