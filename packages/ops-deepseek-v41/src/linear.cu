#include "sglang/ops/deepseek_v41.h"

#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
#include <optional>
#include <type_traits>

namespace sglang::deepseek_v41 {

namespace packed_pipeline {
std::optional<cudaError_t> launch(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                                  uint8_t* output, uint8_t* output_scales, void* bf16, int rows,
                                  int groups, cudaStream_t stream);
}

namespace warp_projection {

bool supports(const void* input, Matrix weight, const void* output, Scalar output_type);
cudaError_t launch(const void* input, Matrix weight, void* output, int rows, cudaStream_t stream);

}

namespace {

constexpr int tile = 32;
constexpr int half_tile = 16;
constexpr int threads = 128;
constexpr int packed_vector_threads = 256;
constexpr int packed_vector_lanes = 16;
constexpr int packed_vector_columns = packed_vector_threads / packed_vector_lanes;
constexpr int packed_vector_max_width = 5120;

struct ProjectionTile {
    Matrix weight;
    int32_t row;
    int32_t end_row;
    int32_t column;
    int32_t columns;
    int32_t group;
    int32_t groups;
};

template <bool Experts>
__device__ ProjectionTile projection_tile(Matrix weight, int32_t rows, int32_t cta_rows,
                                          int32_t cta_columns, int32_t column_tiles,
                                          const Matrix* weights, const ExpertTile* jobs) {
    if constexpr (Experts) {
        const auto job = jobs[blockIdx.x / column_tiles];
        weight = weights[job.expert];
        return {
            weight,      job.first_row,
            job.end_row, static_cast<int32_t>(blockIdx.x % column_tiles) * cta_columns,
            weight.rows, 0,
            1,
        };
    }
    const auto groups = static_cast<int32_t>(gridDim.z);
    return {
        weight,
        static_cast<int32_t>(blockIdx.y) * cta_rows,
        rows,
        static_cast<int32_t>(blockIdx.x) * cta_columns,
        weight.rows / groups,
        static_cast<int32_t>(blockIdx.z),
        groups,
    };
}

__host__ __device__ bool is_quantized(WeightFormat format) {
    return format == WeightFormat::mxfp4 || format == WeightFormat::mxfp8;
}

__device__ float decode_e4m3(uint8_t data) {
    __nv_fp8_e4m3 value{};
    value.__x = data;
    return static_cast<float>(value);
}

__device__ float static_scale(uint8_t exponent) {
    return exponent == 255 ? CUDART_NAN_F
                           : __uint_as_float(static_cast<uint32_t>(exponent) << 23) +
                                 (exponent == 0 ? 0x1p-127F : 0.0F);
}

__device__ unsigned activation_exponent(float maximum) {
    const auto scaled = __float_as_uint(fmaxf(maximum, 1.e-4F) * (1.0F / 448.0F));
    return ((scaled + 0x007fffffU) & 0x7f800000U) >> 23;
}

__device__ float activation_scale(float maximum) {
    return __uint_as_float(activation_exponent(maximum) << 23);
}

__device__ float decode_e2m1(unsigned data) {
    constexpr float values[] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const float magnitude = values[data & 7U];
    return (data & 8U) == 0 ? magnitude : -magnitude;
}

__device__ float load_weight(Matrix weight, int32_t row, int32_t col) {
    const int64_t offset = (static_cast<int64_t>(row) * weight.cols) + col;
    const auto* values = static_cast<const uint8_t*>(weight.data);
    switch (weight.format) {
    case WeightFormat::bf16:
        return __bfloat162float(static_cast<const __nv_bfloat16*>(weight.data)[offset]);
    case WeightFormat::fp32:
        return static_cast<const float*>(weight.data)[offset];
    case WeightFormat::mxfp8:
        return decode_e4m3(values[offset]) *
               static_scale(weight.scales[(static_cast<int64_t>(row / 32) * (weight.cols / 32)) +
                                          (col / 32)]);
    case WeightFormat::mxfp4:
        return decode_e2m1(static_cast<unsigned>(values[offset / 2]) >>
                           (static_cast<unsigned>(col % 2) * 4U)) *
               static_scale(
                   weight.scales[(static_cast<int64_t>(row) * (weight.cols / 32)) + (col / 32)]);
    }
    return CUDART_NAN_F;
}

__device__ float load_scalar(const void* data, int64_t offset, Scalar type) {
    if (type == Scalar::fp32) {
        return static_cast<const float*>(data)[offset];
    }
    return __bfloat162float(static_cast<const __nv_bfloat16*>(data)[offset]);
}

__device__ void store_scalar(void* data, int64_t offset, Scalar type, float value) {
    if (type == Scalar::fp32) {
        static_cast<float*>(data)[offset] = value;
    } else {
        static_cast<__nv_bfloat16*>(data)[offset] = __float2bfloat16(value);
    }
}

__device__ float quantize_activation(float value, float scale) {
    return static_cast<float>(__nv_fp8_e4m3(value / scale)) * scale;
}

namespace mxfp {
constexpr int warp_size = 32;
constexpr int tile_rows = 128;
constexpr int tile_k = 128;
constexpr int scale_group = 32;
constexpr int scale_columns = tile_rows / warp_size;
constexpr int threads = tile_rows;
constexpr int expert_rows = expert_tile_rows;
constexpr int bf16_stage_k = tile_k / sizeof(__nv_bfloat16);

template <bool Fp4> constexpr int stage_k = Fp4 ? tile_k : bf16_stage_k;
template <int Rows> struct alignas(1024) OperandTiles {
    uint8_t activation[Rows][tile_k];
    uint8_t weight[tile_rows][tile_k];
    unsigned activation_scales[warp_size][scale_columns];
    unsigned weight_scales[warp_size][scale_columns];
};
struct TilePipeline {
    unsigned long long barrier;
    unsigned tmem;
};
struct TileCoordinates {
    int row;
    int end_row;
    int column;
    int end_column;
    int group;
    int groups;
};
__device__ uint64_t operand_descriptor(const void* address) {
    constexpr uint64_t swizzle = uint64_t{2} << 61;
    constexpr uint64_t version = uint64_t{1} << 46;
    constexpr uint64_t stride = uint64_t{8 * tile_k / 16} << 32;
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
__device__ void wait_for_stage(unsigned shared_barrier, bool phase) {
    asm volatile("{ .reg .pred ready;\n"
                 "WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 ready, [%0], %1;\n"
                 "@!ready bra.uni WAIT; }" ::"r"(shared_barrier),
                 "r"(static_cast<unsigned>(phase))
                 : "memory");
}
__device__ float bf16_to_float(unsigned value) {
    return __uint_as_float(value << 16);
}
__device__ int swizzled_column(int row, int column) {
    return static_cast<int>(static_cast<unsigned>(column) ^ (static_cast<unsigned>(row % 8) * 16U));
}
struct Bf16ScalePair {
    unsigned bits;
};
__device__ unsigned unpack_mxfp8_pair(uint16_t codes) {
    unsigned result = 0;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(result) : "h"(codes));
    return result;
}
__device__ unsigned dequantize_fp8_pair(uint16_t codes, Bf16ScalePair scale) {
    unsigned result = unpack_mxfp8_pair(codes);
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(result) : "r"(scale.bits));
    return result;
}
template <bool Fp4, int Rows>
__device__ void stage_activation(OperandTiles<Rows>& tiles, const __nv_bfloat16* input,
                                 TileCoordinates coordinates, int k, Matrix weight) {
    const auto row_base = coordinates.row;
    const auto end_row = coordinates.end_row;
    const auto group = coordinates.group;
    const auto groups = coordinates.groups;
    constexpr int lanes_per_row = stage_k<Fp4> / 4;
    const auto lane = static_cast<int>(threadIdx.x % lanes_per_row);
    const int column = lane * (tile_k / lanes_per_row);
    const unsigned scale_lanes = 0xffU << ((threadIdx.x % warp_size) & ~7U);
    for (int row = static_cast<int>(threadIdx.x / lanes_per_row); row < Rows;
         row += threads / lanes_per_row) {
        unsigned lo = 0;
        unsigned hi = 0;
        unsigned exponent = 127;
        if (row_base + row < end_row) {
            const auto* address =
                input +
                ((((static_cast<int64_t>(row_base + row) * groups) + group) * weight.cols) + k);
            const uint2 packed = reinterpret_cast<const uint2*>(address)[lane];
            const float a = bf16_to_float(packed.x);
            const float b = __uint_as_float(packed.x & 0xffff0000U);
            const float c = bf16_to_float(packed.y);
            const float d = __uint_as_float(packed.y & 0xffff0000U);
            float maximum = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
#pragma unroll
            for (int delta = 4; delta > 0; delta /= 2) {
                maximum = fmaxf(maximum, __shfl_xor_sync(scale_lanes, maximum, delta));
            }
            exponent = activation_exponent(maximum);
            const float inverse = exponent == 255 ? 0.0F : __uint_as_float((254U - exponent) << 23);
            lo = __nv_cvt_float2_to_fp8x2({a * inverse, b * inverse}, __NV_SATFINITE, __NV_E4M3);
            hi = __nv_cvt_float2_to_fp8x2({c * inverse, d * inverse}, __NV_SATFINITE, __NV_E4M3);
        }
        auto* destination = &tiles.activation[row][swizzled_column(row, column)];
        if constexpr (Fp4) {
            *reinterpret_cast<unsigned*>(destination) = lo | (hi << 16);
            const unsigned exp0 = __shfl_sync(0xffffffffU, exponent, 0);
            const unsigned exp1 = __shfl_sync(0xffffffffU, exponent, 8);
            const unsigned exp2 = __shfl_sync(0xffffffffU, exponent, 16);
            const unsigned exp3 = __shfl_sync(0xffffffffU, exponent, 24);
            if (lane == 0) {
                tiles.activation_scales[row % warp_size][row / warp_size] =
                    exp0 | (exp1 << 8) | (exp2 << 16) | (exp3 << 24);
            }
        } else {
            const Bf16ScalePair scale{(exponent << 7) * 0x10001U};
            *reinterpret_cast<uint2*>(destination) = {
                dequantize_fp8_pair(lo, scale),
                dequantize_fp8_pair(hi, scale),
            };
        }
    }
}

template <bool Fp4, bool Packed = false, int Rows>
__device__ void stage_weight(OperandTiles<Rows>& tiles, Matrix weight, TileCoordinates coordinates,
                             int k) {
    constexpr int bytes = Fp4 || Packed ? 16 : 8;
    constexpr int lanes_per_row = tile_k / bytes;
    constexpr int values_per_byte = Packed ? 1 : 2;
    constexpr int rows_per_scale = Packed ? scale_group : 1;
    const auto lane = static_cast<int>(threadIdx.x % lanes_per_row);
    const int column = lane * bytes;
    const auto* data = static_cast<const uint8_t*>(weight.data);
    const int scale_stride = weight.cols / scale_group;
    for (int row = static_cast<int>(threadIdx.x / lanes_per_row); row < tile_rows;
         row += threads / lanes_per_row) {
        auto* destination = &tiles.weight[row][swizzled_column(row, column)];
        const int global_row = coordinates.column + row;
        const bool in_bounds = global_row < coordinates.end_column;
        if constexpr (Fp4 || Packed) {
            using Segment = std::conditional_t<Packed, uint4, uint64_t>;
            const auto index = (static_cast<int64_t>(global_row) * weight.cols) + k + column;
            *reinterpret_cast<Segment*>(destination) =
                in_bounds ? *reinterpret_cast<const Segment*>(data + (index / values_per_byte))
                          : Segment{};
            if (lane == 0) {
                const auto scale_row = static_cast<int64_t>(global_row / rows_per_scale);
                const auto offset = (scale_row * scale_stride) + (k / scale_group);
                tiles.weight_scales[row % warp_size][row / warp_size] =
                    in_bounds ? *reinterpret_cast<const unsigned*>(weight.scales + offset)
                              : 0x7f7f7f7fU;
            }
        } else {
            uint2 values{};
            if (in_bounds) {
                const int channel = k + (column / static_cast<int>(sizeof(__nv_bfloat16)));
                const int64_t index = (static_cast<int64_t>(global_row) * weight.cols) + channel;
                const unsigned packed = *reinterpret_cast<const unsigned*>(data + index);
                const auto scale_row =
                    static_cast<int64_t>(global_row / scale_group) * scale_stride;
                const auto exponent = weight.scales[scale_row + (channel / scale_group)];
                const Bf16ScalePair scale{
                    (__float_as_uint(static_scale(exponent)) >> 16) * 0x10001U,
                };
                values = {
                    dequantize_fp8_pair(packed, scale),
                    dequantize_fp8_pair(packed >> 16, scale),
                };
            }
            *reinterpret_cast<uint2*>(destination) = values;
        }
    }
}
__host__ __device__ bool supports_mxfp4(const void* input, Matrix weight) {
    return weight.format == WeightFormat::mxfp4 && weight.cols >= 512 &&
           weight.cols % tile_k == 0 && reinterpret_cast<uintptr_t>(input) % 8 == 0 &&
           reinterpret_cast<uintptr_t>(weight.data) % 8 == 0 &&
           reinterpret_cast<uintptr_t>(weight.scales) % 4 == 0;
}
bool supports_mxfp8(const void* input, Matrix weight) {
    return weight.format == WeightFormat::mxfp8 && weight.cols >= 512 &&
           weight.cols % bf16_stage_k == 0 && reinterpret_cast<uintptr_t>(input) % 8 == 0 &&
           reinterpret_cast<uintptr_t>(weight.data) % 4 == 0;
}
template <bool Transposed>
__device__ void multiply_bf16(OperandTiles<Transposed ? expert_rows : tile_rows>& tiles,
                              unsigned tmem, bool accumulate) {
    constexpr int columns = Transposed ? expert_rows : tile_rows;
    constexpr unsigned size = (tile_rows / 16U << 24) | (columns / 8U << 17);
    constexpr unsigned bf16 = (1U << 4) | (1U << 7) | (1U << 10);
#pragma unroll
    for (unsigned offset = 0; offset < tile_k; offset += 32) {
        const auto activation = operand_descriptor(tiles.activation[0] + offset);
        const auto weight = operand_descriptor(tiles.weight[0] + offset);
        const auto a = Transposed ? weight : activation;
        const auto b = Transposed ? activation : weight;
        asm volatile(
            "{ .reg .pred accumulate;\n"
            "setp.ne.u32 accumulate, %4, 0;\n"
            "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, accumulate; }" ::"r"(tmem),
            "l"(a), "l"(b), "r"(size | bf16), "r"(static_cast<unsigned>(accumulate || offset != 0))
            : "memory");
    }
}
template <bool Transposed, bool Packed>
__device__ void multiply_block_scaled(OperandTiles<Transposed ? expert_rows : tile_rows>& tiles,
                                      unsigned tmem, bool accumulate) {
    constexpr unsigned scale_ue8m0 = 1U << 23;
    constexpr int columns = Transposed ? expert_rows : tile_rows;
    constexpr unsigned size = (tile_rows / 16U << 24) | (columns / 8U << 17);
    constexpr unsigned weight_format = Packed ? 0U : 5U << (Transposed ? 7U : 10U);
    constexpr unsigned instruction = size | scale_ue8m0 | weight_format;
    const unsigned scale_a = tmem + columns;
    const unsigned scale_b = scale_a + scale_columns;
    copy_scales(scale_a, Transposed ? tiles.weight_scales : tiles.activation_scales);
    copy_scales(scale_b, Transposed ? tiles.activation_scales : tiles.weight_scales);
#pragma unroll
    for (unsigned chunk = 0; chunk < tile_k / scale_group; ++chunk) {
        const auto activation = operand_descriptor(tiles.activation[0] + chunk * scale_group);
        const auto weight = operand_descriptor(tiles.weight[0] + chunk * scale_group);
        const auto a = Transposed ? weight : activation;
        const auto b = Transposed ? activation : weight;
        const auto desc = instruction | (chunk << 29) | (chunk << 4);
        asm volatile("{ .reg .pred accumulate;\n"
                     "setp.ne.u32 accumulate, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
                     "[%0], %1, %2, %3, [%5], [%6], accumulate; }" ::"r"(tmem),
                     "l"(a), "l"(b), "r"(desc),
                     "r"(static_cast<unsigned>(accumulate || chunk != 0)), "r"(scale_a),
                     "r"(scale_b)
                     : "memory");
    }
}

struct PackedInput {
    const uint8_t* values;
    const uint8_t* scales;
};

struct PackedOutput {
    uint8_t* values;
    uint8_t* scales;
};

struct PackedOperands {
    PackedInput input;
    PackedOutput output;
};

__device__ void stage_packed(OperandTiles<expert_rows>& tiles, PackedInput input,
                             TileCoordinates coordinates, int k, int width) {
    constexpr int segment = sizeof(uint4);
    constexpr int lanes_per_row = tile_k / segment;
    const auto lane = static_cast<int>(threadIdx.x % lanes_per_row);
    const int column = lane * segment;
    for (int row = static_cast<int>(threadIdx.x / lanes_per_row); row < expert_rows;
         row += threads / lanes_per_row) {
        const bool present = coordinates.row + row < coordinates.end_row;
        const auto group_row =
            (static_cast<int64_t>(coordinates.row + row) * coordinates.groups) + coordinates.group;
        const auto offset = (group_row * width) + k;
        const auto values =
            present ? *reinterpret_cast<const uint4*>(input.values + offset + column) : uint4{};
        *reinterpret_cast<uint4*>(&tiles.activation[row][swizzled_column(row, column)]) = values;
        if (lane == 0) {
            tiles.activation_scales[row][0] =
                present ? *reinterpret_cast<const unsigned*>(input.scales + (offset / scale_group))
                        : 0x7f7f7f7fU;
        }
    }
}

__device__ void quantize_output(PackedOutput output, int64_t offset, __nv_bfloat16 rounded,
                                bool present) {
    const float value = __bfloat162float(rounded);
    float maximum = fabsf(value);
#pragma unroll
    for (int delta = warp_size / 2; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, delta));
    }
    if (present) {
        const auto exponent = activation_exponent(maximum);
        const float inverse = exponent == 255 ? 0.0F : __uint_as_float((254U - exponent) << 23);
        output.values[offset] = __nv_fp8_e4m3(value * inverse).__x;
        if (threadIdx.x % warp_size == 0) {
            output.scales[offset / scale_group] = static_cast<uint8_t>(exponent);
        }
    }
}

template <bool Transposed, bool Quantize = false>
__device__ void store_projection(__nv_bfloat16* output, Matrix weight, TileCoordinates coordinates,
                                 unsigned tmem, PackedOutput packed = PackedOutput{}) {
    constexpr int activation_rows = Transposed ? expert_rows : tile_rows;
    constexpr int fragment = Quantize ? 8 : 16;
    const unsigned fragment_address = tmem + ((threadIdx.x / warp_size) << 21);
#pragma unroll
    for (int base = 0; base < activation_rows; base += fragment) {
        unsigned values[fragment];
        cuda::ptx::tcgen05_ld_32x32b(values, fragment_address + base);
        cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < fragment; ++i) {
            const auto lane = static_cast<int>(threadIdx.x);
            const int row = coordinates.row + (Transposed ? base + i : lane);
            const int column = coordinates.column + (Transposed ? lane : base + i);
            const auto offset = (static_cast<int64_t>(row) * weight.rows) + column;
            const bool present = row < coordinates.end_row && column < coordinates.end_column;
            const auto value = __float2bfloat16(__uint_as_float(values[i]));
            if constexpr (Quantize) {
                quantize_output(packed, offset, value, present);
            } else if (present) {
                output[offset] = value;
            }
        }
    }
}

template <bool Fp4, bool Transposed, bool Packed = false>
__device__ void project_tile(const __nv_bfloat16* input, Matrix weight, __nv_bfloat16* output,
                             TileCoordinates coordinates,
                             OperandTiles<Transposed ? expert_rows : tile_rows>& tiles,
                             TilePipeline& pipeline, PackedOperands operands = PackedOperands{}) {
    constexpr int dense_tmem_columns = Fp4 ? 256 : 128;
    constexpr int tmem_columns = Transposed ? 64 : dense_tmem_columns;
    const unsigned shared_barrier = __cvta_generic_to_shared(&pipeline.barrier);
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(shared_barrier) : "memory");
    }
    if (threadIdx.x < warp_size) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &pipeline.tmem, tmem_columns);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    __syncthreads();
    constexpr int step = Packed ? tile_k : stage_k<Fp4>;
    for (int k = 0; k < weight.cols; k += step) {
        if constexpr (Packed) {
            stage_packed(tiles, operands.input, coordinates, k, weight.cols);
        } else {
            stage_activation<Fp4>(tiles, input, coordinates, k, weight);
        }
        stage_weight<Fp4, Packed>(tiles, weight, coordinates, k);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        cuda::ptx::tcgen05_fence_before_thread_sync();
        __syncthreads();
        cuda::ptx::tcgen05_fence_after_thread_sync();
        if (threadIdx.x == 0) {
            if constexpr (Fp4 || Packed) {
                multiply_block_scaled<Transposed, Packed>(tiles, pipeline.tmem, k != 0);
            } else {
                multiply_bf16<Transposed>(tiles, pipeline.tmem, k != 0);
            }
            asm volatile(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(shared_barrier)
                : "memory");
        }
        wait_for_stage(shared_barrier, k / step % 2 != 0);
        cuda::ptx::tcgen05_fence_after_thread_sync();
    }
    if (Packed && operands.output.values != nullptr) {
        store_projection<true, true>(nullptr, weight, coordinates, pipeline.tmem, operands.output);
    } else {
        store_projection<Transposed>(output, weight, coordinates, pipeline.tmem);
    }
    __syncthreads();
    if (threadIdx.x < warp_size) {
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, pipeline.tmem, tmem_columns);
    }
}
template <bool Fp4, bool Packed = false, bool Transposed = Packed>
__global__ __launch_bounds__(threads) void mxfp_linear_kernel(const __nv_bfloat16* input,
                                                              Matrix weight, __nv_bfloat16* output,
                                                              int rows, PackedOperands operands) {
    constexpr int rows_per_tile = Transposed ? expert_rows : tile_rows;
    __shared__ OperandTiles<rows_per_tile> tiles;
    __shared__ TilePipeline pipeline;
    const auto groups = static_cast<int>(gridDim.z);
    const auto group = static_cast<int>(blockIdx.z);
    const int columns = weight.rows / groups;
    const auto row_base = static_cast<int>(blockIdx.y) * rows_per_tile;
    const int column_base = (group * columns) + (static_cast<int>(blockIdx.x) * tile_rows);
    const int end_column = (group + 1) * columns;
    const TileCoordinates coordinates{row_base, rows, column_base, end_column, group, groups};
    project_tile<Fp4, Transposed, Packed>(input, weight, output, coordinates, tiles, pipeline,
                                          operands);
}
cudaError_t mxfp_linear(const void* input, Matrix weight, void* output, int32_t rows,
                        int32_t groups, cudaStream_t stream) {
    const int columns = weight.rows / groups;
    const auto tile = rows < tile_rows ? expert_rows : tile_rows;
    const dim3 grid(((columns - 1) / tile_rows) + 1, ((rows - 1) / tile) + 1, groups);
    const auto* activation = static_cast<const __nv_bfloat16*>(input);
    auto* destination = static_cast<__nv_bfloat16*>(output);
    if (weight.format == WeightFormat::mxfp4) {
        mxfp_linear_kernel<true>
            <<<grid, threads, 0, stream>>>(activation, weight, destination, rows, {});
    } else if (rows < tile_rows) {
        mxfp_linear_kernel<false, false, true>
            <<<grid, threads, 0, stream>>>(activation, weight, destination, rows, {});
    } else {
        mxfp_linear_kernel<false>
            <<<grid, threads, 0, stream>>>(activation, weight, destination, rows, {});
    }
    return cudaGetLastError();
}
cudaError_t packed_linear(PackedOperands operands, Matrix weight, void* output, int rows,
                          int groups, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || (rows - 1) / expert_rows >= 65535 || groups < 1 || groups > 65535 ||
        weight.rows < groups || weight.rows % groups != 0 || weight.cols < tile_k ||
        weight.cols % tile_k != 0 || weight.format != WeightFormat::mxfp8 ||
        operands.input.values == nullptr || operands.input.scales == nullptr ||
        weight.data == nullptr || weight.scales == nullptr ||
        reinterpret_cast<uintptr_t>(operands.input.values) % sizeof(uint4) != 0 ||
        reinterpret_cast<uintptr_t>(weight.data) % sizeof(uint4) != 0 ||
        reinterpret_cast<uintptr_t>(operands.input.scales) % sizeof(unsigned) != 0 ||
        reinterpret_cast<uintptr_t>(weight.scales) % sizeof(unsigned) != 0) {
        return cudaErrorInvalidValue;
    }
    const int columns = weight.rows / groups;
    if (output == nullptr && (operands.output.values == nullptr ||
                              operands.output.scales == nullptr || columns % scale_group != 0)) {
        return cudaErrorInvalidValue;
    }
    if (const auto accelerated = packed_pipeline::launch(
            operands.input.values, operands.input.scales, weight, operands.output.values,
            operands.output.scales, output, rows, groups, stream)) {
        return *accelerated;
    }
    const dim3 grid(((columns - 1) / tile_rows) + 1, ((rows - 1) / expert_rows) + 1, groups);
    mxfp_linear_kernel<false, true><<<grid, threads, 0, stream>>>(
        nullptr, weight, static_cast<__nv_bfloat16*>(output), rows, operands);
    return cudaGetLastError();
}
}

struct WmmaTiles {
    alignas(32) __nv_bfloat16 a[tile][tile];
    alignas(32) __nv_bfloat16 b[tile][tile];
    alignas(32) float c[tile][tile];
};

struct ScalarTypes {
    Scalar input;
    Scalar output;
};

__device__ void tensor_project(const void* input, ProjectionTile layout, void* output,
                               ScalarTypes types, WmmaTiles& tiles) {
    using namespace nvcuda;
    const auto [weight, m, end_row, n, columns, group, groups] = layout;
    auto& [a, b, c] = tiles;
    const bool quantized = is_quantized(weight.format);
    const auto lane = static_cast<int32_t>(threadIdx.x % 32);
    const auto warp = static_cast<int32_t>(threadIdx.x / 32);
    const int32_t warp_m = warp / 2 * half_tile;
    const int32_t warp_n = warp % 2 * half_tile;
    wmma::fragment<wmma::accumulator, half_tile, half_tile, half_tile, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0F);
    for (int32_t k = 0; k < weight.cols; k += tile) {
        for (auto x = static_cast<int32_t>(threadIdx.x); x < tile * tile; x += threads) {
            const int32_t r = x / tile;
            const int32_t j = x % tile;
            const int32_t col = k + j;
            float value =
                (m + r < end_row && col < weight.cols)
                    ? load_scalar(
                          input,
                          ((((static_cast<int64_t>(m + r) * groups) + group) * weight.cols) + col),
                          types.input)
                    : 0.0F;
            if (quantized) {
                float maximum = fabsf(value);
                for (int32_t delta = 16; delta > 0; delta /= 2) {
                    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, delta));
                }
                value = quantize_activation(value, activation_scale(maximum));
            }
            a[r][lane] = __float2bfloat16(value);
            const float w = n + r < columns && col < weight.cols
                                ? load_weight(weight, (group * columns) + n + r, col)
                                : 0.0F;
            b[r][j] = __float2bfloat16(w);
        }
        __syncthreads();
        for (int32_t inner = 0; inner < tile; inner += half_tile) {
            wmma::fragment<wmma::matrix_a, half_tile, half_tile, half_tile, __nv_bfloat16,
                           wmma::row_major>
                left;
            wmma::fragment<wmma::matrix_b, half_tile, half_tile, half_tile, __nv_bfloat16,
                           wmma::col_major>
                right;
            wmma::load_matrix_sync(left, &a[warp_m][inner], tile);
            wmma::load_matrix_sync(right, &b[warp_n][inner], tile);
            wmma::mma_sync(accumulator, left, right, accumulator);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&c[warp_m][warp_n], accumulator, tile, wmma::mem_row_major);
    __syncthreads();
    for (auto x = static_cast<int32_t>(threadIdx.x); x < tile * tile; x += threads) {
        const int32_t r = x / tile;
        const int32_t j = x % tile;
        if (m + r < end_row && n + j < columns) {
            const int64_t index = (static_cast<int64_t>(m + r) * weight.rows) +
                                  (static_cast<int64_t>(group) * columns) + n + j;
            store_scalar(output, index, types.output, c[r][j]);
        }
    }
}

__global__ void tensor_linear_kernel(const void* input, Matrix weight, void* output, int32_t rows,
                                     Scalar input_type, Scalar output_type) {
    __shared__ WmmaTiles tiles;
    const auto layout = projection_tile<false>(weight, rows, tile, tile, 0, nullptr, nullptr);
    tensor_project(input, layout, output,
                   {
                       input_type,
                       output_type,
                   },
                   tiles);
}

__global__ __launch_bounds__(threads) void expert_tensor_linear_kernel(const __nv_bfloat16* input,
                                                                       const Matrix* weights,
                                                                       __nv_bfloat16* output,
                                                                       const ExpertTile* jobs,
                                                                       int32_t column_tiles) {
    __shared__ union {
        WmmaTiles wmma;
        mxfp::OperandTiles<expert_tile_rows> mxfp;
    } tiles;
    __shared__ mxfp::TilePipeline pipeline;
    const auto layout =
        projection_tile<true>({}, 0, expert_tile_rows, tile, column_tiles, weights, jobs);
    if (layout.columns >= 256 && mxfp::supports_mxfp4(input, layout.weight)) {
        if (layout.column % mxfp::tile_rows == 0) {
            const int end_column =
                layout.column + min(mxfp::tile_rows, layout.columns - layout.column);
            mxfp::project_tile<true, true>(input, layout.weight, output,
                                           {
                                               layout.row,
                                               layout.end_row,
                                               layout.column,
                                               end_column,
                                               0,
                                               1,
                                           },
                                           tiles.mxfp, pipeline);
        }
        return;
    }
    tensor_project(input, layout, output,
                   {
                       Scalar::bf16,
                       Scalar::bf16,
                   },
                   tiles.wmma);
}

__device__ void vector_project(const void* input, const ProjectionTile& layout, void* output,
                               ScalarTypes types, bool quantized) {
    const auto [weight, row, end_row, first_column, columns, group, groups] = layout;
    const int32_t column = first_column + (static_cast<int32_t>(threadIdx.x) / 32);
    if (column >= columns || row >= end_row) {
        return;
    }
    const auto lane = static_cast<int32_t>(threadIdx.x % 32);
    const int64_t input_offset = ((static_cast<int64_t>(row) * groups) + group) * weight.cols;
    float sum = 0.0F;
    for (int32_t k = lane; k < weight.cols; k += 32) {
        float value = load_scalar(input, input_offset + k, types.input);
        if (quantized) {
            float maximum = fabsf(value);
            for (int32_t delta = 16; delta > 0; delta /= 2) {
                maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, delta));
            }
            value = quantize_activation(value, activation_scale(maximum));
        }
        sum = fmaf(value, load_weight(weight, (group * columns) + column, k), sum);
    }
    for (int32_t delta = 16; delta > 0; delta /= 2) {
        sum += __shfl_down_sync(0xffffffffU, sum, delta);
    }
    if (lane == 0) {
        const int64_t index = (static_cast<int64_t>(row) * weight.rows) +
                              (static_cast<int64_t>(group) * columns) + column;
        store_scalar(output, index, types.output, sum);
    }
}

template <bool Experts = false>
__global__ void vector_linear_kernel(const void* input, Matrix weight, void* output, int32_t rows,
                                     ScalarTypes types, int32_t column_tiles, const Matrix* weights,
                                     const ExpertTile* jobs, bool quantized) {
    const auto layout =
        projection_tile<Experts>(weight, rows, 1, threads / 32, column_tiles, weights, jobs);
    vector_project(input, layout, output, types,
                   Experts ? is_quantized(layout.weight.format) : quantized);
}

__host__ __device__ bool supports_packed_vector(Matrix weight) {
    return weight.format == WeightFormat::mxfp4 && weight.cols <= packed_vector_max_width;
}

template <bool Fp4> constexpr int vector_threads = Fp4 ? packed_vector_threads : threads;

template <bool Fp4>
__device__ void cache_vector_activations(const __nv_bfloat16* input, int width,
                                         float* activations) {
    for (int k = static_cast<int>(threadIdx.x); k < width; k += vector_threads<Fp4>) {
        const float value = __bfloat162float(input[k]);
        float maximum = fabsf(value);
        for (int delta = 16; delta > 0; delta /= 2) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, delta));
        }
        activations[k] = quantize_activation(value, activation_scale(maximum));
    }
    __syncthreads();
}

__device__ uint32_t unpack_mxfp4_pair(uint16_t codes) {
    uint32_t converted = 0;
    asm("{ .reg .b8 code, unused; mov.b16 {code, unused}, %1; cvt.rn.bf16x2.e2m1x2 %0, code; }"
        : "=r"(converted)
        : "h"(codes));
    return converted;
}

template <bool Fp4>
__device__ void packed_vector_project(const __nv_bfloat16* input, __nv_bfloat16* output,
                                      const ProjectionTile& layout, float* activations) {
    const auto [weight, row, end_row, first_column, columns, group, groups] = layout;
    if (row >= end_row) {
        return;
    }
    const int width = weight.cols;
    const int64_t input_offset = ((static_cast<int64_t>(row) * groups) + group) * width;
    cache_vector_activations<Fp4>(input + input_offset, width, activations);

    const int column = first_column + (static_cast<int>(threadIdx.x) / packed_vector_lanes);
    const auto active = __ballot_sync(0xffffffffU, static_cast<int>(column < columns));
    if (column >= columns) {
        return;
    }
    const auto lane = static_cast<int>(threadIdx.x) % packed_vector_lanes;
    const int64_t weight_row = (static_cast<int64_t>(group) * columns) + column;
    using Packed = std::conditional_t<Fp4, uint8_t, uint16_t>;
    const auto* packed = static_cast<const Packed*>(weight.data) + (weight_row * (width / 2));
    const auto scale_row = Fp4 ? weight_row : weight_row / tile;
    const auto* scales = weight.scales + (scale_row * (width / tile));
    float even = 0.0F;
    float odd = 0.0F;
#pragma unroll 4
    for (int block = 0; block < width / 32; ++block) {
        const int k = (block * 32) + (lane * 2);
        const float a = activations[k];
        const float b = activations[k + 1];
        const auto codes = packed[(block * packed_vector_lanes) + lane];
        const unsigned pair = Fp4 ? unpack_mxfp4_pair(codes) : mxfp::unpack_mxfp8_pair(codes);
        const float scale = static_scale(scales[block]);
        const float w0 = __uint_as_float(pair << 16) * scale;
        const float w1 = __uint_as_float(pair & 0xffff0000U) * scale;
        even = fmaf(a, w0, even);
        odd = fmaf(b, w1, odd);
    }
    for (int delta = 8; delta > 0; delta /= 2) {
        even += __shfl_down_sync(active, even, delta, packed_vector_lanes);
        odd += __shfl_down_sync(active, odd, delta, packed_vector_lanes);
    }
    if (lane == 0) {
        output[(static_cast<int64_t>(row) * weight.rows) + weight_row] =
            __float2bfloat16(even + odd);
    }
}

template <bool Experts = false, bool Fp4 = true>
__global__ void packed_vector_linear_kernel(const __nv_bfloat16* input, Matrix weight,
                                            __nv_bfloat16* output, int32_t rows,
                                            int32_t column_tiles, const Matrix* weights,
                                            const ExpertTile* jobs) {
    __shared__ float activations[packed_vector_max_width];
    constexpr int cta_columns = vector_threads<Fp4> / packed_vector_lanes;
    auto layout =
        projection_tile<Experts>(weight, rows, 1, cta_columns, column_tiles, weights, jobs);
    if constexpr (Experts) {
        if (!supports_packed_vector(layout.weight)) {
            const bool quantized = is_quantized(layout.weight.format);
            constexpr ScalarTypes types = {Scalar::bf16, Scalar::bf16};
            vector_project(input, layout, output, types, quantized);
            layout.column += packed_vector_threads / 32;
            vector_project(input, layout, output, types, quantized);
            return;
        }
    }
    packed_vector_project<Fp4>(input, output, layout, activations);
}

template <bool Fp4>
cudaError_t launch_packed_vector(const void* input, Matrix weight, void* output, int rows,
                                 int groups, cudaStream_t stream) {
    constexpr int cta_columns = vector_threads<Fp4> / packed_vector_lanes;
    const int columns = weight.rows / groups;
    const dim3 grid(((columns - 1) / cta_columns) + 1, rows, groups);
    packed_vector_linear_kernel<false, Fp4><<<grid, vector_threads<Fp4>, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input), weight, static_cast<__nv_bfloat16*>(output), rows,
        0, nullptr, nullptr);
    return cudaGetLastError();
}

bool supports_packed_mxfp8_vector(Matrix weight) {
    return weight.format == WeightFormat::mxfp8 && weight.cols <= packed_vector_max_width &&
           reinterpret_cast<uintptr_t>(weight.data) % 2 == 0;
}

cudaError_t launch_linear(const void* input, Matrix weight, void* output, int32_t rows,
                          int32_t groups, Scalar input_type, Scalar output_type,
                          cudaStream_t stream, bool compact_grouped = false) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || groups <= 0 || groups > 65535 || input == nullptr || weight.data == nullptr ||
        output == nullptr || weight.rows <= 0 || weight.cols <= 0 || weight.rows % groups != 0) {
        return cudaErrorInvalidValue;
    }
    const bool quantized = is_quantized(weight.format);
    if (quantized && (weight.scales == nullptr || weight.cols % 32 != 0)) {
        return cudaErrorInvalidValue;
    }
    const int32_t columns = weight.rows / groups;
    if (compact_grouped && rows >= expert_tensor_min_rows && rows < mxfp::tile_rows &&
        columns >= mxfp::tile_rows && mxfp::supports_mxfp8(input, weight)) {
        return mxfp::mxfp_linear(input, weight, output, rows, groups, stream);
    }
    if (rows >= 128 && rows <= 65535 * mxfp::tile_rows && columns >= 256 &&
        input_type == Scalar::bf16 && output_type == Scalar::bf16 &&
        (mxfp::supports_mxfp4(input, weight) || mxfp::supports_mxfp8(input, weight))) {
        return mxfp::mxfp_linear(input, weight, output, rows, groups, stream);
    }
    if (groups == 1 && rows >= expert_tensor_min_rows && rows < mxfp::tile_rows &&
        input_type == Scalar::bf16 &&
        warp_projection::supports(input, weight, output, output_type)) {
        return warp_projection::launch(input, weight, output, rows, stream);
    }
    if (rows < expert_tensor_min_rows && columns >= 256 && input_type == Scalar::bf16 &&
        output_type == Scalar::bf16) {
        if (supports_packed_vector(weight)) {
            return launch_packed_vector<true>(input, weight, output, rows, groups, stream);
        }
        if (supports_packed_mxfp8_vector(weight)) {
            return launch_packed_vector<false>(input, weight, output, rows, groups, stream);
        }
    }
    if (rows < expert_tensor_min_rows || weight.format == WeightFormat::fp32 ||
        input_type == Scalar::fp32) {
        if (rows > 65535) {
            return cudaErrorInvalidValue;
        }
        const int32_t cta_columns = threads / 32;
        vector_linear_kernel<<<dim3(((columns - 1) / cta_columns) + 1, rows, groups), threads, 0,
                               stream>>>(input, weight, output, rows,
                                         {
                                             input_type,
                                             output_type,
                                         },
                                         0, nullptr, nullptr, quantized);
    } else {
        if ((rows - 1) / tile >= 65535) {
            return cudaErrorInvalidValue;
        }
        const dim3 grid(((columns - 1) / tile) + 1, ((rows - 1) / tile) + 1, groups);
        tensor_linear_kernel<<<grid, threads, 0, stream>>>(input, weight, output, rows, input_type,
                                                           output_type);
    }
    return cudaGetLastError();
}
}

cudaError_t linear(const void* input, Matrix weight, void* output, int32_t rows, Scalar input_type,
                   Scalar output_type, cudaStream_t stream) {
    return launch_linear(input, weight, output, rows, 1, input_type, output_type, stream);
}

cudaError_t grouped_linear(const void* input, Matrix weight, void* output, int32_t rows,
                           int32_t groups, cudaStream_t stream) {
    return launch_linear(input, weight, output, rows, groups, Scalar::bf16, Scalar::bf16, stream);
}

cudaError_t grouped_linear_compact(const void* input, Matrix weight, void* output, int32_t rows,
                                   int32_t groups, cudaStream_t stream) {
    return launch_linear(input, weight, output, rows, groups, Scalar::bf16, Scalar::bf16, stream,
                         true);
}

cudaError_t grouped_linear_mxfp8(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                                 uint8_t* output, uint8_t* output_scales, int32_t rows,
                                 int32_t groups, cudaStream_t stream) {
    return mxfp::packed_linear({{input, input_scales}, {output, output_scales}}, weight, nullptr,
                               rows, groups, stream);
}

cudaError_t linear_mxfp8(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                         void* output, int32_t rows, cudaStream_t stream) {
    return mxfp::packed_linear({{input, input_scales}, {}}, weight, output, rows, 1, stream);
}

cudaError_t linear_experts(const void* input, const Matrix* weights, void* output,
                           const ExpertTile* jobs, int32_t job_count, int32_t columns, bool tensor,
                           cudaStream_t stream) {
    if (job_count == 0) {
        return cudaSuccess;
    }
    if (job_count < 0 || columns <= 0 || input == nullptr || weights == nullptr ||
        output == nullptr || jobs == nullptr) {
        return cudaErrorInvalidValue;
    }
    const bool packed_vector = !tensor && columns >= 256;
    int cta_columns = threads / 32;
    if (tensor) {
        cta_columns = tile;
    }
    if (packed_vector) {
        cta_columns = packed_vector_columns;
    }
    const int32_t column_tiles = ((columns - 1) / cta_columns) + 1;
    const int64_t blocks = static_cast<int64_t>(job_count) * column_tiles;
    if (blocks > 0x7fffffff) {
        return cudaErrorInvalidValue;
    }
    if (tensor) {
        expert_tensor_linear_kernel<<<blocks, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input), weights, static_cast<__nv_bfloat16*>(output),
            jobs, column_tiles);
    } else if (packed_vector) {
        packed_vector_linear_kernel<true><<<blocks, packed_vector_threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input), {}, static_cast<__nv_bfloat16*>(output), 0,
            column_tiles, weights, jobs);
    } else {
        vector_linear_kernel<true><<<blocks, threads, 0, stream>>>(input, {}, output, 0,
                                                                   {
                                                                       Scalar::bf16,
                                                                       Scalar::bf16,
                                                                   },
                                                                   column_tiles, weights, jobs,
                                                                   false);
    }
    return cudaGetLastError();
}

}
