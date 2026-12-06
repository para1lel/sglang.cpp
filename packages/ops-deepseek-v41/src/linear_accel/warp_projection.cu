#include "sglang/ops/deepseek_v41.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang::deepseek_v41::warp_projection {

namespace {

constexpr int tile = 32;
constexpr int row_count = 16;
constexpr int column_count = 8;
constexpr int warp_size = 32;

__device__ unsigned activation_exponent(float maximum) {
    const auto scaled = __float_as_uint(fmaxf(maximum, 1.e-4F) * (1.0F / 448.0F));
    return ((scaled + 0x007fffffU) & 0x7f800000U) >> 23;
}

__device__ unsigned weight_scale_bits(uint8_t exponent) {
    if (exponent == 255) {
        return __float_as_uint(CUDART_NAN_F) >> 16;
    }
    return exponent == 0 ? 0x40U : static_cast<unsigned>(exponent) << 7;
}

__device__ float bf16_to_float(unsigned value) {
    return __uint_as_float(value << 16);
}

struct Bf16ScalePair {
    unsigned bits;
};

__device__ unsigned dequantize_fp8_pair(uint16_t codes, Bf16ScalePair scale) {
    unsigned result = 0;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(result) : "h"(codes));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(result) : "r"(scale.bits));
    return result;
}

__device__ unsigned load_bf16_pair(const __nv_bfloat16* address) {
    return *reinterpret_cast<const unsigned*>(address);
}

struct Fragments {
    unsigned pair[4];
};

template <bool Quantized>
__device__ Fragments load_activation(const __nv_bfloat16* address, bool present) {
    Fragments result{};
    float maximum = 0.0F;
#pragma unroll
    for (int segment = 0; segment < 4; ++segment) {
        const unsigned bits =
            present ? load_bf16_pair(address + (static_cast<int64_t>(segment) * 8)) : 0U;
        result.pair[segment] = bits;
        if constexpr (Quantized) {
            maximum = fmaxf(maximum, fmaxf(fabsf(bf16_to_float(bits)),
                                           fabsf(__uint_as_float(bits & 0xffff0000U))));
        }
    }
    if constexpr (Quantized) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, 2, 4));
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, 1, 4));
        const unsigned exponent = activation_exponent(maximum);
        const float inverse = exponent == 255 ? 0.0F : __uint_as_float((254U - exponent) << 23);
        const Bf16ScalePair scale{(exponent << 7) * 0x10001U};
#pragma unroll
        for (auto& bits : result.pair) {
            const float2 scaled{
                bf16_to_float(bits) * inverse,
                __uint_as_float(bits & 0xffff0000U) * inverse,
            };
            const uint16_t codes = __nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3);
            bits = dequantize_fp8_pair(codes, scale);
        }
    }
    return result;
}

template <bool Quantized> __device__ Fragments load_weights(Matrix weight, int column, int k) {
    Fragments result{};
    const int64_t offset = (static_cast<int64_t>(column) * weight.cols) + k;
    if constexpr (Quantized) {
        const auto* data = static_cast<const uint8_t*>(weight.data) + offset;
        const auto scale_row = static_cast<int64_t>(column / tile) * (weight.cols / tile);
        const uint8_t exponent = weight.scales[scale_row + (k / tile)];
        const Bf16ScalePair scale{weight_scale_bits(exponent) * 0x10001U};
#pragma unroll
        for (int segment = 0; segment < 4; ++segment) {
            const auto codes =
                *reinterpret_cast<const uint16_t*>(data + (static_cast<int64_t>(segment) * 8));
            result.pair[segment] = dequantize_fp8_pair(codes, scale);
        }
    } else {
        const auto* data = static_cast<const __nv_bfloat16*>(weight.data) + offset;
#pragma unroll
        for (int segment = 0; segment < 4; ++segment) {
            result.pair[segment] = load_bf16_pair(data + (static_cast<int64_t>(segment) * 8));
        }
    }
    return result;
}

__device__ void multiply(float (&acc)[4], const Fragments& top, const Fragments& bottom,
                         const Fragments& weight) {
#pragma unroll
    for (int segment = 0; segment < 4; segment += 2) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(top.pair[segment]), "r"(bottom.pair[segment]), "r"(top.pair[segment + 1]),
              "r"(bottom.pair[segment + 1]), "r"(weight.pair[segment]),
              "r"(weight.pair[segment + 1]));
    }
}

template <bool Quantized>
__device__ void store_pair(void* output, int64_t index, const float* accumulator) {
    if constexpr (Quantized) {
        reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(output) + index)[0] =
            __floats2bfloat162_rn(accumulator[0], accumulator[1]);
    } else {
        reinterpret_cast<float2*>(static_cast<float*>(output) + index)[0] = {
            accumulator[0],
            accumulator[1],
        };
    }
}

template <bool Quantized, int Warps>
__global__ void project(const __nv_bfloat16* input, Matrix weight, void* output, int rows) {
    const auto lane = static_cast<int>(threadIdx.x % warp_size);
    const auto warp = static_cast<int>(threadIdx.x / warp_size);
    const int row0 = (static_cast<int>(blockIdx.y) * row_count) + (lane / 4);
    const int row1 = row0 + (row_count / 2);
    const int column = ((static_cast<int>(blockIdx.x) * Warps) + warp) * column_count;
    if (column >= weight.rows) {
        return;
    }
    const int channel = (lane % 4) * 2;
    const bool first_row = row0 < rows;
    const bool second_row = row1 < rows;
    const auto* a0 = input + (static_cast<int64_t>(first_row ? row0 : 0) * weight.cols) + channel;
    const auto* a1 = input + (static_cast<int64_t>(second_row ? row1 : 0) * weight.cols) + channel;
    float accumulator[4]{};
#pragma unroll 4
    for (int k = 0; k < weight.cols; k += tile) {
        const auto top = load_activation<Quantized>(a0 + k, first_row);
        const auto bottom = load_activation<Quantized>(a1 + k, second_row);
        const auto right = load_weights<Quantized>(weight, column + (lane / 4), k + channel);
        multiply(accumulator, top, bottom, right);
    }
    if (first_row) {
        store_pair<Quantized>(output, (static_cast<int64_t>(row0) * weight.rows) + column + channel,
                              accumulator);
    }
    if (second_row) {
        store_pair<Quantized>(output, (static_cast<int64_t>(row1) * weight.rows) + column + channel,
                              accumulator + 2);
    }
}

template <bool Vectorized = false>
__global__ void prepare_stock_input(const __nv_bfloat16* input, __nv_bfloat16* output) {
    const int lane = static_cast<int>(threadIdx.x);
    const int groups = static_cast<int>(blockDim.x) / 4;
    const int group = (static_cast<int>(blockIdx.x) * groups) + (lane / 4);
    const int channel = (lane % 4) * 2;
    const int offset = (group * tile) + channel;
    const auto activation = load_activation<true>(input + offset, true);
    if constexpr (Vectorized) {
        const int group_offset = group * tile;
        auto* packed = reinterpret_cast<uint4*>(output + group_offset) + (lane % 4);
        *packed = make_uint4(activation.pair[0], activation.pair[1], activation.pair[2],
                             activation.pair[3]);
    } else {
#pragma unroll
        for (int64_t segment = 0; segment < 4; ++segment) {
            reinterpret_cast<unsigned*>(output + offset + (segment * 8))[0] =
                activation.pair[segment];
        }
    }
}

template <bool Vectorized>
__device__ Fragments load_prepared_activation(const __nv_bfloat16* input, bool live) {
    if constexpr (Vectorized) {
        const uint4 packed = live ? *reinterpret_cast<const uint4*>(input) : uint4{};
        return {{packed.x, packed.y, packed.z, packed.w}};
    } else {
        return load_activation<false>(input, live);
    }
}

template <int Warps, int RowTiles, bool Vectorized = false>
__global__ void project_prepared(const __nv_bfloat16* input, Matrix weight, void* output,
                                 int rows) {
    const int lane = static_cast<int>(threadIdx.x) % warp_size;
    const int warp = static_cast<int>(threadIdx.x) / warp_size;
    const int column = ((static_cast<int>(blockIdx.x) * Warps) + warp) * column_count;
    const int channel = (lane % 4) * 2;
    const int input_channel = Vectorized ? channel * 4 : channel;
    const int tile_row = static_cast<int>(blockIdx.y) * RowTiles * row_count;
    const int first = tile_row + (lane / 4);
    float sums[RowTiles][4]{};
    const __nv_bfloat16* top[RowTiles];
    const __nv_bfloat16* bottom[RowTiles];
    bool top_live[RowTiles];
    bool bottom_live[RowTiles];
#pragma unroll
    for (int m = 0; m < RowTiles; ++m) {
        const int row0 = first + (m * row_count);
        const int row1 = row0 + (row_count / 2);
        top_live[m] = row0 < rows;
        bottom_live[m] = row1 < rows;
        top[m] =
            input + (static_cast<int64_t>(top_live[m] ? row0 : 0) * weight.cols) + input_channel;
        bottom[m] =
            input + (static_cast<int64_t>(bottom_live[m] ? row1 : 0) * weight.cols) + input_channel;
    }
#pragma unroll 4
    for (int k = 0; k < weight.cols; k += tile) {
        const auto right = load_weights<true>(weight, column + (lane / 4), k + channel);
#pragma unroll
        for (int m = 0; m < RowTiles; ++m) {
            const auto a0 = load_prepared_activation<Vectorized>(top[m] + k, top_live[m]);
            const auto a1 = load_prepared_activation<Vectorized>(bottom[m] + k, bottom_live[m]);
            multiply(sums[m], a0, a1, right);
        }
    }
#pragma unroll
    for (int m = 0; m < RowTiles; ++m) {
        const int row0 = first + (m * row_count);
        const int row1 = row0 + (row_count / 2);
        if (top_live[m]) {
            store_pair<true>(output, (static_cast<int64_t>(row0) * weight.rows) + column + channel,
                             sums[m]);
        }
        if (bottom_live[m]) {
            store_pair<true>(output, (static_cast<int64_t>(row1) * weight.rows) + column + channel,
                             sums[m] + 2);
        }
    }
}

template <bool Vectorized>
cudaError_t launch_dspark_output(const __nv_bfloat16* input, Matrix weight, void* output, int rows,
                                 __nv_bfloat16* scratch, cudaStream_t stream) {
    constexpr int threads = 256;
    constexpr int warps = 2;
    constexpr int row_tiles = 2;
    constexpr int columns = warps * column_count;
    constexpr int block_rows = row_tiles * row_count;
    const int elements = rows * weight.cols;
    prepare_stock_input<Vectorized>
        <<<elements / tile / (threads / 4), threads, 0, stream>>>(input, scratch);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        return status;
    }
    const dim3 grid(weight.rows / columns, ((rows - 1) / block_rows) + 1);
    project_prepared<warps, row_tiles, Vectorized>
        <<<grid, warps * warp_size, 0, stream>>>(scratch, weight, output, rows);
    return cudaGetLastError();
}

template <int Warps>
cudaError_t launch_tiles(const void* input, Matrix weight, void* output, int rows,
                         cudaStream_t stream) {
    constexpr int columns = Warps * column_count;
    const dim3 grid(((weight.rows - 1) / columns) + 1, ((rows - 1) / row_count) + 1);
    const auto* activations = static_cast<const __nv_bfloat16*>(input);
    if (weight.format == WeightFormat::mxfp8) {
        project<true, Warps>
            <<<grid, Warps * warp_size, 0, stream>>>(activations, weight, output, rows);
    } else {
        project<false, Warps>
            <<<grid, Warps * warp_size, 0, stream>>>(activations, weight, output, rows);
    }
    return cudaGetLastError();
}

}

extern bool supports(const void* input, Matrix weight, const void* output, Scalar output_type) {
    if (weight.rows < 128 || weight.rows % column_count != 0 || weight.cols < 512 ||
        weight.cols % tile != 0 || reinterpret_cast<uintptr_t>(input) % 4 != 0) {
        return false;
    }
    if (weight.format == WeightFormat::mxfp8 && output_type == Scalar::bf16) {
        return reinterpret_cast<uintptr_t>(weight.data) % 2 == 0 &&
               reinterpret_cast<uintptr_t>(output) % 4 == 0;
    }
    return weight.format == WeightFormat::bf16 && output_type == Scalar::fp32 &&
           reinterpret_cast<uintptr_t>(weight.data) % 4 == 0 &&
           reinterpret_cast<uintptr_t>(output) % 8 == 0;
}

extern cudaError_t launch(const void* input, Matrix weight, void* output, int rows,
                          cudaStream_t stream) {
    return rows < 64 ? launch_tiles<1>(input, weight, output, rows, stream)
                     : launch_tiles<2>(input, weight, output, rows, stream);
}

}

namespace sglang::deepseek_v41 {

cudaError_t dspark_output_mxfp8(const void* input, Matrix weight, void* output, int32_t rows,
                                void* scratch, size_t scratch_bytes, cudaStream_t stream) {
    if (rows < 45 || rows > 75 || weight.rows != 5120 || weight.cols != 8192 ||
        weight.format != WeightFormat::mxfp8 || weight.data == nullptr ||
        weight.scales == nullptr || input == nullptr || output == nullptr || scratch == nullptr ||
        reinterpret_cast<uintptr_t>(scratch) % sizeof(unsigned) != 0 ||
        !warp_projection::supports(input, weight, output, Scalar::bf16)) {
        return cudaErrorInvalidValue;
    }
    const int elements = rows * weight.cols;
    if (scratch_bytes < static_cast<size_t>(elements) * sizeof(__nv_bfloat16)) {
        return cudaErrorInvalidValue;
    }
    const auto* source = static_cast<const __nv_bfloat16*>(input);
    auto* staged = static_cast<__nv_bfloat16*>(scratch);
    if (reinterpret_cast<uintptr_t>(scratch) % alignof(uint4) == 0) {
        return warp_projection::launch_dspark_output<true>(source, weight, output, rows, staged,
                                                           stream);
    }
    return warp_projection::launch_dspark_output<false>(source, weight, output, rows, staged,
                                                        stream);
}

}
