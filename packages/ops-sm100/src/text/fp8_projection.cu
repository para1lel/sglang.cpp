#include "sglang/text_ops.h"

#include "sglang/decoder_cuda.cuh"
#include "sglang/ops/cuda_status.h"
#include "sglang/text/mtp/draft_stream.h"
#include "sglang/text/fp8_projection.cuh"
#include "sglang/text/quantization/quantize_warp.cuh"
#include "sglang/text/text_cuda_primitives.cuh"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace sglang {
namespace {

using namespace text_kernel;
using namespace fp8_projection;

__device__ float fp8_pair_dot(std::uint16_t bits, __half2_raw rhs, float sum) {
    const auto lhs = __nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3);
    asm("fma.rn.f32.f16 %0, %1, %2, %0;" : "+f"(sum) : "h"(lhs.x), "h"(rhs.x));
    asm("fma.rn.f32.f16 %0, %1, %2, %0;" : "+f"(sum) : "h"(lhs.y), "h"(rhs.y));
    return sum;
}

__device__ float fp8x4_dot(unsigned lhs, unsigned rhs, float sum) {
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const auto shift = static_cast<unsigned>(pair * 16);
        const auto right =
            __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(rhs >> shift), __NV_E4M3);
        sum = fp8_pair_dot(static_cast<std::uint16_t>(lhs >> shift), right, sum);
    }
    return sum;
}

}

namespace fp8_projection {

using namespace text_kernel;

__device__ __inline_hint__ float fp8_pack_dot(uint4 lhs, uint4 rhs) {
    const float low = fp8x4_dot(lhs.y, rhs.y, fp8x4_dot(lhs.x, rhs.x, 0.0F));
    const float high = fp8x4_dot(lhs.w, rhs.w, fp8x4_dot(lhs.z, rhs.z, 0.0F));
    return low + high;
}

bool supports_wide_fp8(const std::uint8_t* weight, TextFp8ActivationView input, int in_width) {
    return in_width % (fp8_groups_per_warp * text_fp8_group_size) == 0 &&
           aligned(weight, fp8_pack_bytes) && aligned(input.values, fp8_pack_bytes);
}

__device__ __inline_hint__ uint4 load_fp8_weight(const void* address) {
    uint4 bits;
    const auto global = __cvta_generic_to_global(address);
    asm("ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(bits.x), "=r"(bits.y), "=r"(bits.z), "=r"(bits.w)
        : "l"(global)
        : "memory");
    return bits;
}

}

namespace {

using fp8_projection::fp8_pack_dot;

__global__ void fp8_decode_projection_kernel(TextFp8ActivationView input,
                                             decoder::DecodeFp8Projection matrix, int in_width) {
    const int groups = in_width / text_fp8_group_size;
    const int lane = static_cast<int>(threadIdx.x % warp_width);
    const int row = static_cast<int>((blockIdx.x * fp8_packed_warps) + (threadIdx.x / warp_width));
    if (row >= matrix.rows) {
        return;
    }
    constexpr int lanes_per_group = warp_width / fp8_groups_per_warp;
    const int lane_group = lane / lanes_per_group;
    const int lane_column = lane * fp8_pack_bytes;
    const auto offset = static_cast<std::size_t>(row) * in_width;
    const auto scale_offset = static_cast<std::size_t>(row / text_fp8_group_size) * groups;
    const auto* values = matrix.values + offset + lane_column;
    const auto* scales = matrix.scales + scale_offset + lane_group;
    float sum = 0.0F;
    for (int group = 0; group < groups; group += fp8_groups_per_warp) {
        const int column = group * text_fp8_group_size;
        const auto rhs = load_128(input.values + column + lane_column);
        const auto lhs = load_fp8_weight(values + column);
        const float dot = fp8_pack_dot(lhs, rhs);
        sum = fmaf(dot * input.scales[group + lane_group], __bfloat162float(scales[group]), sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        matrix.output[row] = __float2bfloat16_rn(sum);
    }
}

template <int Count> struct Fp8Projections {
    TextFp8Projection entries[Count];
};

struct Fp8MatrixShape {
    int out_width;
    int in_width;
    int groups;
};

template <int Count, int Channels = 1>
__global__ void fp8_batch_packed_kernel(const std::uint8_t* weight,
                                        const __nv_bfloat16* weight_scales, Fp8MatrixShape shape,
                                        Fp8Projections<Count> projections) {
    const auto [out_width, in_width, groups] = shape;
    static_assert(text_fp8_group_size % Channels == 0);
    const int lane = static_cast<int>(threadIdx.x % warp_width);
    const int row = Channels * ((blockIdx.x * fp8_packed_warps) + (threadIdx.x / warp_width));
    if (row >= out_width) {
        return;
    }
    const auto* row_weight = weight + (static_cast<std::size_t>(row) * in_width);
    const auto* row_scales =
        weight_scales + (static_cast<std::size_t>(row / text_fp8_group_size) * groups);
    constexpr int lanes_per_group = warp_width / fp8_groups_per_warp;
    const int lane_group = lane / lanes_per_group;
    const int lane_col = lane * fp8_pack_bytes;
    float sums[Count][Channels]{};
    for (int group = 0; group < groups; group += fp8_groups_per_warp) {
        const auto col = (static_cast<std::size_t>(group) * text_fp8_group_size) + lane_col;
        uint4 lhs[Channels];
#pragma unroll
        for (int channel = 0; channel < Channels; ++channel) {
            lhs[channel] =
                load_fp8_weight(row_weight + col + (static_cast<std::size_t>(channel) * in_width));
        }
        const int scale_index = group + lane_group;
        const float scale = __bfloat162float(row_scales[scale_index]);
#pragma unroll
        for (int index = 0; index < Count; ++index) {
            const auto input = projections.entries[index].input;
            const uint4 rhs = load_128(input.values + col);
            const float input_scale = input.scales[scale_index];
#pragma unroll
            for (int channel = 0; channel < Channels; ++channel) {
                const float scaled = fp8_pack_dot(lhs[channel], rhs) * input_scale;
                sums[index][channel] = fmaf(scaled, scale, sums[index][channel]);
            }
        }
    }
#pragma unroll
    for (int index = 0; index < Count; ++index) {
#pragma unroll
        for (int channel = 0; channel < Channels; ++channel) {
            const float sum = warp_sum(sums[index][channel]);
            if (lane == 0) {
                projections.entries[index].output[row + channel] = __float2bfloat16_rn(sum);
            }
        }
    }
}

template <int Count, int Channels = 1>
cudaError_t launch_fp8_batch(const std::uint8_t* weight, const __nv_bfloat16* weight_scales,
                             int out_width, int in_width, const TextFp8Projection* projections,
                             cudaStream_t stream) {
    Fp8Projections<Count> batch{};
    for (int index = 0; index < Count; ++index) {
        batch.entries[index] = projections[index];
    }
    fp8_batch_packed_kernel<Count, Channels>
        <<<divide_up(out_width, fp8_packed_warps * Channels), fp8_packed_warps * warp_width, 0,
           stream>>>(weight, weight_scales,
                     Fp8MatrixShape{out_width, in_width, text_fp8_group_count(in_width)}, batch);
    return cudaGetLastError();
}

constexpr int mlp_verify_rows = 5;
constexpr int mlp_verify_channels = 4;
constexpr int mlp_verify_steps = 2;
constexpr int mlp_verify_outputs = mlp_verify_channels * fp8_packed_warps;
constexpr int mlp_verify_groups = mlp_verify_steps * fp8_groups_per_warp;
static_assert(text_fp8_group_size % mlp_verify_channels == 0);
static_assert(decoder::sm100_hidden_width % mlp_verify_outputs == 0 &&
              decoder::sm100_intermediate_width % mlp_verify_outputs == 0);
static_assert(decoder::sm100_hidden_width % (mlp_verify_groups * text_fp8_group_size) == 0 &&
              decoder::sm100_intermediate_width % (mlp_verify_groups * text_fp8_group_size) == 0);

}

cudaError_t text_fp8_gemv(const std::uint8_t* weight, const __nv_bfloat16* weight_scales,
                          TextFp8ActivationView input, int out_width, int in_width,
                          __nv_bfloat16* output, cudaStream_t stream) {
    if (weight == nullptr || weight_scales == nullptr || input.values == nullptr ||
        input.scales == nullptr || output == nullptr || out_width <= 0 || in_width <= 0) {
        return cudaErrorInvalidValue;
    }
    if (!supports_wide_fp8(weight, input, in_width)) {
        return cudaErrorInvalidValue;
    }
    fp8_decode_projection_kernel<<<divide_up(out_width, fp8_packed_warps),
                                   fp8_packed_warps * warp_width, 0, stream>>>(
        input, decoder::DecodeFp8Projection{weight, weight_scales, output, out_width}, in_width);
    return cudaGetLastError();
}

cudaError_t text_fp8_gemm(const std::uint8_t* weight, const __nv_bfloat16* weight_scales,
                          int out_width, int in_width, const TextFp8Projection* projections,
                          int count, cudaStream_t stream) {
    const bool exact =
        (count == decoder::sm100_wide_draft_lanes || count == decoder::sm100_draft_rows) &&
        out_width == text_gqa_kv_width && in_width == decoder::sm100_hidden_width;
    if ((weight == nullptr) || (weight_scales == nullptr) || (projections == nullptr) ||
        out_width <= 0 || in_width <= 0 || count < 1 || (count > text_fp8_max_batch && !exact)) {
        return cudaErrorInvalidValue;
    }
    bool wide = true;
    for (int index = 0; index < count; ++index) {
        const auto& entry = projections[index];
        if ((entry.input.values == nullptr) || (entry.input.scales == nullptr) ||
            (entry.output == nullptr)) {
            return cudaErrorInvalidValue;
        }
        wide = wide && supports_wide_fp8(weight, entry.input, in_width);
    }
    switch (wide ? count : 0) {
    case decoder::sm100_draft_rows:
        return launch_fp8_batch<decoder::sm100_draft_rows>(weight, weight_scales, out_width,
                                                           in_width, projections, stream);
    case decoder::sm100_wide_draft_lanes:
        return launch_fp8_batch<decoder::sm100_wide_draft_lanes>(weight, weight_scales, out_width,
                                                                 in_width, projections, stream);
    case mlp_verify_rows:
        return launch_fp8_batch<5>(weight, weight_scales, out_width, in_width, projections, stream);
    case 4:
        return launch_fp8_batch<4>(weight, weight_scales, out_width, in_width, projections, stream);
    case 3:
        return launch_fp8_batch<3>(weight, weight_scales, out_width, in_width, projections, stream);
    case 2:
        return launch_fp8_batch<2>(weight, weight_scales, out_width, in_width, projections, stream);
    default:
        break;
    }
    for (int index = 0; index < count; ++index) {
        const auto& entry = projections[index];
        const auto status = text_fp8_gemv(weight, weight_scales, entry.input, out_width, in_width,
                                          entry.output, stream);
        if (status != cudaSuccess) {
            return status;
        }
    }
    return cudaSuccess;
}

}

namespace sglang::decoder::draft_stream {
namespace {

constexpr int width = sm100_hidden_width;
constexpr int fc_width = 2 * width;

template <int Count> struct FcRows {
    TextBf16Projection entries[Count];
};

struct DotPairOperands {
    uint2 weight;
    uint2 input;
};

__device__ __forceinline__ void dot_pair(float& first, float& second, DotPairOperands operands) {
    const auto [w0, w1] = operands.weight;
    const auto [x0, x1] = operands.input;
    asm("{ .reg .b64 sum, weight, input;\n"
        "mov.b64 sum, {%0,%1};\n"
        "mov.b64 weight, {%2,%3};\n"
        "mov.b64 input, {%4,%5};\n"
        "fma.rn.f32x2 sum, weight, input, sum;\n"
        "mov.b64 weight, {%6,%7};\n"
        "mov.b64 input, {%8,%9};\n"
        "fma.rn.f32x2 sum, weight, input, sum;\n"
        "mov.b64 {%0,%1}, sum; }"
        : "+f"(first), "+f"(second)
        : "r"(w0 << 16), "r"(w1 << 16), "r"(x0 << 16), "r"(x1 << 16), "r"(w0 & 0xffff0000U),
          "r"(w1 & 0xffff0000U), "r"(x0 & 0xffff0000U), "r"(x1 & 0xffff0000U));
}

template <int Count>
__global__
__launch_bounds__(block_threads) void stream_fc(const Bf16* weights,
                                                const __grid_constant__ FcRows<Count> rows) {
    constexpr int pack = sizeof(uint4) / sizeof(Bf16);
    const int lane = static_cast<int>(threadIdx.x % warp_width);
    const int row =
        static_cast<int>(((blockIdx.x * block_warps) + (threadIdx.x / warp_width)) * Count);
    const auto* weight = weights + (static_cast<std::size_t>(row) * fc_width);
    float first[Count][Count]{};
    float second[Count][Count]{};
#pragma unroll 4
    for (int column = lane * pack; column < fc_width; column += warp_width * pack) {
        uint4 values[Count];
#pragma unroll
        for (int index = 0; index < Count; ++index) {
            values[index] = load_128(rows.entries[index].input + column);
        }
#pragma unroll
        for (int channel = 0; channel < Count; ++channel) {
            const auto* source = weight + (std::ptrdiff_t{channel} * fc_width) + column;
            const auto packed = Count == 1 ? load_fp8_weight(source) : load_128(source);
#pragma unroll
            for (int index = 0; index < Count; ++index) {
                const auto input = values[index];
                dot_pair(first[index][channel], second[index][channel],
                         {.weight = {packed.x, packed.y}, .input = {input.x, input.y}});
                dot_pair(first[index][channel], second[index][channel],
                         {.weight = {packed.z, packed.w}, .input = {input.z, input.w}});
            }
        }
    }
#pragma unroll
    for (int index = 0; index < Count; ++index) {
#pragma unroll
        for (int channel = 0; channel < Count; ++channel) {
            const float sum = warp_sum(first[index][channel] + second[index][channel]);
            if (lane == 0)
                rows.entries[index].output[row + channel] = __float2bfloat16_rn(sum);
        }
    }
}

template <int Count>
cudaError_t launch_fc(const Bf16* weight, const TextBf16Projection* rows, cudaStream_t stream) {
    static_assert(width % (block_warps * Count) == 0);
    FcRows<Count> packed{};
    std::copy_n(rows, Count, packed.entries);
    stream_fc<Count><<<width / (block_warps * Count), block_threads, 0, stream>>>(weight, packed);
    return cudaGetLastError();
}

template <int Count>
__global__ void stream_kv(const std::uint8_t* key, const Bf16* key_scales,
                          const std::uint8_t* value, const Bf16* value_scales,
                          const __grid_constant__ Fp8Projections<2 * Count> rows) {
    static_assert(width % text_fp8_group_size == 0);
    constexpr int groups = width / text_fp8_group_size;
    constexpr int lanes_per_group = warp_width / fp8_groups_per_warp;
    const int target = static_cast<int>(blockIdx.y);
    const auto* weight = target == 0 ? key : value;
    const auto* scales = target == 0 ? key_scales : value_scales;
    const int lane = static_cast<int>(threadIdx.x % warp_width);
    const int row = static_cast<int>((blockIdx.x * fp8_packed_warps) + (threadIdx.x / warp_width));
    weight += static_cast<std::size_t>(row) * width;
    scales += std::ptrdiff_t{row / text_fp8_group_size} * groups;
    float sums[Count]{};
#pragma unroll 2
    for (int group = 0; group < groups; group += fp8_groups_per_warp) {
        const int col = (group * text_fp8_group_size) + (lane * fp8_pack_bytes);
        const int scale_index = group + (lane / lanes_per_group);
        const float scale = __bfloat162float(scales[scale_index]);
        const uint4 lhs = load_fp8_weight(weight + col);
#pragma unroll
        for (int index = 0; index < Count; ++index) {
            const auto input = rows.entries[index].input;
            const uint4 rhs = load_128(input.values + col);
            const float low = fp8x4_dot(lhs.y, rhs.y, fp8x4_dot(lhs.x, rhs.x, 0.0F));
            const float high = fp8x4_dot(lhs.w, rhs.w, fp8x4_dot(lhs.z, rhs.z, 0.0F));
            sums[index] = fmaf((low + high) * input.scales[scale_index], scale, sums[index]);
        }
    }
#pragma unroll
    for (int index = 0; index < Count; ++index) {
        const float sum = warp_sum(sums[index]);
        if (lane == 0)
            rows.entries[(target * Count) + index].output[row] = __float2bfloat16_rn(sum);
    }
}

template <int Count>
cudaError_t launch_kv(const std::uint8_t* key, const Bf16* key_scales, const std::uint8_t* value,
                      const Bf16* value_scales, const TextFp8Projection* rows,
                      cudaStream_t stream) {
    static_assert(text_gqa_kv_width % fp8_packed_warps == 0);
    Fp8Projections<2 * Count> packed{};
    std::copy_n(rows, 2 * Count, packed.entries);
    const dim3 grid(text_gqa_kv_width / fp8_packed_warps, 2);
    stream_kv<Count><<<grid, fp8_packed_warps * warp_width, 0, stream>>>(key, key_scales, value,
                                                                         value_scales, packed);
    return cudaGetLastError();
}

}

cudaError_t prepare() {
    const void* kernels[] = {
        reinterpret_cast<const void*>(stream_fc<1>),
        reinterpret_cast<const void*>(stream_fc<2>),
        reinterpret_cast<const void*>(stream_kv<1>),
        reinterpret_cast<const void*>(stream_kv<2>),
    };
    for (const auto* kernel : kernels) {
        cudaFuncAttributes attributes{};
        const auto status = cudaFuncGetAttributes(&attributes, kernel);
        if (status != cudaSuccess)
            return status;
        if (attributes.binaryVersion != 100 || attributes.localSizeBytes != 0) {
            return cudaErrorNotSupported;
        }
    }
    return cudaSuccess;
}

cudaError_t project_fc(const Bf16* weight, const TextBf16Projection* rows, int count,
                       cudaStream_t stream) {
    if (count == 1)
        return launch_fc<1>(weight, rows, stream);
    if (count == 2)
        return launch_fc<2>(weight, rows, stream);
    return cudaErrorInvalidValue;
}

cudaError_t project_kv(const std::uint8_t* key, const Bf16* key_scales, const std::uint8_t* value,
                       const Bf16* value_scales, const TextFp8Projection* rows, int count,
                       cudaStream_t stream) {
    if (count == 1)
        return launch_kv<1>(key, key_scales, value, value_scales, rows, stream);
    if (count == 2)
        return launch_kv<2>(key, key_scales, value, value_scales, rows, stream);
    return cudaErrorInvalidValue;
}

}
