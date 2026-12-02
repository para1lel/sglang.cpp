#include "sglang/model_deepseek_v41/detail/dspark/kernels.h"

#include "sglang/model_deepseek_v41/detail/operators.h"

#include <cuda/std/array>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int width = 5120;
constexpr int vocab = 129280;
constexpr int lanes = 32;
constexpr int columns = 8;
constexpr int warps = 4;
constexpr int fragment = 16;

struct HeadProjection {
    const __nv_bfloat16* input;
    const __nv_bfloat16* weights;
    float* output;
    int rows;
};

struct Rows {
    const __nv_bfloat16* lower;
    const __nv_bfloat16* upper;
    int row;
    bool valid_lower;
    bool valid_upper;
};

__device__ unsigned pair(const __nv_bfloat16* address) {
    return *reinterpret_cast<const unsigned*>(address);
}

using Fragment = cuda::std::array<float, 4>;

__device__ void multiply(Fragment& acc, uint4 activation, uint2 weight) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(activation.x), "r"(activation.y), "r"(activation.z), "r"(activation.w), "r"(weight.x),
          "r"(weight.y));
}

template <int Groups>
__global__ __launch_bounds__(warps* lanes) void head_warps(HeadProjection data) {
    const int lane = static_cast<int>(threadIdx.x) % lanes;
    const int warp = static_cast<int>(threadIdx.x) / lanes;
    const int column = ((static_cast<int>(blockIdx.x) * warps) + warp) * columns;
    const int first_row = (static_cast<int>(blockIdx.y) * Groups * fragment) + (lane / 4);
    const int channel = (lane % 4) * 2;
    const auto weight_offset = static_cast<int64_t>(column + (lane / 4)) * width;
    const auto* weight = data.weights + weight_offset + channel;
    Rows sources[Groups]{};
    Fragment accumulators[Groups]{};
#pragma unroll
    for (int i = 0; i < Groups; ++i) {
        const int row = first_row + (i * fragment);
        const int upper = row + (fragment / 2);
        const bool valid_lower = row < data.rows;
        const bool valid_upper = upper < data.rows;
        sources[i] = {
            data.input + (static_cast<int64_t>(valid_lower ? row : 0) * width) + channel,
            data.input + (static_cast<int64_t>(valid_upper ? upper : 0) * width) + channel,
            row,
            valid_lower,
            valid_upper,
        };
    }
#pragma unroll 2
    for (int k = 0; k < width; k += fragment) {
        const unsigned b0 = pair(weight + k);
        const unsigned b1 = pair(weight + k + (fragment / 2));
#pragma unroll
        for (int i = 0; i < Groups; ++i) {
            const auto& source = sources[i];
            const unsigned a0 = source.valid_lower ? pair(source.lower + k) : 0U;
            const unsigned a1 = source.valid_upper ? pair(source.upper + k) : 0U;
            const unsigned a2 = source.valid_lower ? pair(source.lower + k + (fragment / 2)) : 0U;
            const unsigned a3 = source.valid_upper ? pair(source.upper + k + (fragment / 2)) : 0U;
            multiply(accumulators[i], make_uint4(a0, a1, a2, a3), make_uint2(b0, b1));
        }
    }
#pragma unroll
    for (int i = 0; i < Groups; ++i) {
        const auto& source = sources[i];
        const auto& result = accumulators[i];
        auto* destination = data.output + column + channel;
        if (source.valid_lower) {
            reinterpret_cast<float2*>(destination + (static_cast<int64_t>(source.row) * vocab))[0] =
                make_float2(result[0], result[1]);
        }
        if (source.valid_upper) {
            const int row = source.row + (fragment / 2);
            reinterpret_cast<float2*>(destination + (static_cast<int64_t>(row) * vocab))[0] =
                make_float2(result[2], result[3]);
        }
    }
}

template <int Groups> void launch(HeadProjection data, cudaStream_t stream) {
    const dim3 grid(vocab / (warps * columns), ((data.rows - 1) / (Groups * fragment)) + 1);
    head_warps<Groups><<<grid, warps * lanes, 0, stream>>>(data);
}

}

cudaError_t draft_project_head(const Operators& operators, const void* input, Matrix head,
                               float* output, int32_t rows, cudaStream_t stream) {
    if (rows <= 32 || rows > 120 || head.format != WeightFormat::bf16 || head.cols != width ||
        head.rows != vocab || reinterpret_cast<uintptr_t>(input) % alignof(unsigned) != 0 ||
        reinterpret_cast<uintptr_t>(head.data) % alignof(unsigned) != 0 ||
        reinterpret_cast<uintptr_t>(output) % alignof(float2) != 0) {
        return operators.linear(input, head, output, rows, Scalar::bf16, Scalar::fp32, stream);
    }
    const HeadProjection data{
        static_cast<const __nv_bfloat16*>(input),
        static_cast<const __nv_bfloat16*>(head.data),
        output,
        rows,
    };
    if (rows <= 48) {
        launch<3>(data, stream);
    } else if (rows > 96 || rows <= 64) {
        launch<4>(data, stream);
    } else if (rows <= 80) {
        launch<5>(data, stream);
    } else {
        launch<6>(data, stream);
    }
    return cudaGetLastError();
}
}
