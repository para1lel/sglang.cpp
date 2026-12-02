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

template <int RowCount>
__global__ __launch_bounds__(warps* lanes) void head_vectors(HeadProjection data) {
    constexpr int unroll = RowCount < 6 ? 8 : 4;
    const int lane = static_cast<int>(threadIdx.x) % lanes;
    const int warp = static_cast<int>(threadIdx.x) / lanes;
    const int column = (static_cast<int>(blockIdx.x) * warps) + warp;
    const auto* weight = data.weights + (static_cast<int64_t>(column) * width) + lane;
    const auto* activation = data.input + lane;
    cuda::std::array<float, RowCount> sums{};
#pragma unroll unroll
    for (int k = 0; k < width; k += lanes) {
        const float value = __bfloat162float(weight[k]);
#pragma unroll
        for (int row = 0; row < RowCount; ++row) {
            if (RowCount == 5 || row < data.rows) {
                const int offset = (row * width) + k;
                sums[row] = fmaf(__bfloat162float(activation[offset]), value, sums[row]);
            }
        }
    }
#pragma unroll
    for (int row = 0; row < RowCount; ++row) {
        if (RowCount == 5 || row < data.rows) {
            float total = sums[row];
            for (int delta = lanes / 2; delta > 0; delta /= 2) {
                total += __shfl_down_sync(0xffffffffU, total, delta);
            }
            if (lane == 0) {
                data.output[(row * vocab) + column] = total;
            }
        }
    }
}

template <int Groups> void launch(HeadProjection data, cudaStream_t stream) {
    const dim3 grid(vocab / (warps * columns), ((data.rows - 1) / (Groups * fragment)) + 1);
    head_warps<Groups><<<grid, warps * lanes, 0, stream>>>(data);
}

constexpr int tile_k = 64;
constexpr int copy_elements = 8;

struct HeadTile {
    int first_column;
    int first_row;
};

struct TileCoordinate {
    int row;
    int offset;
};

__device__ int swizzled(TileCoordinate coordinate) {
    constexpr int vectors = tile_k / copy_elements;
    const auto bank = static_cast<unsigned>((coordinate.row % vectors) * copy_elements);
    const auto offset = static_cast<unsigned>(coordinate.offset) ^ bank;
    return (coordinate.row * tile_k) + static_cast<int>(offset);
}

template <int Groups>
__device__ void prefetch_head(__nv_bfloat16* tile, HeadProjection data, HeadTile block, int k) {
    constexpr int activation_rows = Groups * fragment;
    constexpr int tile_vectors = tile_k / copy_elements;
    constexpr int vectors = (activation_rows + (warps * columns)) * tile_vectors;
#pragma unroll
    for (int vector = static_cast<int>(threadIdx.x); vector < vectors; vector += warps * lanes) {
        const int row = vector / tile_vectors;
        const int offset = (vector % tile_vectors) * copy_elements;
        const bool activation = row < activation_rows;
        const int input_row = block.first_row + row;
        const bool valid = !activation || input_row < data.rows;
        const auto* global = activation ? data.input : data.weights;
        const int activation_row = valid ? input_row : 0;
        const int weight_row = (block.first_column + row) - activation_rows;
        const int global_row = activation ? activation_row : weight_row;
        const auto* source = global + (static_cast<int64_t>(global_row) * width) + k + offset;
        const auto* destination = tile + swizzled({row, offset});
        const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(destination));
        const int bytes = valid ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(shared), "l"(source),
                     "r"(bytes));
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ uint4 head_activation(const __nv_bfloat16* tile, TileCoordinate coordinate) {
    const auto* source = tile + swizzled(coordinate);
    const auto address = static_cast<unsigned>(__cvta_generic_to_shared(source));
    uint4 result{};
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(result.x), "=r"(result.y), "=r"(result.z), "=r"(result.w)
                 : "r"(address));
    return result;
}

__device__ uint2 head_weight(const __nv_bfloat16* tile, TileCoordinate coordinate) {
    const auto* source = tile + swizzled(coordinate);
    const auto address = static_cast<unsigned>(__cvta_generic_to_shared(source));
    uint2 result{};
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(result.x), "=r"(result.y)
                 : "r"(address));
    return result;
}

template <int Groups>
__global__ __launch_bounds__(warps* lanes) void head_pipelined(HeadProjection data) {
    constexpr int tile_rows = (Groups * fragment) + (warps * columns);
    alignas(16) __shared__ __nv_bfloat16 tiles[2][tile_rows * tile_k];
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % lanes;
    const int warp = thread / lanes;
    const HeadTile block{
        static_cast<int>(blockIdx.x) * warps * columns,
        static_cast<int>(blockIdx.y) * Groups * fragment,
    };
    const int a_row = lane % fragment;
    const int a_k = (lane / fragment) * copy_elements;
    const int b_row = (Groups * fragment) + (warp * columns) + (lane % columns);
    const int b_k = ((lane / columns) % 2) * copy_elements;
    Fragment accumulators[Groups]{};
    prefetch_head<Groups>(tiles[0], data, block, 0);
#pragma unroll 1
    for (int k = 0; k < width; k += tile_k) {
        const int stage = (k / tile_k) % 2;
        if (k + tile_k < width) {
            prefetch_head<Groups>(tiles[1 - stage], data, block, k + tile_k);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const auto* tile = tiles[stage];
#pragma unroll
        for (int offset = 0; offset < tile_k; offset += fragment) {
            const auto weight = head_weight(tile, {b_row, offset + b_k});
#pragma unroll
            for (int group = 0; group < Groups; ++group) {
                const auto activation =
                    head_activation(tile, {a_row + (group * fragment), offset + a_k});
                multiply(accumulators[group], activation, weight);
            }
        }
        __syncthreads();
    }
    const int column = block.first_column + (warp * columns) + ((lane % 4) * 2);
#pragma unroll
    for (int group = 0; group < Groups; ++group) {
        const int row = block.first_row + (group * fragment) + (lane / 4);
        const auto& result = accumulators[group];
        if (row < data.rows) {
            reinterpret_cast<float2*>(data.output + (static_cast<int64_t>(row) * vocab) +
                                      column)[0] = make_float2(result[0], result[1]);
        }
        const int upper = row + (fragment / 2);
        if (upper < data.rows) {
            reinterpret_cast<float2*>(data.output + (static_cast<int64_t>(upper) * vocab) +
                                      column)[0] = make_float2(result[2], result[3]);
        }
    }
}

template <int Groups> void pipeline(HeadProjection data, cudaStream_t stream) {
    const dim3 grid(vocab / (warps * columns), ((data.rows - 1) / (Groups * fragment)) + 1);
    head_pipelined<Groups><<<grid, warps * lanes, 0, stream>>>(data);
}

template <int Groups> void launch_exact(HeadProjection data, cudaStream_t stream) {
    const auto aligned =
        reinterpret_cast<uintptr_t>(data.input) | reinterpret_cast<uintptr_t>(data.weights);
    if (aligned % 16 == 0) {
        pipeline<Groups>(data, stream);
    } else {
        launch<Groups>(data, stream);
    }
}
}

cudaError_t draft_project_head(const Operators& operators, const void* input, Matrix head,
                               float* output, int32_t rows, cudaStream_t stream) {
    if (rows <= 1 || rows > 120 || head.format != WeightFormat::bf16 || head.cols != width ||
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
    if (rows < expert_tensor_min_rows) {
        if (rows == 5) {
            head_vectors<5><<<vocab / warps, warps * lanes, 0, stream>>>(data);
        } else if (rows <= 4) {
            head_vectors<4><<<vocab / warps, warps * lanes, 0, stream>>>(data);
        } else {
            head_vectors<7><<<vocab / warps, warps * lanes, 0, stream>>>(data);
        }
        return cudaGetLastError();
    }
    if (rows <= 32) {
        const auto aligned =
            reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(head.data);
        if (aligned % 16 != 0) {
            return operators.linear(input, head, output, rows, Scalar::bf16, Scalar::fp32, stream);
        }
        if (rows <= 16) {
            pipeline<1>(data, stream);
        } else {
            pipeline<2>(data, stream);
        }
        return cudaGetLastError();
    }
    if (rows <= 48) {
        launch_exact<3>(data, stream);
    } else if (rows > 96 || rows <= 64) {
        launch_exact<4>(data, stream);
    } else if (rows <= 80) {
        launch_exact<5>(data, stream);
    } else {
        launch_exact<6>(data, stream);
    }
    return cudaGetLastError();
}
}
