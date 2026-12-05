#include "sglang/ops/deepseek_v41.h"

#include <cuda_bf16.h>
#include <cuda_pipeline.h>
#include <mma.h>
#include <optional>

namespace sglang::deepseek_v41 {
namespace bf16_projection {
std::optional<cudaError_t> launch(const void* input, Matrix weight, void* output, int32_t rows,
                                  Scalar output_type, cudaStream_t stream);
}

namespace {

constexpr int half = 16;
constexpr int columns = 32;
constexpr int step = 64;
constexpr int vector_width = 8;

struct Projection {
    const __nv_bfloat16* input;
    const __nv_bfloat16* weight;
    void* output;
    int32_t rows;
    int32_t width;
    int32_t inner;
};

struct TileOrigin {
    int row;
    int column;
};

template <int Rows> struct Tiles {
    alignas(32) __nv_bfloat16 input[Rows][step];
    alignas(32) __nv_bfloat16 weight[columns][step];
};

template <int Rows>
__device__ void load_tiles(Tiles<Rows>& tiles, const Projection& projection, TileOrigin origin,
                           int offset) {
    constexpr int vectors = step / vector_width;
    constexpr int threads = Rows * 4;
    for (int i = static_cast<int>(threadIdx.x); i < (Rows + columns) * vectors; i += threads) {
        const int r = i / vectors;
        const int k = i % vectors * vector_width;
        if (r < Rows) {
            const bool valid = origin.row + r < projection.rows;
            const int source_row = valid ? origin.row + r : 0;
            const auto* source = projection.input +
                                 (static_cast<int64_t>(source_row) * projection.inner) + offset + k;
            __pipeline_memcpy_async(&tiles.input[r][k], source, 16, valid ? 0 : 16);
        } else {
            const int n = r - Rows;
            const auto* source = projection.weight +
                                 (static_cast<int64_t>(origin.column + n) * projection.inner) +
                                 offset + k;
            __pipeline_memcpy_async(&tiles.weight[n][k], source, 16);
        }
    }
    __pipeline_commit();
}

template <int Rows, bool Float>
__global__ __launch_bounds__(Rows * 4) void project(Projection projection) {
    using namespace nvcuda;
    __shared__ Tiles<Rows> tiles[2];
    alignas(32) __shared__ float output[Rows][columns];
    const int row = static_cast<int>(blockIdx.y) * Rows;
    const int column = static_cast<int>(blockIdx.x) * columns;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int m = warp / 2 * half;
    const int n = warp % 2 * half;
    wmma::fragment<wmma::accumulator, half, half, half, float> accumulator;
    wmma::fill_fragment(accumulator, 0.F);
    const TileOrigin origin{row, column};
    load_tiles(tiles[0], projection, origin, 0);
    unsigned int current = 0;
    for (int offset = step; offset <= projection.inner; offset += step) {
        if (offset < projection.inner) {
            load_tiles(tiles[current ^ 1U], projection, origin, offset);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < step; k += half) {
            wmma::fragment<wmma::matrix_a, half, half, half, __nv_bfloat16, wmma::row_major> left;
            wmma::fragment<wmma::matrix_b, half, half, half, __nv_bfloat16, wmma::col_major> right;
            wmma::load_matrix_sync(left, &tiles[current].input[m][k], step);
            wmma::load_matrix_sync(right, &tiles[current].weight[n][k], step);
            wmma::mma_sync(accumulator, left, right, accumulator);
        }
        __syncthreads();
        current ^= 1U;
    }
    if constexpr (Float) {
        if (row + Rows <= projection.rows) {
            auto* destination = static_cast<float*>(projection.output) +
                                (static_cast<int64_t>(row + m) * projection.width) + column + n;
            wmma::store_matrix_sync(destination, accumulator, projection.width,
                                    wmma::mem_row_major);
            return;
        }
    }
    wmma::store_matrix_sync(&output[m][n], accumulator, columns, wmma::mem_row_major);
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < Rows * columns; i += Rows * 4) {
        const int r = i / columns;
        const int c = i % columns;
        if (row + r >= projection.rows)
            break;
        const int64_t dest = (static_cast<int64_t>(row + r) * projection.width) + column + c;
        if constexpr (Float)
            static_cast<float*>(projection.output)[dest] = output[r][c];
        else
            static_cast<__nv_bfloat16*>(projection.output)[dest] = __float2bfloat16(output[r][c]);
    }
}

template <int Rows> void launch(Projection projection, Scalar type, cudaStream_t stream) {
    const dim3 grid(projection.width / columns, ((projection.rows - 1) / Rows) + 1);
    if (type == Scalar::fp32)
        project<Rows, true><<<grid, Rows * 4, 0, stream>>>(projection);
    else
        project<Rows, false><<<grid, Rows * 4, 0, stream>>>(projection);
}

}

cudaError_t linear_bf16(const void* input, Matrix weight, void* output, int32_t rows,
                        Scalar output_type, cudaStream_t stream) {
    if (weight.rows >= 512) {
        if (const auto status =
                bf16_projection::launch(input, weight, output, rows, output_type, stream)) {
            return *status;
        }
    }
    const auto pointers = reinterpret_cast<uintptr_t>(input) |
                          reinterpret_cast<uintptr_t>(weight.data) |
                          reinterpret_cast<uintptr_t>(output);
    const auto min_rows =
        weight.rows == columns && output_type == Scalar::bf16 ? expert_tensor_min_rows : 128;
    if (rows < min_rows || rows > 65535 * 16 || weight.format != WeightFormat::bf16 ||
        weight.cols != 5120 || weight.rows <= 0 || weight.rows % columns != 0 ||
        (pointers & 31U) != 0 || input == nullptr || weight.data == nullptr || output == nullptr) {
        return linear(input, weight, output, rows, Scalar::bf16, output_type, stream);
    }
    const Projection projection{
        static_cast<const __nv_bfloat16*>(input),
        static_cast<const __nv_bfloat16*>(weight.data),
        output,
        rows,
        weight.rows,
        weight.cols,
    };
    if (rows <= 512 || weight.rows == columns)
        launch<16>(projection, output_type, stream);
    else
        launch<32>(projection, output_type, stream);
    return cudaGetLastError();
}

}
