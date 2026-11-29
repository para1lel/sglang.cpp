#include "sglang/ops/cuda_status.h"
#include "sglang/text/bf16_head_projection.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/decode_proj_sm100.cuh"

#include <cuda_runtime.h>

namespace sglang {
namespace {

using namespace decode_proj;

struct Bf16DecodeShape {
    int out_width;
    int rows;
    int chunks;
};

template <int Columns>
__global__ __launch_bounds__(threads,
                             1) void bf16_decode(const __grid_constant__ CUtensorMap weight_map,
                                                 const __grid_constant__ CUtensorMap activation_map,
                                                 Bf16DecodeShape shape, __nv_bfloat16* output) {
    alignas(1024) extern __shared__ unsigned char tiles[];
    __shared__ Pipeline pipe;
    const auto [out_width, rows, chunks] = shape;
    const int splits = static_cast<int>(gridDim.x);
    const int first = static_cast<int>(blockIdx.x * chunks / splits);
    const int count = static_cast<int>((blockIdx.x + 1) * chunks / splits) - first;
    const int weight_row = static_cast<int>(blockIdx.y * tile_rows);
    const int activation_row = static_cast<int>(blockIdx.z * Columns);
    const int active = min(Columns, rows - activation_row);
    float result[Columns];
    bf16_tile(pipe, tiles, &weight_map, &activation_map, weight_row, activation_row, first, count,
              active, result);
    store_result(result, reinterpret_cast<float*>(tiles), splits, active, weight_row, out_width,
                 activation_row, output);
}

constexpr int scatter_stages = 4;

struct HeadOutputs {
    __nv_bfloat16* rows[bf16_head_wide_rows];
};

template <int Columns>
__global__ __launch_bounds__(threads, 1) void bf16_decode_scatter(
    const __grid_constant__ CUtensorMap weight_map,
    const __grid_constant__ CUtensorMap activation_map, int out_width, int active_rows, int chunks,
    const __grid_constant__ HeadOutputs output) {
    alignas(1024) extern __shared__ unsigned char scatter_tiles[];
    __shared__ DecodePipeline<scatter_stages> pipe;
    const int row_base = static_cast<int>(blockIdx.y) * tile_rows;
    float result[Columns];
    bf16_tile_scatter(pipe, scatter_tiles, &weight_map, &activation_map, row_base, chunks,
                      active_rows, result);
    store_result(result, nullptr, 1, active_rows, row_base, out_width, output.rows);
}

cudaError_t plan_bf16(const LaunchTarget& target, int row_blocks, int chunks, SplitPlan& plan) {
    return plan_splits(reinterpret_cast<const void*>(bf16_decode<tile_cols>), target, row_blocks,
                       chunks, stages * stage_bytes<tile_cols>, 0, plan);
}

std::optional<cudaError_t> encode_bf16(const LaunchTarget& target, CUtensorMap& weight_map,
                                       const __nv_bfloat16* weight, int out_width,
                                       CUtensorMap& activation_map, const __nv_bfloat16* input,
                                       int activation_rows, int columns, int in_width) {
    const int rows = out_width;
    auto status = encode_map(target, weight_map, weight, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, rows,
                             in_width, tile_rows);
    if (status == CUDA_SUCCESS)
        status = encode_map(target, activation_map, input, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
                            activation_rows, in_width, columns);
    if (status == CUDA_ERROR_NOT_SUPPORTED)
        return std::nullopt;
    if (status == CUDA_SUCCESS)
        return cudaSuccess;
    const auto mapped = ops_sm100::cuda_driver_status(status);
    return mapped == cudaErrorUnknown ? cudaErrorInvalidValue : mapped;
}
}

std::optional<cudaError_t> decode_proj::prepare_bf16_single_split(const LaunchTarget& target,
                                                                  int row_blocks, int chunks) {
    SplitPlan plan{};
    const auto status = plan_bf16(target, row_blocks, chunks, plan);
    if (status != cudaSuccess)
        return status;
    if (plan.splits != 1)
        return std::nullopt;
    int limit = 0;
    return configure(reinterpret_cast<const void*>(bf16_decode<16>), target.device, limit);
}

std::optional<cudaError_t> try_text_bf16_decode_sm100(const __nv_bfloat16* weight,
                                                      const __nv_bfloat16* input, int out_width,
                                                      int in_width, int rows, __nv_bfloat16* output,
                                                      cudaStream_t stream) {
    if (in_width % bf16_chunk_elements != 0 || !aligned16(weight) || !aligned16(input)) {
        return std::nullopt;
    }
    LaunchTarget target{};
    if (auto prepared = prepare_launch(stream, target); !prepared || *prepared != cudaSuccess) {
        return prepared;
    }
    int chunks = in_width / bf16_chunk_elements;
    const int row_blocks = (out_width + tile_rows - 1) / tile_rows;
    const void* full_kernel = reinterpret_cast<const void*>(bf16_decode<tile_cols>);
    SplitPlan plan{};
    auto status = plan_bf16(target, row_blocks, chunks, plan);
    if (status != cudaSuccess) {
        return status;
    }
    if (plan.splits == 0) {
        return std::nullopt;
    }
    const int columns = bf16_columns(rows);
    const void* kernel = full_kernel;
    if (columns != tile_cols) {
        kernel = columns == 16 ? reinterpret_cast<const void*>(bf16_decode<16>)
                               : reinterpret_cast<const void*>(bf16_decode<32>);
        int limit = 0;
        status = configure(kernel, target.device, limit);
        if (status != cudaSuccess) {
            return status;
        }
    }
    CUtensorMap weight_map;
    CUtensorMap activation_map;
    if (auto encoded = encode_bf16(target, weight_map, weight, out_width, activation_map, input,
                                   rows, columns, in_width);
        !encoded || *encoded != cudaSuccess)
        return encoded;
    Bf16DecodeShape shape{out_width, rows, chunks};
    void* args[] = {&weight_map, &activation_map, &shape, static_cast<void*>(&output)};
    const dim3 grid(plan.splits, row_blocks, ((rows - 1) / columns) + 1);
    const int shared = stages * (weight_bytes + (columns * 128));
    return launch_split(kernel, grid, shared, args, stream, grid.x);
}

std::optional<cudaError_t> decode_proj::scatter_bf16_head(const __nv_bfloat16* weight,
                                                          const __nv_bfloat16* input, int out_width,
                                                          int in_width, int rows,
                                                          __nv_bfloat16* const* output,
                                                          cudaStream_t stream) {
    LaunchTarget target{};
    if (auto prepared = prepare_launch(stream, target); !prepared || *prepared != cudaSuccess)
        return prepared;
    int chunks = in_width / bf16_chunk_elements;
    const int row_blocks = (out_width + tile_rows - 1) / tile_rows;
    SplitPlan plan{};
    const auto planned = plan_bf16(target, row_blocks, chunks, plan);
    if (planned != cudaSuccess)
        return planned;
    if (plan.splits != 1)
        return std::nullopt;

    int columns = bf16_head_wide_rows;
    const void* kernel = reinterpret_cast<const void*>(bf16_decode_scatter<bf16_head_wide_rows>);
    if (rows <= tile_cols) {
        columns = rows <= 32 ? 32 : tile_cols;
        kernel = columns == 32 ? reinterpret_cast<const void*>(bf16_decode_scatter<32>)
                               : reinterpret_cast<const void*>(bf16_decode_scatter<tile_cols>);
    }
    int limit = 0;
    const auto configured = configure(kernel, target.device, limit);
    if (configured != cudaSuccess)
        return configured;
    const int shared = scatter_stages * (weight_bytes + (columns * 128));
    if (shared > limit)
        return std::nullopt;

    CUtensorMap weight_map;
    CUtensorMap activation_map;
    if (auto encoded = encode_bf16(target, weight_map, weight, out_width, activation_map, input,
                                   rows, columns, in_width);
        !encoded || *encoded != cudaSuccess)
        return encoded;
    HeadOutputs destinations{};
    for (int row = 0; row < rows; ++row)
        destinations.rows[row] = output[row];
    void* args[] = {&weight_map, &activation_map, &out_width, &rows, &chunks, &destinations};
    return launch_split(kernel, dim3(1, row_blocks, 1), shared, args, stream, 1);
}
}
