#include "sglang/ops/detail/expert_projection.h"

#include <cuda_runtime.h>

#include <limits>
#include <optional>

namespace sglang::deepseek_v41 {
namespace packed_pipeline {

std::optional<cudaError_t> launch(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                                  uint8_t* output, uint8_t* output_scales, void* bf16, int rows,
                                  int groups, cudaStream_t stream);
}

namespace {

constexpr int tile_width = 128;
constexpr int scale_width = 32;
constexpr int max_grid_axis = 65535;

struct PackedDestination {
    uint8_t* values;
    uint8_t* scales;
    void* bf16;
};

struct PackedProjection {
    ExpertFp8Input input;
    Matrix weight;
    PackedDestination output;
    int rows;
    int groups;
};

cudaError_t project_packed(const PackedProjection& p, cudaStream_t stream) {
    if (p.rows == 0) {
        return cudaSuccess;
    }
    const auto& input = p.input;
    const auto& output = p.output;
    const auto weight = p.weight;
    if (p.rows < 0 || (p.rows - 1) / expert_tile_rows >= max_grid_axis || p.groups < 1 ||
        p.groups > max_grid_axis || weight.rows < p.groups || weight.rows % p.groups != 0 ||
        weight.cols < tile_width || weight.cols % tile_width != 0 ||
        weight.format != WeightFormat::mxfp8 || input.values == nullptr ||
        input.scales == nullptr || weight.data == nullptr || weight.scales == nullptr ||
        reinterpret_cast<uintptr_t>(input.values) % sizeof(uint4) != 0 ||
        reinterpret_cast<uintptr_t>(weight.data) % sizeof(uint4) != 0 ||
        reinterpret_cast<uintptr_t>(input.scales) % sizeof(unsigned) != 0 ||
        reinterpret_cast<uintptr_t>(weight.scales) % sizeof(unsigned) != 0) {
        return cudaErrorInvalidValue;
    }
    const int columns = weight.rows / p.groups;
    if (output.bf16 == nullptr &&
        (output.values == nullptr || output.scales == nullptr || columns % scale_width != 0)) {
        return cudaErrorInvalidValue;
    }
    if (const auto accelerated =
            packed_pipeline::launch(input.values, input.scales, weight, output.values,
                                    output.scales, output.bf16, p.rows, p.groups, stream)) {
        return *accelerated;
    }
    const dim3 grid(((columns - 1) / tile_width) + 1, ((p.rows - 1) / expert_tile_rows) + 1,
                    p.groups);
    return packed_pipeline::launch_fallback(input, weight, output.values, output.scales,
                                            output.bf16, grid, p.rows, stream);
}

}

cudaError_t grouped_linear_mxfp8(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                                 uint8_t* output, uint8_t* output_scales, int32_t rows,
                                 int32_t groups, cudaStream_t stream) {
    const PackedProjection projection{
        {input, input_scales, weight.cols}, weight, {output, output_scales, nullptr}, rows, groups,
    };
    return project_packed(projection, stream);
}

cudaError_t linear_mxfp8(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                         void* output, int32_t rows, cudaStream_t stream) {
    return project_packed(
        {{input, input_scales, weight.cols}, weight, {nullptr, nullptr, output}, rows, 1}, stream);
}

namespace {

cudaError_t project_experts(ExpertFp8Input input, RoutedExpertBank bank, void* output,
                            ExpertFp8Jobs jobs, const int32_t* active_jobs, cudaStream_t stream) {
    if (jobs.count == 0)
        return cudaSuccess;

    const auto blocks = static_cast<int64_t>(jobs.count) * (jobs.output_width / tile_width);
    if (jobs.count < 0 || jobs.output_width <= 0 || jobs.output_width % tile_width != 0 ||
        blocks > std::numeric_limits<int32_t>::max() || input.values == nullptr ||
        input.scales == nullptr || bank.weights == nullptr || output == nullptr ||
        jobs.tiles == nullptr) {
        return cudaErrorInvalidValue;
    }
    constexpr int hidden = 5120;
    constexpr int intermediate = 2304;
    const bool checkpoint_shape = (input.width == hidden && jobs.output_width == intermediate) ||
                                  (input.width == intermediate && jobs.output_width == hidden);
    if (bank.maps != nullptr && checkpoint_shape &&
        reinterpret_cast<uintptr_t>(input.values) % sizeof(uint4) == 0 &&
        reinterpret_cast<uintptr_t>(input.scales) % sizeof(unsigned) == 0) {
        return packed_pipeline::launch_expert_tma(input, bank, output, jobs, blocks, active_jobs,
                                                  stream);
    }
    return packed_pipeline::launch_expert(input, bank.weights, output, jobs, blocks, active_jobs,
                                          stream);
}
}

cudaError_t linear_expert_mxfp8(ExpertFp8Input input, Matrix weight, const Matrix* weights,
                                void* output, ExpertFp8Jobs jobs, cudaStream_t stream) {
    if (jobs.count == 0) {
        return cudaSuccess;
    }
    if (jobs.tiles == nullptr) {
        return linear_mxfp8(input.values, input.scales, weight, output, jobs.count, stream);
    }
    return linear_expert_mxfp8_bounded(input, weights, output, jobs, nullptr, stream);
}

cudaError_t linear_expert_mxfp8_bounded(ExpertFp8Input input, const Matrix* weights, void* output,
                                        ExpertFp8Jobs jobs, const int32_t* active_jobs,
                                        cudaStream_t stream) {
    return project_experts(input, {weights, nullptr}, output, jobs, active_jobs, stream);
}

cudaError_t linear_expert_mxfp8_tma(ExpertFp8Input input, RoutedExpertBank bank, void* output,
                                    ExpertFp8Jobs jobs, const int32_t* active_jobs,
                                    cudaStream_t stream) {
    return project_experts(input, bank, output, jobs, active_jobs, stream);
}
}
