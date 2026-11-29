#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/vision/device.h"

#include <stdexcept>
#include <string>

namespace sglang::vision_detail {
namespace {

const SglangOpsSm100VisionV1& launch_api() {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        throw std::runtime_error("Vision operator provider is unbound");
    }
    return *api->vision;
}

void check_launch(int32_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(static_cast<cudaError_t>(status)));
    }
}

}

void cast_patches(const float* input, Bf16* output, int count, cudaStream_t stream) {
    check_launch(launch_api().cast_patches(input, output, count, stream), "Cast vision patches");
}

void linear(const Bf16* input, Affine weights, Bf16* output, int rows, LinearWidths widths,
            cudaStream_t stream) {
    check_launch(launch_api().linear(input, weights.weight, weights.bias, output, rows,
                                     widths.input, widths.output, stream),
                 "Project vision rows");
}

void positions(const Bf16* table, Bf16* output, Grid grid, cudaStream_t stream) {
    check_launch(launch_api().positions(table, output,
                                        {grid.rows, grid.height, grid.width, grid.frame}, stream),
                 "Interpolate vision positions");
}

void add(Bf16* destination, const Bf16* value, int count, cudaStream_t stream) {
    check_launch(launch_api().add(destination, value, count, stream), "Add vision residual");
}

void normalize(const Bf16* input, Affine weights, Bf16* output, int rows, cudaStream_t stream) {
    check_launch(launch_api().normalize(input, weights.weight, weights.bias, output, rows, stream),
                 "Normalize vision rows");
}

void gelu(Bf16* data, int count, bool approximate, cudaStream_t stream) {
    check_launch(launch_api().gelu(data, count, static_cast<int32_t>(approximate), stream),
                 "Apply vision GELU");
}

void make_rotary(float2* table, Grid grid, cudaStream_t stream) {
    check_launch(
        launch_api().make_rotary(table, {grid.rows, grid.height, grid.width, grid.frame}, stream),
        "Build vision rotary table");
}

void rotate(const Bf16* qkv, const float2* table, Bf16* qk, Grid grid, cudaStream_t stream) {
    check_launch(launch_api().rotate(qkv, table, qk,
                                     {grid.rows, grid.height, grid.width, grid.frame}, stream),
                 "Rotate vision queries and keys");
}

void attend(const Bf16* qk, const Bf16* qkv, Bf16* context, Grid grid, cudaStream_t stream) {
    check_launch(launch_api().attend(qk, qkv, context,
                                     {grid.rows, grid.height, grid.width, grid.frame}, stream),
                 "Attend within vision temporal pairs");
}

}
