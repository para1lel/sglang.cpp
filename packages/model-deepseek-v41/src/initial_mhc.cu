#include "sglang/model_deepseek_v41/detail/initial_mhc.h"

#include <cuda.h>
#include <deep_gemm/impls/sm100_tf32_hc_prenorm_gemm.cuh>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace sglang::deepseek_v41 {
namespace {

constexpr int tile_rows = 64;
constexpr int tile_k = 64;
constexpr int tile_coefficients = 32;
constexpr int pipeline_stages = 12;
constexpr int warp_group = 128;
constexpr int tensor_swizzle_bytes = 128;
constexpr int activation_stage_bytes = tile_rows * tile_k * 2;
constexpr int weight_stage_bytes = tile_coefficients * tile_k * static_cast<int>(sizeof(float));
constexpr int staged_bytes = (activation_stage_bytes + weight_stage_bytes) * pipeline_stages;
constexpr int store_bytes = tile_rows * tensor_swizzle_bytes;
constexpr int barrier_count = (pipeline_stages * 4) + 1;
constexpr int barrier_bytes = barrier_count * 8;
constexpr int gemm_shared_bytes = staged_bytes + store_bytes + barrier_bytes + 4;
constexpr float mix_epsilon = 1e-6F;
constexpr int sinkhorn_iterations = 20;

struct TensorMapLayout {
    cuuint64_t width = 0;
    cuuint64_t rows = 0;
    cuuint64_t row_stride = 0;
    cuuint32_t box_width = 0;
    cuuint32_t box_rows = 0;
    int splits = 1;
};

CUtensorMap tensor_map(const void* pointer, CUtensorMapDataType type,
                       const TensorMapLayout& layout) {
    CUtensorMap map{};
    const cuuint64_t shape[]{layout.width, layout.rows, static_cast<cuuint64_t>(layout.splits)};
    const cuuint64_t strides[]{layout.row_stride, layout.rows * layout.row_stride};
    const cuuint32_t box[]{layout.box_width, layout.box_rows, 1};
    const cuuint32_t element_strides[]{1, 1, 1};
    const auto address = reinterpret_cast<CUdeviceptr>(pointer);
    const auto result = cuTensorMapEncodeTiled(
        &map, type, layout.splits == 1 ? 2 : 3, reinterpret_cast<void*>(address), shape, strides,
        box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (result != CUDA_SUCCESS)
        throw std::runtime_error("Encode DeepSeek initial mHC tensor map: " +
                                 std::to_string(result));
    return map;
}

template <int stride> __device__ float sinkhorn_sum(float value) {
    value += __shfl_xor_sync(0xffffffffU, value, 2 * stride);
    return value + __shfl_xor_sync(0xffffffffU, value, stride);
}

struct PrenormPartials {
    float* dots;
    float* squares;
    int rows;
    int splits;
};

__global__ void initial_coefficients(PrenormPartials partials, MhcWeights weights,
                                     float* coefficients) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    float dot = 0.0F;
    float sumsq = 0.0F;
    const int coefficient = lane % hc_coefficients;
    for (int split = 0; split < partials.splits; ++split) {
        const int entry = (split * partials.rows) + row;
        dot += partials.dots[(entry * hc_coefficients) + coefficient];
        sumsq += partials.squares[entry];
    }
    const float normalized = dot * rsqrtf((sumsq / hidden_width) + rms_epsilon);
    auto* output = coefficients + (static_cast<size_t>(row) * hc_coefficients);
    if (lane < 8) {
        const int group = lane / hc_streams;
        const float logit = fmaf(normalized, weights.scale[group], weights.base[lane]);
        const float sigmoid = 1.0F / (1.0F + expf(-logit));
        output[lane] = group == 0 ? sigmoid + mix_epsilon : sigmoid * 2.0F;
    }
    const int index = (lane % (hc_streams * hc_streams)) + (2 * hc_streams);
    const float value = __shfl_sync(0xffffffffU, normalized, index);
    float logit = fmaf(value, weights.scale[2], weights.base[index]);
    float maximum = fmaxf(logit, __shfl_xor_sync(0xffffffffU, logit, 2));
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, 1));
    logit = expf(logit - maximum);
    logit = (logit / sinkhorn_sum<1>(logit)) + mix_epsilon;
    logit /= sinkhorn_sum<4>(logit) + mix_epsilon;
    for (int iteration = 1; iteration < sinkhorn_iterations; ++iteration) {
        logit /= sinkhorn_sum<1>(logit) + mix_epsilon;
        logit /= sinkhorn_sum<4>(logit) + mix_epsilon;
    }
    if (lane < 16)
        output[index] = logit;
}

template <int splits>
constexpr auto prenorm_kernel = deep_gemm::sm100_tf32_hc_prenorm_gemm_impl<
    hc_coefficients, hidden_width, tile_rows, tile_coefficients, tile_k, splits,
    tensor_swizzle_bytes, pipeline_stages, warp_group, warp_group>;

template <int splits> void configure_prenorm() {
    check_cuda(cudaFuncSetAttribute(prenorm_kernel<splits>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, gemm_shared_bytes),
               "Set DeepSeek initial mHC shared memory");
}

template <int splits>
void launch_prenorm(int rows, CUtensorMap input, CUtensorMap weight, CUtensorMap dots,
                    float* squares, cudaStream_t stream) {
    const auto kernel = prenorm_kernel<splits>;
    const int tiles = (rows + tile_rows - 1) / tile_rows;
    kernel<<<splits * tiles, 2 * warp_group, gemm_shared_bytes, stream>>>(rows, input, weight, dots,
                                                                          squares);
    check_cuda(cudaGetLastError(), "Project DeepSeek initial mHC coefficients");
}

}

InitialMhc::InitialMhc(int device) : device_(device) {
    const DeviceGuard guard(device_);
    configure_prenorm<1>();
    configure_prenorm<4>();
    configure_prenorm<16>();
    check_cuda(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, device_),
               "Query DeepSeek initial mHC device");
}

void InitialMhc::forward(const MhcWeights& weights, void* input, float* coefficients, int rows,
                         cudaStream_t stream) {
    const int tiles = (rows + tile_rows - 1) / tile_rows;
    const int split_limit = std::min(sms_ / tiles, hidden_width / (4 * tile_k));
    int splits = split_limit > 1 ? 4 : 1;
    if (split_limit > 4)
        splits = 16;
    const size_t cells = static_cast<size_t>(rows) * splits;
    partials_.reserve(device_, cells * (hc_coefficients + 1) * sizeof(float));
    auto* dots = static_cast<float*>(partials_.data());
    auto* squares = dots + (cells * hc_coefficients);
    const auto row_count = static_cast<cuuint64_t>(rows);
    const auto a =
        tensor_map(input, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                   {hidden_width, row_count, cuuint64_t{hidden_width} * 2, tile_k, tile_rows});
    const auto b = tensor_map(weights.projection, CU_TENSOR_MAP_DATA_TYPE_TFLOAT32,
                              {
                                  hidden_width,
                                  hc_coefficients,
                                  cuuint64_t{hc_streams} * hidden_width * sizeof(float),
                                  tensor_swizzle_bytes / sizeof(float),
                                  tile_coefficients,
                              });
    const auto d = tensor_map(dots, CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
                              {
                                  hc_coefficients,
                                  row_count,
                                  hc_coefficients * sizeof(float),
                                  tile_coefficients,
                                  tile_rows,
                                  splits,
                              });
    switch (splits) {
    case 16:
        launch_prenorm<16>(rows, a, b, d, squares, stream);
        break;
    case 4:
        launch_prenorm<4>(rows, a, b, d, squares, stream);
        break;
    default:
        launch_prenorm<1>(rows, a, b, d, squares, stream);
        break;
    }
    initial_coefficients<<<rows, 32, 0, stream>>>({dots, squares, rows, splits}, weights,
                                                  coefficients);
    check_cuda(cudaGetLastError(), "Normalize DeepSeek initial mHC coefficients");
    check_cuda(rms_norm(input, weights.norm, input, rows, hidden_width, rms_epsilon, stream),
               "Normalize DeepSeek initial attention input");
}

size_t InitialMhc::device_bytes() const noexcept {
    return partials_.size();
}

}
