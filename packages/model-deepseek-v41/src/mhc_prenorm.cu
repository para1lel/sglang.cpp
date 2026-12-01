#include "sglang/model_deepseek_v41/detail/mhc_prenorm.h"

#include <cuda.h>
#include <cuda_bf16.h>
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
constexpr int residual_width = hc_streams * hidden_width;
constexpr int collapse_threads = 64;
constexpr int collapse_vector = 8;
constexpr int collapse_half_tile = collapse_threads * collapse_vector;
constexpr int collapse_tile = 2 * collapse_half_tile;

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
        throw std::runtime_error("Encode DeepSeek mHC tensor map: " + std::to_string(result));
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

template <int width>
__global__ void prenorm_coefficients(PrenormPartials partials, MhcWeights weights,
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
    const float normalized = dot * rsqrtf((sumsq / width) + rms_epsilon);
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

template <int width, int splits>
constexpr auto prenorm_kernel =
    deep_gemm::sm100_tf32_hc_prenorm_gemm_impl<hc_coefficients, width, tile_rows, tile_coefficients,
                                               tile_k, splits, tensor_swizzle_bytes,
                                               pipeline_stages, warp_group, warp_group>;

template <int width, int splits> void configure_prenorm() {
    check_cuda(cudaFuncSetAttribute(prenorm_kernel<width, splits>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, gemm_shared_bytes),
               "Set DeepSeek mHC prenorm shared memory");
}

template <int width, int splits>
void launch_prenorm(int rows, CUtensorMap input, CUtensorMap weight, CUtensorMap dots,
                    float* squares, cudaStream_t stream) {
    const auto kernel = prenorm_kernel<width, splits>;
    const int tiles = (rows + tile_rows - 1) / tile_rows;
    kernel<<<splits * tiles, 2 * warp_group, gemm_shared_bytes, stream>>>(rows, input, weight, dots,
                                                                          squares);
    check_cuda(cudaGetLastError(), "Project DeepSeek mHC coefficients");
}

__device__ float reduce_collapse(float sum, float* workspace, int lane) {
    workspace[lane] = sum;
    __syncthreads();
    sum += workspace[static_cast<unsigned>(lane) ^ 32U];
    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_xor_sync(0xffffffffU, sum, offset);
    return sum;
}

__global__ void delayed_input(MhcPrenormBatch batch, const __nv_bfloat16* norm) {
    __shared__ __nv_bfloat16 collapsed[hidden_width];
    __shared__ float workspace[collapse_threads];
    const auto row = static_cast<size_t>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const auto* residual =
        static_cast<const __nv_bfloat16*>(batch.residual) + (row * residual_width);
    const auto* pre = batch.previous + (row * hc_coefficients);
    auto* input = static_cast<__nv_bfloat16*>(batch.input) + (row * hidden_width);
    float partials[2][collapse_vector]{};
    for (int start = 0; start < hidden_width; start += collapse_tile) {
        for (int half = 0; half < 2; ++half) {
            for (int item = 0; item < collapse_vector; ++item) {
                const int column =
                    start + (half * collapse_half_tile) + (lane * collapse_vector) + item;
                float value = 0.0F;
                for (int stream = 0; stream < hc_streams; ++stream)
                    value =
                        fmaf(pre[stream],
                             __bfloat162float(residual[(stream * hidden_width) + column]), value);
                collapsed[column] = __float2bfloat16_rn(value);
                const float rounded = __bfloat162float(collapsed[column]);
                partials[half][item] = fmaf(rounded, rounded, partials[half][item]);
            }
        }
    }
    float sum = 0.0F;
    for (int item = 0; item < collapse_vector; ++item) {
        sum += partials[0][item];
        sum += partials[1][item];
    }
    const float inverse =
        rsqrtf((reduce_collapse(sum, workspace, lane) / hidden_width) + rms_epsilon);
    for (int start = 0; start < hidden_width; start += collapse_half_tile) {
        for (int item = 0; item < collapse_vector; ++item) {
            const int column = start + (lane * collapse_vector) + item;
            input[column] = __float2bfloat16_rn(__bfloat162float(collapsed[column]) * inverse *
                                                __bfloat162float(norm[column]));
        }
    }
}

}

TargetMhcPrenorm::TargetMhcPrenorm(int device) : device_(device) {
    const DeviceGuard guard(device_);
    configure_prenorm<hidden_width, 1>();
    configure_prenorm<hidden_width, 4>();
    configure_prenorm<hidden_width, 16>();
    configure_prenorm<residual_width, 1>();
    configure_prenorm<residual_width, 4>();
    configure_prenorm<residual_width, 16>();
    check_cuda(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, device_),
               "Query DeepSeek mHC prenorm device");
}

template <int width>
void TargetMhcPrenorm::project(const MhcWeights& weights, const MhcPrenormBatch& batch) {
    const auto rows = batch.rows;
    auto* const stream = batch.stream;
    const int tiles = (rows + tile_rows - 1) / tile_rows;
    const int split_limit = std::min(sms_ / tiles, width / (4 * tile_k));
    int splits = split_limit > 1 ? 4 : 1;
    if (split_limit > 4)
        splits = 16;
    const size_t cells = static_cast<size_t>(rows) * splits;
    partials_.reserve(device_, cells * (hc_coefficients + 1) * sizeof(float));
    auto* dots = static_cast<float*>(partials_.data());
    auto* squares = dots + (cells * hc_coefficients);
    const auto row_count = static_cast<cuuint64_t>(rows);
    const auto a = tensor_map(batch.residual, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                              {width, row_count, cuuint64_t{width} * 2, tile_k, tile_rows});
    const auto b = tensor_map(weights.projection, CU_TENSOR_MAP_DATA_TYPE_TFLOAT32,
                              {
                                  width,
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
        launch_prenorm<width, 16>(rows, a, b, d, squares, stream);
        break;
    case 4:
        launch_prenorm<width, 4>(rows, a, b, d, squares, stream);
        break;
    default:
        launch_prenorm<width, 1>(rows, a, b, d, squares, stream);
        break;
    }
    prenorm_coefficients<width>
        <<<rows, 32, 0, stream>>>({dots, squares, rows, splits}, weights, batch.current);
    check_cuda(cudaGetLastError(), "Normalize DeepSeek mHC coefficients");
}

void TargetMhcPrenorm::initial(const MhcWeights& weights, void* input, float* coefficients,
                               int rows, cudaStream_t stream) {
    project<hidden_width>(weights, {input, nullptr, coefficients, input, rows, stream});
    check_cuda(rms_norm(input, weights.norm, input, rows, hidden_width, rms_epsilon, stream),
               "Normalize DeepSeek initial attention input");
}

void TargetMhcPrenorm::delayed(const MhcWeights& weights, const MhcPrenormBatch& batch) {
    project<residual_width>(weights, batch);
    delayed_input<<<batch.rows, collapse_threads, 0, batch.stream>>>(
        batch, static_cast<const __nv_bfloat16*>(weights.norm));
    check_cuda(cudaGetLastError(), "Normalize DeepSeek delayed attention input");
}

size_t TargetMhcPrenorm::device_bytes() const noexcept {
    return partials_.size();
}

}
