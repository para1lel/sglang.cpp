#include "sglang/model_deepseek_v41/detail/wide_mhc.h"

#include <deep_gemm/impls/sm100_mega_mhc.cuh>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace sglang::deepseek_v41 {
namespace {

namespace layout = deep_gemm::layout::mega_mhc;
constexpr int sm_count = 148;
constexpr int channels = hc_streams;
constexpr int width = hidden_width;
constexpr size_t combination_offset = 2 * size_t{channels};
constexpr int coefficients = hc_coefficients;
constexpr int shared_bytes = sizeof(layout::SharedStorage);
constexpr int block_rows = layout::BLOCK_M;
constexpr int tile_rows = 4096;
constexpr int wide_splits = layout::kDefaultNumSplits;
constexpr int short_splits = 20;
constexpr size_t hidden_bytes = width * sizeof(uint16_t);

void require_driver(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* label = nullptr;
        cuGetErrorString(status, &label);
        throw std::runtime_error(std::string("Encode wide mHC tensor map: ") +
                                 (label == nullptr ? "CUDA error" : label));
    }
}

int splits(int rows) {
    const auto blocks = layout::Workspace<>::get_num_m_blocks(rows);
    const int maximum =
        std::max(static_cast<int>(layout::kDefaultNumSplits), sm_count / static_cast<int>(blocks));
    const int tiles = width / layout::BLOCK_K;
    const int per_split = (tiles + maximum - 1) / maximum;
    return (tiles + per_split - 1) / per_split;
}

template <size_t N>
CUtensorMap tensor_map(const void* pointer, CUtensorMapDataType type,
                       const std::array<cuuint64_t, N>& dims,
                       const std::array<cuuint64_t, N - 1>& strides,
                       const std::array<cuuint32_t, N>& box, CUtensorMapSwizzle swizzle) {
    constexpr auto one = [] {
        std::array<cuuint32_t, N> result{};
        result.fill(1);
        return result;
    }();
    CUtensorMap result{};
    const auto address = reinterpret_cast<CUdeviceptr>(pointer);
    require_driver(cuTensorMapEncodeTiled(
        &result, type, N, reinterpret_cast<void*>(address), dims.data(), strides.data(), box.data(),
        one.data(), CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return result;
}

CUtensorMap hidden_map(const void* hidden, int rows) {
    return tensor_map<2>(hidden, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                         {width, static_cast<unsigned>(rows)}, {width * sizeof(uint16_t)},
                         {layout::BLOCK_K, block_rows}, CU_TENSOR_MAP_SWIZZLE_128B);
}

CUtensorMap residual_map(const void* residual, int rows) {
    return tensor_map<3>(residual, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                         {width, static_cast<unsigned>(rows), channels},
                         {channels * hidden_bytes, hidden_bytes},
                         {layout::BLOCK_K, block_rows, channels}, CU_TENSOR_MAP_SWIZZLE_128B);
}

CUtensorMap weight_map(const float* projection) {
    return tensor_map<3>(projection, CU_TENSOR_MAP_DATA_TYPE_TFLOAT32,
                         {width, coefficients, channels},
                         {channels * size_t{width} * sizeof(float), width * sizeof(float)},
                         {layout::BLOCK_K / 2, coefficients, channels}, CU_TENSOR_MAP_SWIZZLE_128B);
}

CUtensorMap coefficient_map(const float* pointer, int rows, unsigned count,
                            CUtensorMapSwizzle swizzle) {
    return tensor_map<2>(pointer, CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
                         {count, static_cast<unsigned>(rows)}, {coefficients * sizeof(float)},
                         {count, block_rows}, swizzle);
}

__global__ void pack_coefficients(const float* separated, float* packed, size_t rows) {
    const auto element = (static_cast<size_t>(blockDim.x) * blockIdx.x) + threadIdx.x;
    if (element >= rows * coefficients)
        return;
    const auto row = element / coefficients;
    const auto column = element % coefficients;
    if (column < channels) {
        packed[element] = separated[(row * channels) + column];
    } else if (column < combination_offset) {
        packed[element] = separated[((rows + row) * channels) + column - channels];
    } else {
        packed[element] = separated[(rows * combination_offset) + (row * channels * channels) +
                                    column - combination_offset];
    }
}

template <int count>
constexpr auto kernel =
    deep_gemm::sm100_mega_mhc_impl<width, count, sm_count, true, true, false, 0>;

struct Launch {
    CUtensorMap residual;
    CUtensorMap branch;
    CUtensorMap projection;
    CUtensorMap previous_post;
    CUtensorMap previous_comb;
    CUtensorMap previous_pre;
    CUtensorMap normalized;
    layout::MixArgs mix;
    layout::NormArgs norm;
};

template <int count>
void launch(const Launch& maps, void* partials, void* barriers, cudaStream_t stream) {
    kernel<count><<<sm_count, layout::kNumThreads, shared_bytes, stream>>>(
        maps.residual, maps.branch, maps.projection, maps.previous_post, maps.previous_comb,
        maps.previous_pre, maps.residual, maps.normalized, maps.mix, maps.norm, partials,
        static_cast<uint64_t*>(barriers));
    check_cuda(cudaPeekAtLastError(), "Launch wide DeepSeek mHC");
}

}

WideMhc::WideMhc(int device) : device_(device) {
    int processors = 0;
    check_cuda(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device),
               "Read Blackwell SM count");
    available_ = processors == sm_count;
    if (!available_)
        return;
    const DeviceGuard guard(device);
    check_cuda(cudaFuncSetAttribute(kernel<wide_splits>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes),
               "Set wide mHC shared memory");
    check_cuda(cudaFuncSetAttribute(kernel<short_splits>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes),
               "Set wide split mHC shared memory");
}

bool WideMhc::available() const noexcept {
    return available_;
}

void WideMhc::reserve(cudaStream_t stream) {
    if (barriers_.data() != nullptr)
        return;
    constexpr auto barrier_bytes =
        size_t{layout::kNumSplitBarriers} * layout::kNumMaxMBlocks * layout::kSplitBarrierLineBytes;
    constexpr auto blocks = layout::Workspace<>::get_num_m_blocks(tile_rows);
    constexpr auto partial_bytes =
        std::max(layout::Workspace<>::get_num_scratch_bytes(blocks, wide_splits),
                 layout::Workspace<>::get_num_scratch_bytes(sm_count / short_splits, short_splits));
    partials_.reserve(device_, partial_bytes);
    coefficients_.reserve(device_, size_t{tile_rows} * coefficients * sizeof(float));
    barriers_.reserve(device_, barrier_bytes);
    check_cuda(cudaMemsetAsync(barriers_.data(), 0, barrier_bytes, stream),
               "Initialize wide mHC barriers");
}

size_t WideMhc::device_bytes() const noexcept {
    return partials_.size() + barriers_.size() + coefficients_.size();
}

void WideMhc::forward(const MhcWeights& weights, DeviceBuffer& residual,
                      const ShiftedMhcBatch& batch) {
    const auto split_count = splits(batch.rows);
    for (int first = 0; first < batch.rows; first += tile_rows) {
        const int rows = std::min(tile_rows, batch.rows - first);
        const auto hidden_offset = static_cast<size_t>(first) * hidden_bytes;
        const auto coefficient_offset = static_cast<size_t>(first) * coefficients;
        const ShiftedMhcBatch tile{
            static_cast<const uint8_t*>(batch.output) + hidden_offset,
            batch.previous + coefficient_offset,
            batch.current + coefficient_offset,
            static_cast<uint8_t*>(batch.input) + hidden_offset,
            rows,
            batch.stream,
        };
        forward_tile(weights, static_cast<uint8_t*>(residual.data()) + (channels * hidden_offset),
                     tile, split_count);
    }
}

void WideMhc::forward_tile(const MhcWeights& weights, void* residual, const ShiftedMhcBatch& batch,
                           int split_count) {
    const int rows = batch.rows;
    const auto plane_size = static_cast<size_t>(rows) * channels;
    auto* pre = static_cast<float*>(coefficients_.data());
    float* post = pre + plane_size;
    float* comb = post + plane_size;
    const Launch maps{
        residual_map(residual, rows),
        hidden_map(batch.output, rows),
        weight_map(weights.projection),
        coefficient_map(batch.previous + channels, rows, channels, CU_TENSOR_MAP_SWIZZLE_NONE),
        coefficient_map(batch.previous + combination_offset, rows, channels * channels,
                        CU_TENSOR_MAP_SWIZZLE_64B),
        coefficient_map(batch.previous, rows, channels, CU_TENSOR_MAP_SWIZZLE_NONE),
        hidden_map(batch.input, rows),
        {weights.scale, weights.base, pre, post, comb, 1e-20F, 1e-6F, 2.0F, 1e-6F, 20},
        {
            static_cast<unsigned>(rows),
            static_cast<const nv_bfloat16*>(weights.norm),
            static_cast<const nv_bfloat16*>(residual),
            1e-20F,
            1.0F,
            static_cast<nv_bfloat16*>(batch.input),
            nullptr,
            nullptr,
            0,
            0,
            nullptr,
            0,
        },
    };
    if (split_count == short_splits) {
        launch<short_splits>(maps, partials_.data(), barriers_.data(), batch.stream);
    } else {
        launch<wide_splits>(maps, partials_.data(), barriers_.data(), batch.stream);
    }
    constexpr int threads = 256;
    pack_coefficients<<<((rows * coefficients) + threads - 1) / threads, threads, 0,
                        batch.stream>>>(pre, batch.current, static_cast<size_t>(rows));
    check_cuda(cudaPeekAtLastError(), "Store wide DeepSeek mHC coefficients");
}

}
