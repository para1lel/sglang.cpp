#include "sglang/model_deepseek_v41/detail/shifted_mhc.h"
#include "sglang/model_deepseek_v41/detail/shifted_mhc_images.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace sglang::deepseek_v41 {
namespace {

constexpr int cluster_size = 16;
constexpr int clusters_per_wave = 14;
constexpr int kernel_threads = 320;
constexpr int layout_threads = 128;
constexpr int channel_slice = hidden_width / cluster_size;
constexpr int fragment_steps = hc_streams * channel_slice / 16;
constexpr int fragment_tiles = 3;
constexpr int warp_lanes = 32;
constexpr size_t words_per_tile = size_t{4} * warp_lanes;
constexpr size_t words_per_step = words_per_tile * fragment_tiles;
constexpr size_t words_per_slice = words_per_step * fragment_steps;
constexpr size_t fragment_words = words_per_slice * cluster_size;
constexpr size_t coefficient_vectors = hc_coefficients / 4;
constexpr size_t coefficients_bytes =
    size_t{shifted_mhc_max_rows} * hc_coefficients * sizeof(float);

void check_driver(CUresult result, const char* operation) {
    if (result != CUDA_SUCCESS) {
        const char* error = nullptr;
        cuGetErrorName(result, &error);
        throw std::runtime_error(std::string(operation) + ": " +
                                 (error != nullptr ? error : "CUDA error"));
    }
}

__device__ uint16_t round_bf16(float value) {
    const auto bits = __float_as_uint(value);
    return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

__device__ uint16_t fragment_value(float value, bool low) {
    const auto bits = (__float_as_uint(value) + 0x1000U) & 0xffffe000U;
    const float rounded = __uint_as_float(bits);
    const auto high = round_bf16(rounded);
    const auto high_bits = static_cast<uint32_t>(high) << 16U;
    return low ? round_bf16(rounded - __uint_as_float(high_bits)) : high;
}

__global__ void pack_fragments(const float* projection, uint32_t* fragments) {
    const size_t index = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (index >= fragment_words)
        return;
    const int word = static_cast<int>(index % 4);
    const int lane = static_cast<int>((index / 4) % warp_lanes);
    const int tile = static_cast<int>((index / words_per_tile) % fragment_tiles);
    const int step = static_cast<int>((index / words_per_step) % fragment_steps);
    const int slice = static_cast<int>(index / words_per_slice);
    const int row = (16 * tile) + (8 * (word % 2)) + (lane / 4);
    const int column = (((step % 8) / 2) * hidden_width) + (slice * channel_slice) +
                       ((step / 8) * 32) + ((lane % 4) * 8) + ((step % 2) * 4) + ((word / 2) * 2);
    const auto offset =
        (static_cast<size_t>(row % hc_coefficients) * hc_streams * hidden_width) + column;
    const bool low = row >= hc_coefficients;
    const auto first = fragment_value(projection[offset], low);
    const auto second = static_cast<uint32_t>(fragment_value(projection[offset + 1], low));
    fragments[index] = (second << 16U) | first;
}

template <bool to_planes>
__global__ void rearrange_coefficients(const float4* source, float4* result, size_t rows) {
    const size_t index = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (index >= rows * coefficient_vectors)
        return;
    const size_t row = index / coefficient_vectors;
    const size_t part = index % coefficient_vectors;
    const size_t plane = part < 2 ? (part * rows) + row : (2 * rows) + (row * 4) + (part - 2);
    if constexpr (to_planes)
        result[plane] = source[index];
    else
        result[index] = source[plane];
}

struct DynamicTensor {
    const void* pointer;
    int rows;
};

struct CoefficientPlanes {
    const void* pre;
    const void* post;
    const void* comb;
};

CoefficientPlanes coefficient_planes(const DeviceBuffer& storage, int rows) {
    const auto* base = static_cast<const float*>(storage.data());
    const size_t plane = static_cast<size_t>(rows) * hc_streams;
    return {base, base + plane, base + (2 * plane)};
}

struct BoundaryLaunch {
    CUfunction kernel;
    int tile;
    unsigned int shared_bytes;
};

void launch_boundary(const BoundaryLaunch& launch, const MhcWeights& weights,
                     const DeviceBuffer& fragments, const DeviceBuffer& residual,
                     const ShiftedMhcBatch& batch, const std::array<DeviceBuffer*, 3>& scratch) {
    const auto previous = coefficient_planes(*scratch[1], batch.rows);
    const auto current = coefficient_planes(*scratch[2], batch.rows);
    const int rows = batch.rows;
    std::array<DynamicTensor, 14> tensors{
        {
            {batch.output, rows},
            {residual.data(), rows},
            {previous.post, rows},
            {previous.comb, rows},
            {previous.pre, rows},
            {fragments.data(), 0},
            {weights.scale, 0},
            {weights.base, 0},
            {weights.norm, 0},
            {scratch[0]->data(), rows},
            {batch.input, rows},
            {current.pre, rows},
            {current.post, rows},
            {current.comb, rows},
        },
    };
    std::array scalars{rms_epsilon, 1e-6F, 1e-6F, 2.0F, rms_epsilon};
    std::array<void*, tensors.size() + scalars.size()> arguments{};
    for (size_t i = 0; i < tensors.size(); ++i)
        arguments[i] = &tensors[i];
    for (size_t i = 0; i < scalars.size(); ++i)
        arguments[tensors.size() + i] = &scalars[i];
    std::array<CUlaunchAttribute, 2> attributes{};
    attributes[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attributes[0].value.clusterDim = {cluster_size, 1, 1};
    attributes[1].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attributes[1].value.programmaticStreamSerializationAllowed = 1;
    CUlaunchConfig config{};
    config.gridDimX = ((rows + launch.tile - 1) / launch.tile) * cluster_size;
    config.gridDimY = config.gridDimZ = config.blockDimY = config.blockDimZ = 1;
    config.blockDimX = kernel_threads;
    config.sharedMemBytes = launch.shared_bytes;
    config.hStream = batch.stream;
    config.attrs = attributes.data();
    config.numAttrs = attributes.size();
    check_driver(cuLaunchKernelEx(&config, launch.kernel, arguments.data(), nullptr),
                 "Launch shifted DeepSeek mHC");
}

}

ShiftedMhc::ShiftedMhc(int device) : device_(device) {
    const DeviceGuard guard(device_);
    try {
        for (size_t i = 0; i < modules_.size(); ++i) {
            const auto& image = shifted_mhc_image(i);
            check_driver(cuModuleLoadData(&modules_[i], image.bytes), "Load shifted DeepSeek mHC");
            check_driver(cuModuleEnumerateFunctions(&functions_[i], 1, modules_[i]),
                         "Find shifted DeepSeek mHC kernel");
            check_driver(cuFuncSetAttribute(functions_[i],
                                            CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
                         "Set shifted DeepSeek mHC cluster limit");
            check_driver(cuFuncSetAttribute(functions_[i],
                                            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                            static_cast<int>(image.shared_bytes)),
                         "Set shifted DeepSeek mHC shared memory");
            check_driver(cuFuncSetAttribute(functions_[i],
                                            CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                                            100),
                         "Set shifted DeepSeek mHC shared memory carveout");
        }
    } catch (...) {
        unload();
        throw;
    }
}

ShiftedMhc::~ShiftedMhc() {
    const DeviceGuard guard(device_);
    unload();
}

void ShiftedMhc::unload() noexcept {
    for (auto* const module : modules_) {
        if (module != nullptr)
            static_cast<void>(cuModuleUnload(module));
    }
}

void ShiftedMhc::reserve_residual(DeviceBuffer& residual, size_t bytes) {
    if (residual.size() < bytes && residual_.size() >= bytes)
        std::swap(residual, residual_);
    residual.reserve(device_, bytes);
}

DeviceBuffer ShiftedMhc::pack(const MhcWeights& weights, cudaStream_t stream) const {
    DeviceBuffer fragments(device_, fragment_words * sizeof(uint32_t));
    constexpr auto blocks = (fragment_words + layout_threads - 1) / layout_threads;
    pack_fragments<<<blocks, layout_threads, 0, stream>>>(weights.projection,
                                                          static_cast<uint32_t*>(fragments.data()));
    check_cuda(cudaGetLastError(), "Pack shifted DeepSeek mHC weight");
    return fragments;
}

void ShiftedMhc::forward(const MhcWeights& weights, const DeviceBuffer& fragments,
                         DeviceBuffer& residual, const ShiftedMhcBatch& batch) {
    const int tile = (batch.rows + clusters_per_wave - 1) / clusters_per_wave;
    residual_.reserve(device_, static_cast<size_t>(batch.rows) * hc_streams * hidden_width * 2);
    previous_.reserve(device_, coefficients_bytes);
    current_.reserve(device_, coefficients_bytes);
    const auto rows = static_cast<size_t>(batch.rows);
    const auto blocks = ((rows * coefficient_vectors) + layout_threads - 1) / layout_threads;
    rearrange_coefficients<true><<<blocks, layout_threads, 0, batch.stream>>>(
        reinterpret_cast<const float4*>(batch.previous), static_cast<float4*>(previous_.data()),
        rows);
    check_cuda(cudaGetLastError(), "Arrange previous DeepSeek mHC coefficients");
    const auto index = static_cast<size_t>(tile - 1);
    launch_boundary({functions_[index], tile, shifted_mhc_image(index).shared_bytes}, weights,
                    fragments, residual, batch, {&residual_, &previous_, &current_});
    rearrange_coefficients<false><<<blocks, layout_threads, 0, batch.stream>>>(
        static_cast<const float4*>(current_.data()), reinterpret_cast<float4*>(batch.current),
        rows);
    check_cuda(cudaGetLastError(), "Arrange current DeepSeek mHC coefficients");
    std::swap(residual_, residual);
}

size_t ShiftedMhc::device_bytes() const noexcept {
    return residual_.size() + previous_.size() + current_.size();
}

}
