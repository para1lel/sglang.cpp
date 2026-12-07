#include "sglang/ops/sm100_host.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/decode_proj_sm100.cuh"
#include "sglang/text/target_fp8.h"

#include <algorithm>
#include <functional>
#include <mutex>
#include <vector>

#include <cuda_runtime.h>

struct SglangOpsSm100TensorEncoderV1 {
    void* entry = nullptr;
    cudaError_t status = cudaSuccess;
};

namespace sglang {

namespace sm100_host {
namespace {

constexpr int max_devices = 64;

struct DeviceState {
    std::once_flag once;
    cudaError_t status = cudaSuccess;
    bool supported = false;
    DeviceInfo info{};
};

void populate_device(int device, DeviceState& state) {
    int major = 0;
    int minor = 0;
    state.info.device = device;
    state.status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (state.status == cudaSuccess) {
        state.status = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    }
    if (state.status == cudaSuccess) {
        state.status =
            cudaDeviceGetAttribute(&state.info.sm_count, cudaDevAttrMultiProcessorCount, device);
    }
    if (state.status == cudaSuccess) {
        state.status = cudaDeviceGetAttribute(&state.info.max_smem_optin,
                                              cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    }
    state.supported = state.status == cudaSuccess && major == 10 && minor == 0;
}
}

const static SglangOpsSm100TensorEncoderV1& cached_encoder() {
    static const auto encoder = [] {
        SglangOpsSm100TensorEncoderV1 result;
        const auto previous = cudaPeekAtLastError();
        result.status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &result.entry,
                                                         12000, cudaEnableDefault, nullptr);
        if (previous == cudaSuccess && result.status == cudaErrorNotSupported &&
            cudaPeekAtLastError() == result.status) {
            (void)cudaGetLastError();
        }
        return result;
    }();
    return encoder;
}

cudaError_t stream_device(cudaStream_t stream, int& device) {
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) {
        return status;
    }
    int bound = 0;
    status = cudaStreamGetDevice(stream, &bound);
    if (status != cudaSuccess) {
        return status;
    }
    return bound == device ? cudaSuccess : cudaErrorInvalidResourceHandle;
}

std::optional<cudaError_t> query_device(int device, DeviceInfo& info) {
    static DeviceState states[max_devices];
    if (device < 0 || device >= max_devices) {
        return std::nullopt;
    }
    auto& state = states[device];
    std::call_once(state.once, populate_device, device, std::ref(state));
    if (state.status != cudaSuccess) {
        return state.status;
    }
    if (!state.supported) {
        return std::nullopt;
    }
    info = state.info;
    return cudaSuccess;
}

std::optional<cudaError_t> stream_info(cudaStream_t stream, DeviceInfo& info) {
    int device = -1;
    if (const auto status = stream_device(stream, device); status != cudaSuccess) {
        return status;
    }
    return query_device(device, info);
}

std::optional<cudaError_t> tma_encoder(PFN_cuTensorMapEncodeTiled_v12000& encode) {
    const auto& encoder = cached_encoder();
    if (encoder.status == cudaErrorNotSupported ||
        (encoder.status == cudaSuccess && encoder.entry == nullptr)) {
        return std::nullopt;
    }
    if (encoder.status != cudaSuccess) {
        return encoder.status;
    }
    encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(encoder.entry);
    return cudaSuccess;
}

cudaError_t configure_dynamic_smem(const void* kernel, int shared_bytes) {
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
}

std::optional<cudaError_t> configure_dynamic_smem(const void* kernel, int shared_bytes,
                                                  int max_smem_optin) {
    cudaFuncAttributes attributes{};
    auto status = cudaFuncGetAttributes(&attributes, kernel);
    if (status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice) {
        return std::nullopt;
    }
    if (status != cudaSuccess) {
        return status;
    }
    if (static_cast<std::size_t>(max_smem_optin) <
        static_cast<std::size_t>(shared_bytes) + attributes.sharedSizeBytes) {
        return std::nullopt;
    }
    status =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
    if (status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice) {
        return std::nullopt;
    }
    return status;
}

}

bool target_fp8_wide_rows(int count) {
    return count > text_target_fp8_max_rows && count <= text_target_fp8_m160_rows;
}

namespace decode_proj {

constexpr int max_devices = 64;

int bf16_columns(int rows) {
    if (rows <= bf16_small_columns)
        return bf16_small_columns;
    return rows <= 32 ? 32 : tile_cols;
}

std::optional<cudaError_t> prepare_launch(cudaStream_t stream, LaunchTarget& target) {
    sm100_host::DeviceInfo info{};
    if (const auto status = sm100_host::stream_info(stream, info);
        !status || *status != cudaSuccess) {
        return status;
    }
    PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
    if (const auto status = sm100_host::tma_encoder(encode); !status || *status != cudaSuccess) {
        return status;
    }
    target.device = info.device;
    target.sm_count = info.sm_count;
    target.encoder = &sm100_host::cached_encoder();
    return cudaSuccess;
}

bool aligned16(const void* pointer) {
    return reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0;
}

namespace {

struct PlanEntry {
    const void* kernel;
    int device;
    int row_blocks;
    int k_blocks;
    SplitPlan plan;
};

struct SplitWork {
    int row_blocks;
    int k_blocks;
    int fixed_bytes;
    int bytes_per_block;
};

int resident_ctas(const void* kernel, const LaunchTarget& target, SplitPlan plan) {
    const auto [splits, shared_bytes] = plan;
    if (splits == 1) {
        int blocks = 0;
        const auto status =
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, shared_bytes);
        return status == cudaSuccess ? blocks * target.sm_count : 0;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(splits);
    config.blockDim = dim3(threads);
    config.dynamicSmemBytes = shared_bytes;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim.x = splits;
    attribute.val.clusterDim.y = 1;
    attribute.val.clusterDim.z = 1;
    config.attrs = &attribute;
    config.numAttrs = 1;
    int clusters = 0;
    const auto status = cudaOccupancyMaxActiveClusters(&clusters, kernel, &config);
    return status == cudaSuccess ? clusters * splits : 0;
}

SplitPlan compute_plan(const void* kernel, const LaunchTarget& target, SplitWork work, int limit) {
    const auto [row_blocks, k_blocks, fixed_bytes, bytes_per_block] = work;
    SplitPlan best{0, 0};
    SplitPlan fallback{0, 0};
    int best_ctas = 0;
    for (int splits = 1; splits <= std::min(max_splits, k_blocks); ++splits) {
        const int shared_bytes = fixed_bytes + ((k_blocks + splits - 1) / splits * bytes_per_block);
        if (shared_bytes > limit) {
            continue;
        }
        if (fallback.splits == 0) {
            fallback = {splits, shared_bytes};
        }
        const int ctas = row_blocks * splits;
        if (ctas > best_ctas && ctas <= resident_ctas(kernel, target, {splits, shared_bytes})) {
            best = {splits, shared_bytes};
            best_ctas = ctas;
        }
    }
    return best.splits != 0 ? best : fallback;
}

}

cudaError_t plan_splits(const void* kernel, const LaunchTarget& target, int row_blocks,
                        int k_blocks, int fixed_bytes, int bytes_per_block, SplitPlan& plan) {
    static std::mutex plan_mutex;
    static std::vector<PlanEntry> plan_cache;
    std::scoped_lock lock(plan_mutex);
    for (const auto& entry : plan_cache) {
        if (entry.kernel == kernel && entry.device == target.device &&
            entry.row_blocks == row_blocks && entry.k_blocks == k_blocks) {
            plan = entry.plan;
            return cudaSuccess;
        }
    }
    int limit = 0;
    const auto status = configure(kernel, target.device, limit);
    if (status != cudaSuccess) {
        return status;
    }
    plan =
        compute_plan(kernel, target, {row_blocks, k_blocks, fixed_bytes, bytes_per_block}, limit);
    plan_cache.push_back({kernel, target.device, row_blocks, k_blocks, plan});
    return cudaSuccess;
}

std::optional<cudaError_t> prepare_gate_cluster(const void* kernel, const LaunchTarget& target,
                                                GateClusterWork work) {
    const auto [clusters, shared_bytes] = work;
    static std::mutex mutex;
    struct Residency {
        const void* kernel;
        int shared_bytes;
        int active_ctas;
    };
    static Residency resident[max_devices]{};
    if (static_cast<unsigned>(target.device) >= max_devices)
        return cudaErrorInvalidDevice;
    std::scoped_lock lock(mutex);
    auto& entry = resident[target.device];
    if (entry.kernel != kernel || entry.shared_bytes != shared_bytes) {
        int cluster_launch = 0;
        auto status =
            cudaDeviceGetAttribute(&cluster_launch, cudaDevAttrClusterLaunch, target.device);
        if (status != cudaSuccess)
            return status;
        if (cluster_launch == 0) {
            entry = {kernel, shared_bytes, -1};
            return std::nullopt;
        }
        int limit = 0;
        status = configure(kernel, target.device, limit);
        if (status != cudaSuccess)
            return status;
        const int active_ctas =
            shared_bytes <= limit ? resident_ctas(kernel, target, {2, shared_bytes}) : 0;
        entry = {kernel, shared_bytes, active_ctas};
    }
    if (entry.active_ctas < 2 * clusters)
        return std::nullopt;
    return cudaSuccess;
}

CUresult encode_map(const LaunchTarget& target, CUtensorMap& map, const void* data,
                    CUtensorMapDataType type, int element_bytes, int rows, int width,
                    int box_rows) {
    return encode_tiled_map(target, map, data, {type, element_bytes, rows, width, box_rows},
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
}

CUresult encode_tiled_map(const LaunchTarget& target, CUtensorMap& map, const void* data,
                          TiledMapShape shape, CUtensorMapL2promotion promotion) {
    const auto encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(target.encoder->entry);
    return encode_tiled_map(encode, map, data, shape, promotion);
}

CUresult encode_tiled_map(PFN_cuTensorMapEncodeTiled_v12000 encode, CUtensorMap& map,
                          const void* data, TiledMapShape shape, CUtensorMapL2promotion promotion) {
    const cuuint64_t dimensions[] = {
        static_cast<cuuint64_t>(shape.width),
        static_cast<cuuint64_t>(shape.rows),
    };
    const cuuint64_t stride[] = {static_cast<cuuint64_t>(shape.width) * shape.element_bytes};
    const cuuint32_t box[] = {
        static_cast<cuuint32_t>(128 / shape.element_bytes),
        static_cast<cuuint32_t>(shape.box_rows),
    };
    const cuuint32_t element_stride[] = {1, 1};
    const auto address = reinterpret_cast<CUdeviceptr>(data);
    return encode(&map, shape.type, 2, reinterpret_cast<void*>(address), dimensions, stride, box,
                  element_stride, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                  promotion, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

cudaError_t launch_split(const void* kernel, dim3 grid, int shared_bytes, void** args,
                         cudaStream_t stream, unsigned cluster) {
    return launch_split(kernel, grid, shared_bytes, args, stream, cluster, dim3(threads));
}

cudaError_t launch_split(const void* kernel, dim3 grid, int shared_bytes, void** args,
                         cudaStream_t stream, unsigned cluster, dim3 block) {
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = shared_bytes;
    config.stream = stream;
    cudaLaunchAttribute attributes[2]{};
    attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[0].val.programmaticStreamSerializationAllowed = 1;
    attributes[1].id = cudaLaunchAttributeClusterDimension;
    attributes[1].val.clusterDim.x = cluster;
    attributes[1].val.clusterDim.y = 1;
    attributes[1].val.clusterDim.z = 1;
    config.attrs = attributes;
    config.numAttrs = cluster > 1 ? 2 : 1;
    return cudaLaunchKernelExC(&config, kernel, args);
}

cudaError_t configure(const void* kernel, int device, int& limit) {
    struct KernelLimit {
        const void* kernel;
        int bytes;
    };
    static std::mutex mutex;
    static std::vector<KernelLimit> limits[max_devices];
    if (static_cast<unsigned>(device) >= max_devices)
        return cudaErrorInvalidDevice;
    std::scoped_lock lock(mutex);
    auto& entries = limits[device];
    for (const auto& entry : entries) {
        if (entry.kernel == kernel) {
            limit = entry.bytes;
            return cudaSuccess;
        }
    }
    int optin = 0;
    auto status = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    cudaFuncAttributes attributes{};
    if (status == cudaSuccess) {
        status = cudaFuncGetAttributes(&attributes, kernel);
    }
    limit = optin - static_cast<int>(attributes.sharedSizeBytes);
    if (status == cudaSuccess) {
        status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    }
    if (status == cudaSuccess) {
        entries.push_back({kernel, limit});
    }
    return status;
}
}
}
