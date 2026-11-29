#pragma once

#include "sglang/parallel/detail/mnnvl_ar.h"
#include "sglang/execution/cuda_api.h"

#include <cuda.h>
#include <vector_types.h>

namespace sglang::decoder::parallel {

inline constexpr int kRanks = 2;
inline constexpr int kTokenDim = 5120;
inline constexpr std::uint64_t kOneshotMaxBytes = 1024ULL * 1024;
inline constexpr int kTwoshotRows = 80;
inline constexpr std::size_t kElementSize = sizeof(__nv_bfloat16);
inline constexpr std::uint32_t kSignalPad = 2048;
inline constexpr int kNumLamportBuffers = 3;
inline constexpr std::uint32_t kBufferAlignment = 2 * 16;
inline constexpr std::size_t kTwoshotCount = std::size_t{kTwoshotRows} * kTokenDim;
inline constexpr std::size_t kTwoshotBufferBytes = 2 * kTwoshotCount * kElementSize;

struct alignas(16) LamportState {
    uint4 layout;
    uint2 dirty_bytes;
    std::uint32_t arrivals;
};

static_assert(kSignalPad >= kBufferAlignment + sizeof(LamportState));
static_assert(kBufferAlignment % alignof(LamportState) == 0);

struct MnnvlAllReduce::State {
    std::vector<int> devices;
    bool failed = false;
    const SglangCudaArenaApiV1* arena_api = nullptr;
    SglangCudaArenaV1* arenas[kRanks]{};
    bool charged[kRanks]{};
    bool twoshot_supported = false;
    bool reduce_norm_supported = true;
    bool reduce_norm_m40_supported = true;
    bool reduce_norm_m80_supported = true;
    std::uint64_t* wide_rejected = nullptr;
    std::uint64_t* wide_device_word = nullptr;
    std::uint64_t wide_epoch = 0;

    CUmemGenericAllocationHandle physical[kRanks]{};
    CUmemGenericAllocationHandle multicast{};
    CUdeviceptr uc_base = 0;
    CUdeviceptr uc_ptrs[kRanks]{};
    CUdeviceptr mc_va = 0;
    std::uint64_t allocation_size = 0;
    std::uint32_t buffer_size_bytes = 0;
    std::uint64_t max_elements = 0;

    LamportState* flags[kRanks]{};
    int multiprocessors[kRanks]{};

    bool created_physical[kRanks]{};
    bool created_multicast = false;
    bool bound_multicast[kRanks]{};
    bool reserved_uc = false;
    bool mapped_uc[kRanks]{};
    bool reserved_mc = false;
    bool mapped_mc = false;
    bool initialization_pending = false;

    bool map_wide_submission();
    void reserve_arenas(const SglangCapabilityV1& execution, const std::size_t* workspace_limits);
    void release();
};

std::uint64_t round_up(std::uint64_t value, std::uint64_t alignment);

}
