#pragma once

#include "sglang/execution/cuda_api.h"
#include "sglang/parallel/api.h"
#include "sglang/parallel/dep_api.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace sglang::decoder::parallel {
inline constexpr int kRanks = SGLANG_PARALLEL_MAX_RANKS;
inline constexpr std::size_t kTokenDim = 5120, kOneshotMaxBytes = 1024ULL * 1024, kTwoshotRows = 80;
inline constexpr std::size_t kElementSize = sizeof(__nv_bfloat16), kSignalPad = 2048;
inline constexpr std::size_t kNumLamportBuffers = 3, kBufferAlignment = 32;
inline constexpr std::size_t kTwoshotCount = kTwoshotRows * kTokenDim;
inline constexpr std::size_t kTwoshotBufferBytes = 2 * kTwoshotCount * kElementSize;

struct alignas(16) LamportState {
    uint4 layout;
    uint2 dirty_bytes;
    std::uint32_t arrivals;
};
static_assert(sizeof(LamportState) == 32);

struct CudaError : std::runtime_error {
    int status;
    CudaError(cudaError_t s, const char* op);
};
void check(cudaError_t s, const char* op);
void check_nccl(ncclResult_t s, const char* op);
void select_device(int dev, const char* op);
std::size_t round_up(std::size_t v, std::size_t a);
std::vector<int> validate_devices(const int* devs, std::size_t n, const char* label);
void destroy_comms(const int* devs, ncclComm_t* comms, std::size_t n, bool abort_comm,
                   bool sync_before) noexcept;

struct CallerDevice {
    CallerDevice() noexcept;
    ~CallerDevice() noexcept;
    CallerDevice(const CallerDevice&) = delete;
    CallerDevice& operator=(const CallerDevice&) = delete;
    CallerDevice(CallerDevice&&) = delete;
    CallerDevice& operator=(CallerDevice&&) = delete;
    int dev_ = -1;
};
struct MnnvlAllReduce {
    explicit MnnvlAllReduce(const std::vector<int>& devs);
    ~MnnvlAllReduce();
    MnnvlAllReduce(const MnnvlAllReduce&) = delete;
    MnnvlAllReduce& operator=(const MnnvlAllReduce&) = delete;
    MnnvlAllReduce(MnnvlAllReduce&&) = delete;
    MnnvlAllReduce& operator=(MnnvlAllReduce&&) = delete;
    bool initialize(const SglangCapabilityV1& ex, const std::size_t* lims);
    void release();
    void init_lamport();
    bool supports_twoshot(std::size_t elements) const noexcept;
    void allreduce_bf16(void* const bufs[], const cudaStream_t ss[], std::size_t n, bool two_shot);
    bool try_rms_quantize(void* const bufs[], const cudaStream_t ss[],
                          const SglangParallelRmsRowV1* const rows[], const void* const gains[],
                          int rc);

    std::vector<int> devices;
    int multiprocessors[kRanks]{};
    const SglangCudaArenaApiV1* arena_api = nullptr;
    SglangCudaArenaV1* arenas[kRanks]{};
    CUmemGenericAllocationHandle physical[kRanks]{}, multicast{};
    CUdeviceptr uc_base{}, uc_ptrs[kRanks]{}, mc_va{};
    LamportState* flags[kRanks]{};
    std::uint64_t allocation_size = 0, max_elements = 0, wide_epoch = 0;
    std::uint64_t *wide_rejected = nullptr, *wide_device_word = nullptr;
    std::uint32_t buffer_size_bytes = 0;
    unsigned own_mask = 0, bound_mask = 0, uc_mask = 0, charge_mask = 0;
    bool twoshot_supported = false, failed = false, rn_ok[3]{true, true, true};
};
}

struct SglangDepGroupV1 {
    SglangDepGroupV1(const int* devs, std::size_t n);
    ~SglangDepGroupV1();
    SglangDepGroupV1(const SglangDepGroupV1&) = delete;
    SglangDepGroupV1& operator=(const SglangDepGroupV1&) = delete;
    SglangDepGroupV1(SglangDepGroupV1&&) = delete;
    SglangDepGroupV1& operator=(SglangDepGroupV1&&) = delete;
    void exchange(const SglangDepRankExchangeV1* ranks);
    void quiesce();
    void close() noexcept;

    std::mutex mutex;
    bool retiring = false, failed = false;
    std::array<int, SGLANG_DEP_RANKS> devices{};
    std::array<ncclComm_t, SGLANG_DEP_RANKS> comms{};
};
