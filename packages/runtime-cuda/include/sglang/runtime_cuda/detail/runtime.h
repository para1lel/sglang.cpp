#pragma once

#include "sglang/abi/gpu_runtime.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

struct SglangGpuCommGroupV2;

namespace sglang::runtime_cuda {

inline constexpr int kTp2Ranks = 2;
inline constexpr int kMaxTpRanks = SGLANG_GPU_TP_MAX_RANKS;
inline constexpr int kDepRanks = SGLANG_GPU_DEP_MAX_RANKS;
inline constexpr int kInvalidArgument = -2;
inline constexpr int kRuntimeError = -1;
inline constexpr std::size_t kTokenDim = 5120;
inline constexpr std::size_t kRnMaxRows = 80;
inline constexpr std::size_t kTp2OneshotRows = 144;
inline constexpr std::size_t kTp2TwoshotRows = 384;
inline constexpr std::size_t kTp2TwoshotMaxRows = 8192;
inline constexpr std::size_t kTp4OneshotRows = 64;
inline constexpr std::size_t kTp4TwoshotRows = 384;
inline constexpr std::size_t kElementSize = sizeof(__nv_bfloat16);
inline constexpr std::size_t kSignalPad = 2048;
inline constexpr std::size_t kNumLamportBuffers = 3;
inline constexpr std::size_t kBufferAlignment = 32;
inline constexpr std::size_t kRnMaxBufferBytes = 2 * kRnMaxRows * kTokenDim * kElementSize;
inline constexpr std::size_t kTp2WorkspaceMinBytes = 12ULL * 1024 * 1024;
inline constexpr std::size_t kTp2OneshotBufferBytes = kTp2OneshotRows * kTokenDim * kElementSize;
inline constexpr std::size_t kTp2TwoshotBufferBytes = kTp2TwoshotRows * kTokenDim * kElementSize;
inline constexpr std::size_t kTp4WorkspaceMinBytes = 24ULL * 1024 * 1024;
inline constexpr std::size_t kTp4OneshotBufferBytes =
    kTp4OneshotRows * kMaxTpRanks * kTokenDim * kElementSize;
inline constexpr std::size_t kTp4TwoshotBufferBytes =
    2 * kTp4TwoshotRows * kTokenDim * kElementSize;

struct alignas(16) LamportState {
    uint4 layout;
    uint2 dirty_bytes;
    std::uint32_t arrivals;
};
static_assert(sizeof(LamportState) == 32);

struct RankCounters {
    std::uint64_t ar_calls_total = 0;
    std::uint64_t ar_mnnvl_oneshot_total = 0;
    std::uint64_t ar_mnnvl_twoshot_total = 0;
    std::uint64_t ar_nccl_total = 0;
    std::uint64_t ar_fallback_disabled_total = 0;
    std::uint64_t ar_fallback_setup_unavailable_total = 0;
    std::uint64_t ar_fallback_oversize_total = 0;
    std::uint64_t ar_fallback_capture_mismatch_total = 0;
    std::uint64_t ar_fallback_unaligned_total = 0;
    std::uint64_t ar_fallback_after_error_total = 0;
    std::uint64_t ar_vendor_failed_total = 0;
    std::uint64_t ar_bytes_payload_total = 0;
    std::uint64_t ar_bytes_aggregated_total = 0;
};

struct CudaError : std::runtime_error {
    int status;
    CudaError(cudaError_t s, const char* op);
};

void check_cuda(cudaError_t s, const char* op);
void check_nccl(ncclResult_t s, const char* op);
void select_device(int dev, const char* op);
std::size_t round_up(std::size_t v, std::size_t a);
std::vector<int> validate_devices(const int* devs, std::size_t n, const char* label);
void destroy_comms(const int* devs, ncclComm_t* comms, std::size_t n, bool abort_comm,
                   bool sync_before) noexcept;
void dep_exchange_comms(const int* devs, const ncclComm_t* comms, std::size_t group_ranks,
                        bool& failed, const SglangGpuDepRankExchangeV2* ranks,
                        std::size_t rank_count);

struct CallerDevice {
    CallerDevice() noexcept;
    ~CallerDevice() noexcept;
    CallerDevice(const CallerDevice&) = delete;
    CallerDevice& operator=(const CallerDevice&) = delete;
    CallerDevice(CallerDevice&&) = delete;
    CallerDevice& operator=(CallerDevice&&) = delete;
    int dev_ = -1;
};

struct ArenaState;
struct ArenaRegistry {
    std::mutex mutex;
    std::vector<int> devices;
    std::atomic_size_t isolated_owners{0};
    std::atomic<cudaError_t> cleanup_error{cudaSuccess};
    std::unordered_map<int, std::weak_ptr<ArenaState>> arenas;
};

struct RuntimeState {
    ArenaRegistry arena;
    std::mutex comm_mutex;
    bool stopping = false;
    std::atomic<bool> ready{false};
    std::vector<std::unique_ptr<SglangGpuCommGroupV2>> groups;
};

struct ArenaCharge {
    int device;
    std::size_t bytes;
};
extern constinit const SglangGpuArenaV2 kArenaV2Api;
int32_t quiesce_cuda_device(RuntimeState& rt, int32_t device) noexcept;
int32_t quiesce_tracked_devices(RuntimeState& rt, SglangErrorV1* error) noexcept;
int32_t verify_arenas_stopped(RuntimeState& rt, SglangErrorV1* error) noexcept;
bool arena_charge_if_active(RuntimeState& rt, ArenaCharge charge, SglangGpuArenaHandleV2** out,
                            SglangErrorV1* error) noexcept;
void arena_refund_and_close(SglangGpuArenaHandleV2* handle, std::size_t bytes,
                            bool refund) noexcept;

struct MnnvlAllReduce {
    explicit MnnvlAllReduce(const std::vector<int>& devs);
    ~MnnvlAllReduce();
    MnnvlAllReduce(const MnnvlAllReduce&) = delete;
    MnnvlAllReduce& operator=(const MnnvlAllReduce&) = delete;
    MnnvlAllReduce(MnnvlAllReduce&&) = delete;
    MnnvlAllReduce& operator=(MnnvlAllReduce&&) = delete;
    bool initialize(RuntimeState& rt, const std::size_t* lims);
    void release();
    void init_lamport();
    bool supports_twoshot(std::size_t elements) const noexcept;
    void allreduce_bf16(void* const bufs[], const cudaStream_t ss[], std::size_t n, bool two_shot);
    bool try_rms_quantize(void* const bufs[], const cudaStream_t ss[],
                          const SglangGpuRmsRowV2* const rows[], const void* const gains[], int rc);

    std::vector<int> devices;
    int num_ranks = 0;
    int min_mps = 0;
    int max_oneshot_blocks = 0;
    int max_twoshot_blocks = 0;
    int multiprocessors[kMaxTpRanks]{};
    SglangGpuArenaHandleV2* arenas[kMaxTpRanks]{};
    CUmemGenericAllocationHandle physical[kMaxTpRanks]{};
    CUmemGenericAllocationHandle multicast{};
    CUdeviceptr uc_base{};
    CUdeviceptr uc_ptrs[kMaxTpRanks]{};
    CUdeviceptr mc_va{};
    LamportState* flags[kMaxTpRanks]{};
    std::uint64_t allocation_size = 0;
    std::uint64_t max_elements = 0;
    std::uint64_t twoshot_max_elements = 0;
    std::uint64_t wide_epoch = 0;
    std::uint64_t* wide_rejected = nullptr;
    std::uint64_t* wide_device_word = nullptr;
    std::uint32_t buffer_size_bytes = 0;
    unsigned own_mask = 0;
    unsigned bound_mask = 0;
    unsigned uc_mask = 0;
    unsigned charge_mask = 0;
    bool twoshot_supported = false;
    bool failed = false;
    bool rn_ok[3]{true, true, true};
};

struct DepGroup {
    DepGroup(const int* devs, std::size_t n);
    ~DepGroup();
    DepGroup(const DepGroup&) = delete;
    DepGroup& operator=(const DepGroup&) = delete;
    DepGroup(DepGroup&&) = delete;
    DepGroup& operator=(DepGroup&&) = delete;
    void exchange(const SglangGpuDepRankExchangeV2* ranks, std::size_t rank_count);
    void quiesce();
    void close() noexcept;

    bool failed = false;
    std::size_t num_ranks = 0;
    std::array<int, kDepRanks> devices{};
    std::array<ncclComm_t, kDepRanks> comms{};
};

}
