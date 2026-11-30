#pragma once

#include "sglang/execution/cuda_api.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <span>

namespace sglang::decoder {

inline constexpr double default_gpu_memory_utilization = 0.88;

using ArenaAddress = SglangCudaArenaAddressV1;

class DeviceArena {
  public:
    static std::shared_ptr<DeviceArena> start(int device, double utilization);
    static std::shared_ptr<DeviceArena> current(int device);
    static bool active(int device);
    static bool checkpoint_loan_memory(std::span<const std::shared_ptr<DeviceArena>> arenas,
                                       SglangCacheLoanMemoryV1& memory);

    ~DeviceArena();
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    DeviceArena(DeviceArena&&) = delete;
    DeviceArena& operator=(DeviceArena&&) = delete;

    void charge_startup_bytes(std::size_t bytes);
    void refund_startup_bytes(std::size_t bytes) noexcept;
    std::size_t startup_remaining_bytes() const;
    bool committed() const;
    void commit(std::size_t cache_bytes = 0);
    void enable_peer_access(int reader);
    bool allows_peer_access(int reader) const;
    void* allocate(std::size_t bytes);
    void* allocate_cache(std::size_t bytes);
    void release(void* pointer) noexcept;
    cudaError_t release_after(void* pointer, cudaStream_t stream) noexcept;
    void quarantine() noexcept;
    void reclaim();

    std::size_t capacity() const;
    std::size_t budget_bytes() const;
    std::size_t available_bytes();
    std::size_t cache_capacity() const;
    std::size_t cache_available_bytes();
    ArenaAddress export_address(const void* pointer, std::size_t bytes = 1) const;
    SglangCacheMemoryV1 cache_memory() const;
    uint64_t identity() const;
    bool loan_stats(SglangCudaArenaLoanStatsV1& stats);

  private:
    DeviceArena(const SglangCudaArenaApiV1& api, SglangCudaArenaV1* owner);
    const SglangCudaArenaApiV1& api_;
    SglangCudaArenaV1* owner_;
};

}
