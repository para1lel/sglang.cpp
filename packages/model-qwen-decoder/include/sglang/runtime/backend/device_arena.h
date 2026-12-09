#pragma once

#include "sglang/abi/gpu_runtime.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

struct SglangCacheMemoryV1;
struct SglangCacheLoanMemoryV1;

namespace sglang::decoder {

inline constexpr double default_gpu_memory_utilization = 0.92;

class DeviceArena {
  public:
    static std::shared_ptr<DeviceArena> start(const SglangCapabilityV1& gpu, int dev, double util);
    static std::shared_ptr<DeviceArena> current(int dev);
    static bool active(int dev);
    static bool checkpoint_loan_memory(std::span<const std::shared_ptr<DeviceArena>> arenas,
                                       SglangCacheLoanMemoryV1& mem);
    ~DeviceArena();
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    DeviceArena(DeviceArena&&) = delete;
    DeviceArena& operator=(DeviceArena&&) = delete;
    std::size_t startup_remaining_bytes() const;
    bool committed() const;
    void commit(std::size_t n = 0);
    void enable_peer_access(int r);
    bool allows_peer_access(int r) const;
    void* allocate(std::size_t n);
    void* allocate_cache(std::size_t n);
    void release(void* p) noexcept;
    cudaError_t release_after(void* p, cudaStream_t s) noexcept;
    void quarantine() noexcept;
    void reclaim();
    std::size_t capacity() const;
    std::size_t budget_bytes() const;
    std::size_t available_bytes();
    std::size_t cache_capacity() const;
    std::size_t cache_available_bytes();
    SglangCacheMemoryV1 cache_memory() const;
    std::uint64_t identity() const;

  private:
    DeviceArena(const SglangCapabilityV1& gpu, const SglangGpuArenaV2& api, int dev,
                SglangGpuArenaHandleV2* o);
    SglangCapabilityV1 gpu_;
    const SglangGpuArenaV2& api_;
    int device_;
    std::shared_ptr<SglangGpuArenaHandleV2> owner_;
};

}
