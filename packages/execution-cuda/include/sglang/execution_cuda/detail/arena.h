#pragma once

#include "sglang/execution/cuda_api.h"

#include <cuda_runtime_api.h>

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace sglang::execution {

class Arena;

struct ArenaRegistry {
    std::mutex mutex;
    std::map<int, std::weak_ptr<Arena>> devices;
    std::atomic<cudaError_t> cleanup_error{cudaSuccess};
};

struct ArenaError : std::runtime_error {
    ArenaError(cudaError_t status, const char* operation);
    cudaError_t status;
};

void check(cudaError_t status, const char* operation);
const SglangCudaArenaApiV1& arena_api() noexcept;
ArenaRegistry& arena_registry(void* context) noexcept;
cudaError_t track_device(void* context, int device) noexcept;

class Arena {
  public:
    static std::shared_ptr<Arena> start(ArenaRegistry& entries, int device, double utilization);
    static std::shared_ptr<Arena> current(ArenaRegistry& entries, int device);
    static bool active(ArenaRegistry& entries, int device);

    ~Arena();
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    Arena(Arena&&) = delete;
    Arena& operator=(Arena&&) = delete;

    void charge_startup_bytes(std::size_t bytes);
    void refund_startup_bytes(std::size_t bytes) noexcept;
    std::size_t startup_remaining_bytes() const;
    bool committed() const;
    void commit(std::size_t cache_bytes);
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
    SglangCudaArenaAddressV1 export_address(const void* pointer, std::size_t bytes) const;
    int device() const noexcept;
    void report_cleanup_error(cudaError_t status) const noexcept;

  private:
    struct State;
    explicit Arena(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}