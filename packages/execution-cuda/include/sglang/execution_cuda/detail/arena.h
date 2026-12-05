#pragma once

#include "sglang/execution/cuda_api.h"

#include <cuda_runtime_api.h>

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>

struct SglangCacheLoanCopyRankV1;

namespace sglang::execution {

class Arena;
struct ArenaLoanGroup;

struct ArenaRegistry {
    std::mutex mutex;
    std::map<int, std::weak_ptr<Arena>> devices;
    std::atomic<size_t> isolated_owners{0};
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
void report(cudaError_t status, const char* operation) noexcept;

class ArenaDevice {
  public:
    explicit ArenaDevice(int device) noexcept;
    ~ArenaDevice();
    ArenaDevice(const ArenaDevice&) = delete;
    ArenaDevice& operator=(const ArenaDevice&) = delete;
    ArenaDevice(ArenaDevice&&) = delete;
    ArenaDevice& operator=(ArenaDevice&&) = delete;

    cudaError_t status;

  private:
    int previous_ = 0;
    bool switched_ = false;
};

struct ArenaLoanStream {
    ArenaLoanStream() noexcept;
    ~ArenaLoanStream();
    ArenaLoanStream(const ArenaLoanStream&) = delete;
    ArenaLoanStream& operator=(const ArenaLoanStream&) = delete;
    ArenaLoanStream(ArenaLoanStream&&) = delete;
    ArenaLoanStream& operator=(ArenaLoanStream&&) = delete;

    Arena* arena = nullptr;
    cudaStream_t maintenance = nullptr;
    cudaStream_t copy = nullptr;
    bool pending = false;
};

cudaError_t copy_checkpoint_ranks(std::span<ArenaLoanStream> streams,
                                  const SglangCacheLoanCopyRankV1* copies, int32_t& complete);

class Arena {
  public:
    static std::shared_ptr<Arena> start(ArenaRegistry& entries, int device, double utilization);
    static std::shared_ptr<Arena> start_isolated(ArenaRegistry& entries, int device,
                                                 double utilization);
    static std::shared_ptr<Arena> current(ArenaRegistry& entries, int device);
    static bool active(ArenaRegistry& entries, int device);
    static bool checkpoint_loan_memory(std::span<const std::shared_ptr<Arena>> arenas,
                                       SglangCacheLoanMemoryV1& memory);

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
    void commit_workspace(std::size_t bytes);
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
    int device() const noexcept;
    void report_cleanup_error(cudaError_t status) const noexcept;

    SglangCudaArenaLoanStatsV1 loan_stats();

  private:
    friend struct ArenaLoanGroup;
    struct State;
    explicit Arena(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}