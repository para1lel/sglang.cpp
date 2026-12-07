#pragma once

#include "sglang/execution/cuda_api.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>

namespace sglang::decoder {

class DeviceArena;
void check(cudaError_t s, const char* op);
struct CudaError : std::runtime_error {
    CudaError(cudaError_t s, const char* op);
    static cudaError_t from_driver(CUresult s) noexcept;
    static bool terminal(cudaError_t e);
    cudaError_t status;
};
class CudaExecutionScope {
  public:
    explicit CudaExecutionScope(const SglangCapabilityV1& b);
    ~CudaExecutionScope();
    CudaExecutionScope(const CudaExecutionScope&) = delete;
    CudaExecutionScope& operator=(const CudaExecutionScope&) = delete;
    CudaExecutionScope(CudaExecutionScope&&) = delete;
    CudaExecutionScope& operator=(CudaExecutionScope&&) = delete;

  private:
    SglangCapabilityV1 previous_;
};
SglangCapabilityV1 current_cuda_execution() noexcept;
const SglangCudaExecutionV1& cuda_execution_api(const SglangCapabilityV1& b);
void quiesce_cuda_device(int dev);
std::size_t available_device_bytes();
void copy_cuda_async(void* dst, const void* src, std::size_t n, cudaMemcpyKind k, cudaStream_t s,
                     const char* op);
void zero_cuda_async(void* dst, std::size_t n, cudaStream_t s, const char* op);
void synchronize_cuda(cudaStream_t s, const char* op);
void reclaim_deferred_after_quiesce(std::span<const int> devs);
class DeviceScope {
  public:
    explicit DeviceScope(int dev);
    ~DeviceScope();
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
    DeviceScope(DeviceScope&&) = delete;
    DeviceScope& operator=(DeviceScope&&) = delete;
    void restore();

  private:
    int previous_{0};
    bool changed_{false};
};
class RequestBlockCache;
class Allocations {
  public:
    using Fn = std::function<void()>;
    using Pred = std::function<bool()>;
    struct PinnedReadbackOperations {
        const char* allocate;
        const char* release;
    };
    static constexpr int batch_graph_slots = 16, verification_graph_slots = 16;

    explicit Allocations(int dev, RequestBlockCache* cache = nullptr);
    ~Allocations();
    Allocations(const Allocations&) = delete;
    Allocations& operator=(const Allocations&) = delete;
    Allocations(Allocations&&) = delete;
    Allocations& operator=(Allocations&&) = delete;
    template <typename T> T* allocate(std::size_t count);
    template <typename T> T* allocate_cache(std::size_t count);
    void* allocate_elements(std::size_t count, std::size_t elem);
    std::size_t bytes() const;
    void* prepare_pinned_readback(std::size_t n, const PinnedReadbackOperations& ops);
    cudaStream_t stream() const;
    const SglangCudaGraphExecV1* graph() const;
    void capture_graph(const Fn& enqueue);
    void launch_graph(cudaStream_t s) const;
    void discard_graph();
    void free_block(void* ptr, std::size_t n);
    bool replay_batch_graph(int w, const Fn& prep, const Fn& cap, const Pred& bind, int slot = -1);
    void reset_batch_graph(int slot);
    bool replay_verification_graph(int slot, int rows, const Fn& prep, const Fn& cap,
                                   const Pred& bind);
    void reset_verification_graph(int slot);
    bool verification_graph_failed() const;
    void reclaim_deferred();
    void open_stream(std::shared_ptr<const void> owners = nullptr,
                     unsigned int flags = cudaStreamNonBlocking);
    void retain_stream_owner(std::shared_ptr<const void> owner);
    void close_stream();
    void close_stream_after_quiesce();
    void close();
    void recycle_after_completion();

  protected:
    struct StreamStorage {
        std::size_t size;
        void (*construct)(void*) noexcept;
        void (*reset)(void*) noexcept;
        void (*destroy)(void*) noexcept;
    };
    Allocations(int dev, RequestBlockCache* cache, const StreamStorage& s);
    void* stream_storage() noexcept;

  private:
    friend class RequestBlockCache;
    struct State;
    std::unique_ptr<State> state_;
    friend void reclaim_deferred_after_quiesce(std::span<const int> devs);
};
class RequestBlockCache {
  public:
    explicit RequestBlockCache(int dev, bool resident = true);
    ~RequestBlockCache();
    RequestBlockCache(const RequestBlockCache&) = delete;
    RequestBlockCache& operator=(const RequestBlockCache&) = delete;
    RequestBlockCache(RequestBlockCache&&) = delete;
    RequestBlockCache& operator=(RequestBlockCache&&) = delete;
    std::size_t bytes() const;
    std::size_t unavailable_bytes() const;
    std::size_t pending_bytes() const;
    std::size_t failed_release_bytes() const;
    void check_releases() const;
    void clear();

  private:
    friend class Allocations;
    std::unique_ptr<Allocations::State> state_;
    bool reusable_;
    std::size_t quarantined_bytes_ = 0;
};

}
