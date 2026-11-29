#pragma once

#include "sglang/execution/cuda_api.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>

namespace sglang::decoder {

class DeviceArena;
void check(cudaError_t status, const char* operation);
struct CudaError : std::runtime_error {
    CudaError(cudaError_t status, const char* operation);
    static cudaError_t from_driver(CUresult status) noexcept;
    static bool terminal(cudaError_t error);
    cudaError_t status;
};

class CudaExecutionScope {
  public:
    explicit CudaExecutionScope(const SglangCapabilityV1& binding);
    ~CudaExecutionScope();
    CudaExecutionScope(const CudaExecutionScope&) = delete;
    CudaExecutionScope& operator=(const CudaExecutionScope&) = delete;
    CudaExecutionScope(CudaExecutionScope&&) = delete;
    CudaExecutionScope& operator=(CudaExecutionScope&&) = delete;

  private:
    SglangCapabilityV1 previous_;
};

SglangCapabilityV1 current_cuda_execution() noexcept;
bool valid_cuda_execution(const SglangCapabilityV1& binding) noexcept;
const SglangCudaExecutionV1& cuda_execution_api(const SglangCapabilityV1& binding);
void quiesce_cuda_device(int device);

std::size_t available_device_bytes();

void copy_cuda_async(void* destination, const void* source, std::size_t bytes, cudaMemcpyKind kind,
                     cudaStream_t stream, const char* operation);

void zero_cuda_async(void* destination, std::size_t bytes, cudaStream_t stream,
                     const char* operation);

void synchronize_cuda(cudaStream_t stream, const char* operation);

class DeviceScope {
  public:
    explicit DeviceScope(int device);
    ~DeviceScope();
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
    DeviceScope(DeviceScope&&) = delete;
    DeviceScope& operator=(DeviceScope&&) = delete;

    void restore();

  private:
    int previous_;
    bool changed_;
};

struct ExportedDeviceBlock;
struct DetachedDeviceBytes;

struct DeviceBlock {
    void* pointer;
    std::size_t bytes;
    std::shared_ptr<ExportedDeviceBlock> export_owner;
    bool cache_storage = false;
};

class RequestBlockCache;
class RetiredBlockReclaimer;

class Allocations {
  public:
    explicit Allocations(int device, RequestBlockCache* cache = nullptr);
    ~Allocations();
    Allocations(const Allocations&) = delete;
    Allocations& operator=(const Allocations&) = delete;
    Allocations(Allocations&&) = delete;
    Allocations& operator=(Allocations&&) = delete;

    template <typename Element> Element* allocate(std::size_t count);

    template <typename Element> Element* allocate_cache(std::size_t count);

    void* allocate_elements(std::size_t count, std::size_t element_size);
    void* allocate_cache_elements(std::size_t count, std::size_t element_size);
    std::size_t bytes() const;
    struct PinnedReadbackOperations {
        const char* allocate;
        const char* release;
    };
    void* prepare_pinned_readback(std::size_t bytes, const PinnedReadbackOperations& operations);
    cudaStream_t stream() const;
    const SglangCudaGraphExecV1* graph() const;
    void capture_graph(const std::function<void()>& enqueue);
    void launch_graph(cudaStream_t stream) const;
    void discard_graph();
    void free_block(void* pointer, std::size_t bytes);
    std::shared_ptr<const void> retain_block(const void* pointer) const;
    static constexpr int batch_graph_slots = 16;
    bool replay_batch_graph(int width, const std::function<void()>& prepare,
                            const std::function<void()>& capture, const std::function<bool()>& bind,
                            int slot = -1);
    void reset_batch_graph(int slot);
    static constexpr int verification_graph_slots = 16;
    bool replay_verification_graph(int slot, int rows, const std::function<void()>& prepare,
                                   const std::function<void()>& capture,
                                   const std::function<bool()>& bind);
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
    Allocations(int device, RequestBlockCache* cache, const StreamStorage& storage);
    void* stream_storage() noexcept;

  private:
    friend class RequestBlockCache;
    friend void reclaim_deferred_after_quiesce(std::span<const int> devices);
    struct State;
    void* allocate_bytes(std::size_t bytes, bool cache_storage);
    struct GraphReplay;
    bool replay_graph_slot(const GraphReplay& replay);
    void reset_graph_slot(int index);

    std::unique_ptr<State> state_;
};

void reclaim_deferred_after_quiesce(std::span<const int> devices);

class RequestBlockCache {
  public:
    explicit RequestBlockCache(int device, bool resident = false,
                               bool detached_reclamation = false);
    ~RequestBlockCache();
    RequestBlockCache(const RequestBlockCache&) = delete;
    RequestBlockCache& operator=(const RequestBlockCache&) = delete;
    RequestBlockCache(RequestBlockCache&&) = delete;
    RequestBlockCache& operator=(RequestBlockCache&&) = delete;

    std::size_t bytes() const;
    std::size_t unavailable_bytes() const;
    std::size_t pending_bytes() const;
    std::size_t failed_release_bytes() const;
    void enable_detached_reclamation();
    void check_releases() const;
    void clear();

  private:
    friend class Allocations;
    bool accepts(int device) const;
    void* take(std::size_t bytes, bool cache_storage);
    bool retain(const DeviceBlock& block);
    void quarantine(Allocations::State& state);

    void release_blocks(Allocations::State& state, bool keep);
    std::size_t resident_bytes_limit() const;
    std::size_t resident_blocks_limit() const;
    static constexpr std::size_t max_bytes = std::size_t{768} * 1024 * 1024;
    static constexpr std::size_t max_blocks = 384;
    std::unique_ptr<Allocations::State> state_;
    std::shared_ptr<RetiredBlockReclaimer> reclaimer_;
    std::shared_ptr<DetachedDeviceBytes> detached_bytes_;
    std::size_t quarantined_bytes_ = 0;
    const bool resident_;
    bool reusable_;
    bool reclamation_enabled_ = false;
};

class RetiredBlockReclaimer {
  public:
    static constexpr std::size_t byte_limit = 3ULL * 1024 * 1024 * 1024;
    static constexpr std::size_t block_limit = 1024;

    static std::unique_ptr<RetiredBlockReclaimer> create(int device);
    ~RetiredBlockReclaimer();
    RetiredBlockReclaimer(const RetiredBlockReclaimer&) = delete;
    RetiredBlockReclaimer& operator=(const RetiredBlockReclaimer&) = delete;
    RetiredBlockReclaimer(RetiredBlockReclaimer&&) = delete;
    RetiredBlockReclaimer& operator=(RetiredBlockReclaimer&&) = delete;
    bool submit(const DeviceBlock& block);
    std::size_t pending_bytes() const;
    void drain();

  private:
    struct State;
    explicit RetiredBlockReclaimer(std::shared_ptr<DeviceArena> arena);
    std::unique_ptr<State> state_;
};

}
