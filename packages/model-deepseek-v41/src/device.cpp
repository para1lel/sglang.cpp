#include "sglang/model_deepseek_v41/core.h"
#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
const DevicePools*& active_pools() noexcept {
    static thread_local const DevicePools* pools = nullptr;
    return pools;
}
void check_arena(int32_t status, const SglangErrorV1& error) {
    if (status != 0)
        throw std::runtime_error(error.message);
}
bool capture_declined(cudaError_t status) noexcept {
    return status == cudaErrorMemoryAllocation || status == cudaErrorNotSupported ||
           status == cudaErrorStreamCaptureUnsupported ||
           status == cudaErrorStreamCaptureInvalidated;
}
}
struct DevicePool {
    DevicePool(int ordinal, const SglangCudaArenaApiV1* arena_api, void* context,
               double utilization);
    ~DevicePool();
    DevicePool(const DevicePool&) = delete;
    DevicePool& operator=(const DevicePool&) = delete;
    DevicePool(DevicePool&&) = delete;
    DevicePool& operator=(DevicePool&&) = delete;
    const SglangCudaArenaApiV1* api;
    SglangCudaArenaV1* owner = nullptr;
    int device;
    cudaStream_t stream = nullptr;
};
DevicePool::DevicePool(int ordinal, const SglangCudaArenaApiV1* arena_api, void* context,
                       double utilization)
    : api(arena_api), device(ordinal) {
    SglangErrorV1 error{};
    check_arena(api->start_isolated(context, device, utilization, &owner, &error), error);
}
DevicePool::~DevicePool() {
    api->release_owner(owner);
}
DevicePools::DevicePools(SglangCapabilityV1 execution, std::span<const int> devices,
                         double utilization) {
    const auto* api = static_cast<const SglangCudaExecutionV1*>(execution.api);
    if (api == nullptr || api->struct_size < offsetof(SglangCudaExecutionV1, rows) ||
        api->arena == nullptr || api->arena->struct_size < sizeof(SglangCudaArenaApiV1) ||
        api->arena->start_isolated == nullptr || api->arena->commit_workspace == nullptr)
        throw std::runtime_error("DeepSeek requires the CUDA execution arena workspace API");
    pools_.reserve(devices.size());
    for (const auto device : devices)
        pools_.push_back(
            std::make_shared<DevicePool>(device, api->arena, execution.context, utilization));
}
void DevicePools::commit(size_t bytes, std::span<const cudaStream_t> streams) {
    for (size_t rank = 0; rank < pools_.size(); ++rank) {
        auto& pool = *pools_[rank];
        SglangErrorV1 error{};
        check_arena(pool.api->commit_workspace(pool.owner, bytes, &error), error);
        pool.stream = streams[rank];
    }
}
size_t DevicePools::available(size_t rank) const {
    const auto& pool = *pools_.at(rank);
    size_t bytes = 0;
    SglangErrorV1 error{};
    check_arena(pool.api->available(pool.owner, &bytes, &error), error);
    return bytes;
}
void DevicePools::quarantine() const noexcept {
    for (const auto& pool : pools_)
        pool->api->quarantine(pool->owner);
}
const std::shared_ptr<DevicePool>& DevicePools::for_device(int device) const {
    const auto pool = std::ranges::find(pools_, device, &DevicePool::device);
    if (pool == pools_.end())
        throw std::logic_error("DeepSeek device storage has no rank arena");
    return *pool;
}
DevicePoolScope::DevicePoolScope(const DevicePools& pools) noexcept
    : previous_(std::exchange(active_pools(), &pools)) {
}
DevicePoolScope::~DevicePoolScope() {
    active_pools() = previous_;
}
size_t workspace_backing_bytes(size_t bytes) noexcept {
    constexpr size_t alignment = SGLANG_CUDA_ARENA_BACKING_ALIGNMENT;
    return ((bytes + alignment - 1) / alignment) * alignment;
}
void check_cuda(cudaError_t result) {
    check_cuda(result, "CUDA");
}
void check_cuda(cudaError_t result, std::string_view operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}
void copy_h2d(void* dst, size_t bytes, const void* src, cudaStream_t stream) {
    check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
}
void copy_d2d(void* dst, size_t bytes, const void* src, cudaStream_t stream) {
    check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream));
}
void copy_d2h(void* dst, size_t bytes, const void* src, cudaStream_t stream) {
    check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream));
}
void fill_async(void* dst, int value, size_t bytes, cudaStream_t stream) {
    check_cuda(cudaMemsetAsync(dst, value, bytes, stream));
}
DeviceGuard::DeviceGuard(int device) {
    check_cuda(cudaGetDevice(&previous_));
    if (previous_ != device) {
        check_cuda(cudaSetDevice(device));
        changed_ = true;
    }
}
DeviceGuard::~DeviceGuard() {
    if (changed_)
        static_cast<void>(cudaSetDevice(previous_));
}
DeviceBuffer::DeviceBuffer() = default;
DeviceBuffer::DeviceBuffer(int device, size_t bytes) {
    reserve(device, bytes);
}
DeviceBuffer::~DeviceBuffer() {
    release();
}
DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)),
      pool_(std::move(other.pool_)) {
}
DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(size_, other.size_);
    std::swap(pool_, other.pool_);
    return *this;
}
void* DeviceBuffer::data() const noexcept {
    return data_;
}
uint8_t* DeviceBuffer::bytes() const noexcept {
    return static_cast<uint8_t*>(data_);
}
size_t DeviceBuffer::size() const noexcept {
    return size_;
}
void DeviceBuffer::reserve(int device, size_t bytes) {
    if (bytes == 0 || (pool_ != nullptr && device == pool_->device && size_ >= bytes))
        return;
    const auto* pools = active_pools();
    if (pools == nullptr)
        throw std::logic_error("DeepSeek device storage requires an active arena scope");
    const auto& pool = pools->for_device(device);
    if (pool_ != nullptr && pool_->stream != nullptr) {
        const DeviceGuard guard(pool_->device);
        check_cuda(cudaStreamSynchronize(pool_->stream));
    }
    void* next = nullptr;
    SglangErrorV1 error{};
    check_arena(pool->api->allocate(pool->owner, bytes, 0, &next, &error), error);
    release();
    data_ = next;
    size_ = bytes;
    pool_ = pool;
}
void DeviceBuffer::release() noexcept {
    if (data_ == nullptr)
        return;
    pool_->api->release(pool_->owner, data_);
    data_ = nullptr;
    size_ = 0;
    pool_.reset();
}
DeviceStream::DeviceStream(int device) : device_(device) {
    const DeviceGuard guard(device_);
    check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
}
DeviceStream::~DeviceStream() {
    int previous = -1;
    if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device_) == cudaSuccess) {
        static_cast<void>(cudaStreamDestroy(stream_));
        static_cast<void>(cudaSetDevice(previous));
    }
}
cudaStream_t DeviceStream::get() const noexcept {
    return stream_;
}
void DeviceStream::synchronize() const {
    const DeviceGuard guard(device_);
    check_cuda(cudaStreamSynchronize(stream_));
}
DecodeGraph::DecodeGraph(int device, cudaStream_t stream) : device_(device), stream_(stream) {
}
DecodeGraph::~DecodeGraph() {
    if (exec_ == nullptr)
        return;
    int previous = 0;
    if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device_) == cudaSuccess) {
        static_cast<void>(cudaGraphExecDestroy(exec_));
        static_cast<void>(cudaSetDevice(previous));
    }
}
bool DecodeGraph::capture(const std::function<void()>& enqueue) {
    if (exec_ != nullptr)
        return true;
    const DeviceGuard guard(device_);
    const auto begin = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
    if (capture_declined(begin))
        return false;
    check_cuda(begin);
    std::exception_ptr failure;
    try {
        enqueue();
    } catch (...) {
        failure = std::current_exception();
    }
    cudaGraph_t graph = nullptr;
    const auto end = cudaStreamEndCapture(stream_, &graph);
    if (failure) {
        if (graph != nullptr)
            static_cast<void>(cudaGraphDestroy(graph));
        std::rethrow_exception(failure);
    }
    if (capture_declined(end))
        return false;
    check_cuda(end);
    const auto instantiate = cudaGraphInstantiateWithFlags(&exec_, graph, 0);
    check_cuda(cudaGraphDestroy(graph));
    if (capture_declined(instantiate))
        return false;
    check_cuda(instantiate);
    return true;
}
void DecodeGraph::launch() const {
    const DeviceGuard guard(device_);
    check_cuda(cudaGraphLaunch(exec_, stream_));
}
uint32_t DecodeBucket::capture(int device, cudaStream_t stream, int32_t first_global_layer,
                               const std::function<void(int32_t, bool)>& enqueue) {
    uint32_t captured = 0;
    for (int32_t segment = 0; segment <= target_layers; ++segment) {
        auto graph = std::make_unique<DecodeGraph>(device, stream);
        if (!graph->capture([&] { enqueue(segment, false); }))
            break;
        segments[segment] = std::move(graph);
        ++captured;
        if (retained_decode && segment > first_global_layer) {
            auto global = std::make_unique<DecodeGraph>(device, stream);
            if (global->capture([&] { enqueue(segment, true); })) {
                retained[segment - 1] = std::move(global);
                ++captured;
            }
        }
    }
    return captured;
}
}
