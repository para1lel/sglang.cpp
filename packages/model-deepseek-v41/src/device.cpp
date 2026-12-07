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
bool check_capture(cudaError_t s) {
    if (s == cudaErrorMemoryAllocation || s == cudaErrorNotSupported ||
        s == cudaErrorStreamCaptureUnsupported || s == cudaErrorStreamCaptureInvalidated)
        return false;
    check_cuda(s);
    return true;
}
template <typename F> void on_device_noexcept(int dev, F&& fn) noexcept {
    int prev = -1;
    if (cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(dev) == cudaSuccess) {
        std::forward<F>(fn)();
        static_cast<void>(cudaSetDevice(prev));
    }
}
}
struct DevicePool {
    const SglangCudaArenaApiV1* api;
    SglangCudaArenaV1* owner = nullptr;
    int device;
    cudaStream_t stream = nullptr;
    DevicePool(int ord, const SglangCudaArenaApiV1* a, void* ctx, double util)
        : api(a), device(ord) {
        SglangErrorV1 e{};
        check_arena(api->start_isolated(ctx, device, util, &owner, &e), e);
    }
    ~DevicePool() {
        api->release_owner(owner);
    }
    DevicePool(const DevicePool&) = delete;
    DevicePool& operator=(const DevicePool&) = delete;
    DevicePool(DevicePool&&) = delete;
    DevicePool& operator=(DevicePool&&) = delete;
};
DevicePools::DevicePools(SglangCapabilityV1 exec, std::span<const int> devs, double util) {
    const auto* api = static_cast<const SglangCudaExecutionV1*>(exec.api);
    if (api == nullptr || api->struct_size < offsetof(SglangCudaExecutionV1, rows) ||
        api->arena == nullptr || api->arena->struct_size < sizeof(SglangCudaArenaApiV1) ||
        api->arena->start_isolated == nullptr || api->arena->commit_workspace == nullptr)
        throw std::runtime_error("DeepSeek requires the CUDA execution arena workspace API");
    pools_.reserve(devs.size());
    for (const auto d : devs)
        pools_.push_back(std::make_shared<DevicePool>(d, api->arena, exec.context, util));
}
void DevicePools::commit(size_t bytes, std::span<const cudaStream_t> streams) {
    for (size_t r = 0; r < pools_.size(); ++r) {
        SglangErrorV1 e{};
        check_arena(pools_[r]->api->commit_workspace(pools_[r]->owner, bytes, &e), e);
        pools_[r]->stream = streams[r];
    }
}
size_t DevicePools::available(size_t rank) const {
    const auto& p = *pools_.at(rank);
    size_t bytes = 0;
    SglangErrorV1 e{};
    check_arena(p.api->available(p.owner, &bytes, &e), e);
    return bytes;
}
void DevicePools::quarantine() const noexcept {
    for (const auto& p : pools_)
        p->api->quarantine(p->owner);
}
const std::shared_ptr<DevicePool>& DevicePools::for_device(int dev) const {
    const auto it = std::ranges::find(pools_, dev, &DevicePool::device);
    if (it == pools_.end())
        throw std::logic_error("DeepSeek device storage has no rank arena");
    return *it;
}
DevicePoolScope::DevicePoolScope(const DevicePools& pools) noexcept
    : previous_(std::exchange(active_pools(), &pools)) {
}
DevicePoolScope::~DevicePoolScope() {
    active_pools() = previous_;
}
size_t workspace_backing_bytes(size_t bytes) noexcept {
    constexpr size_t a = SGLANG_CUDA_ARENA_BACKING_ALIGNMENT;
    return ((bytes + a - 1) / a) * a;
}
void check_cuda(cudaError_t result) {
    check_cuda(result, "CUDA");
}
void check_cuda(cudaError_t result, std::string_view op) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(result));
}
void copy_h2d(void* dst, size_t n, const void* src, cudaStream_t s) {
    check_cuda(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s));
}
void copy_d2d(void* dst, size_t n, const void* src, cudaStream_t s) {
    check_cuda(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, s));
}
void copy_d2h(void* dst, size_t n, const void* src, cudaStream_t s) {
    check_cuda(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, s));
}
void fill_async(void* dst, int v, size_t n, cudaStream_t s) {
    check_cuda(cudaMemsetAsync(dst, v, n, s));
}
DeviceGuard::DeviceGuard(int dev) {
    check_cuda(cudaGetDevice(&previous_));
    if (previous_ != dev)
        check_cuda(cudaSetDevice(dev)), changed_ = true;
}
DeviceGuard::~DeviceGuard() {
    if (changed_)
        static_cast<void>(cudaSetDevice(previous_));
}
DeviceBuffer::DeviceBuffer() = default;
DeviceBuffer::DeviceBuffer(int dev, size_t n) {
    reserve(dev, n);
}
DeviceBuffer::~DeviceBuffer() {
    release();
}
DeviceBuffer::DeviceBuffer(DeviceBuffer&& o) noexcept
    : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)),
      pool_(std::move(o.pool_)) {
}
DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& o) noexcept {
    std::swap(data_, o.data_), std::swap(size_, o.size_), std::swap(pool_, o.pool_);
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
void DeviceBuffer::reserve(int dev, size_t n) {
    if (n == 0 || (pool_ != nullptr && dev == pool_->device && size_ >= n))
        return;
    const auto* pools = active_pools();
    if (pools == nullptr)
        throw std::logic_error("DeepSeek device storage requires an active arena scope");
    const auto& pool = pools->for_device(dev);
    if (pool_ != nullptr && pool_->stream != nullptr) {
        const DeviceGuard guard(pool_->device);
        check_cuda(cudaStreamSynchronize(pool_->stream));
    }
    void* next = nullptr;
    SglangErrorV1 e{};
    check_arena(pool->api->allocate(pool->owner, n, 0, &next, &e), e);
    release();
    data_ = next, size_ = n, pool_ = pool;
}
void DeviceBuffer::release() noexcept {
    if (data_ == nullptr)
        return;
    pool_->api->release(pool_->owner, data_);
    data_ = nullptr, size_ = 0, pool_.reset();
}
DeviceStream::DeviceStream(int dev) : device_(dev) {
    const DeviceGuard guard(device_);
    cudaStream_t raw = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking));
    stream_ = {raw, [dev](cudaStream_t s) {
                   on_device_noexcept(dev, [s] { static_cast<void>(cudaStreamDestroy(s)); });
               }};
}
cudaStream_t DeviceStream::get() const noexcept {
    return stream_.get();
}
void DeviceStream::synchronize() const {
    const DeviceGuard guard(device_);
    check_cuda(cudaStreamSynchronize(stream_.get()));
}
DecodeGraph::DecodeGraph(int dev, cudaStream_t s) : device_(dev), stream_(s) {
}
bool DecodeGraph::capture(const std::function<void()>& enqueue) {
    if (exec_)
        return true;
    const DeviceGuard guard(device_);
    if (!check_capture(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal)))
        return false;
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
    if (!check_capture(end))
        return false;
    cudaGraphExec_t raw = nullptr;
    const auto inst = cudaGraphInstantiateWithFlags(&raw, graph, 0);
    check_cuda(cudaGraphDestroy(graph));
    if (!check_capture(inst))
        return false;
    const int dev = device_;
    exec_ = {raw, [dev](cudaGraphExec_t e) {
                 on_device_noexcept(dev, [e] { static_cast<void>(cudaGraphExecDestroy(e)); });
             }};
    return true;
}
void DecodeGraph::launch() const {
    const DeviceGuard guard(device_);
    check_cuda(cudaGraphLaunch(exec_.get(), stream_));
}
uint32_t DecodeBucket::capture(int dev, cudaStream_t s, int32_t first_global,
                               const std::function<void(int32_t, bool)>& enqueue) {
    uint32_t cap = 0;
    for (int32_t i = 0; i <= target_layers; ++i) {
        auto g = std::make_unique<DecodeGraph>(dev, s);
        if (!g->capture([&] { enqueue(i, false); }))
            break;
        segments[i] = std::move(g), ++cap;
        if (retained_decode && i > first_global) {
            auto rg = std::make_unique<DecodeGraph>(dev, s);
            if (rg->capture([&] { enqueue(i, true); }))
                retained[i - 1] = std::move(rg), ++cap;
        }
    }
    return cap;
}
}
