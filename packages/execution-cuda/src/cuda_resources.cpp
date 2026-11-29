#include "sglang/runtime/backend/cuda_resources.h"

#include "sglang/runtime/backend/device_arena.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <limits>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

namespace sglang::decoder {
namespace {

enum class Fence { stream, device };

struct CleanupError {
    cudaError_t status = cudaSuccess;
    const char* operation = "";
    bool restore_failed = false;

    explicit operator bool() const {
        return status != cudaSuccess;
    }
    void raise() const {
        check(status, operation);
    }
};

bool capture_rejected(cudaError_t status) {
    return status == cudaErrorNotSupported || status == cudaErrorMemoryAllocation ||
           status == cudaErrorStreamCaptureUnsupported ||
           status == cudaErrorStreamCaptureInvalidated;
}

void report_cleanup(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::cerr << "sglang decoder: " << operation << ": " << cudaGetErrorString(status) << '\n';
    }
}

void finish_retired_cleanup(CleanupError error) {
    if (!error)
        return;
    if (error.restore_failed || CudaError::terminal(error.status))
        error.raise();
    const auto pending = cudaGetLastError();
    report_cleanup(error.status, error.operation);
    if (CudaError::terminal(pending))
        check(pending, "Check CUDA error after retirement");
    if (pending != error.status)
        report_cleanup(pending, "Check CUDA error after retirement");
}

}

struct DetachedDeviceBytes {
    std::mutex mutex;
    std::size_t value = 0;
};

struct ExportedDeviceBlock {
    ExportedDeviceBlock(std::shared_ptr<DeviceArena> arena,
                        std::shared_ptr<DetachedDeviceBytes> bytes)
        : arena(std::move(arena)), bytes(std::move(bytes)) {
    }
    ExportedDeviceBlock(const ExportedDeviceBlock&) = delete;
    ExportedDeviceBlock& operator=(const ExportedDeviceBlock&) = delete;
    ExportedDeviceBlock(ExportedDeviceBlock&&) = delete;
    ExportedDeviceBlock& operator=(ExportedDeviceBlock&&) = delete;

    ~ExportedDeviceBlock() {
        if (block.pointer == nullptr)
            return;
        arena->release(block.pointer);
        if (bytes) {
            const std::scoped_lock lock(bytes->mutex);
            bytes->value -= block.bytes;
        }
    }

    void detach(void* pointer, std::size_t size) {
        block = {pointer, size, {}, false};
        if (bytes) {
            const std::scoped_lock lock(bytes->mutex);
            bytes->value += size;
        }
    }

    std::shared_ptr<DeviceArena> arena;
    std::shared_ptr<DetachedDeviceBytes> bytes;
    DeviceBlock block{};
};

namespace {

bool detach_exported_block(DeviceBlock& block) {
    if (block.export_owner.use_count() <= 1) {
        block.export_owner.reset();
        return false;
    }
    block.export_owner->detach(block.pointer, block.bytes);
    return true;
}

}

struct Allocations::GraphReplay {
    int index;
    int width;
    const std::function<void()>* prepare;
    const std::function<void()>* capture_nodes;
    const std::function<bool()>* bind;
    bool target_verify;
};

struct alignas(std::max_align_t) Allocations::State {
    struct Graph {
        SglangCudaGraphV1* capture = nullptr;
        SglangCudaGraphExecV1* executable = nullptr;
    };

    struct GraphSlot {
        Graph graph;
        bool disabled = false;
    };

    struct Deferred {
        std::mutex mutex;
        std::unique_ptr<State> first;
    };

    static Deferred& deferred() {
        static auto& queue = *new Deferred;
        return queue;
    }

    static void reclaim(std::span<const int> devices, Fence fence = Fence::stream) {
        const auto binding = current_cuda_execution();
        const auto matches = [&](const State& entry) {
            return !entry.quarantined && entry.execution.context == binding.context &&
                   entry.execution.api == binding.api &&
                   std::find(devices.begin(), devices.end(), entry.device) != devices.end();
        };
        auto& queue = deferred();
        for (;;) {
            std::shared_ptr<const void> drained_owners;
            std::unique_ptr<State> finished;
            CleanupError error;
            {
                const std::scoped_lock lock(queue.mutex);
                auto* pending = &queue.first;
                while (*pending && !matches(**pending)) {
                    pending = &(*pending)->next;
                }
                if (!*pending) {
                    return;
                }
                auto& entry = **pending;
                error = entry.release(drained_owners, fence);
                if (!entry.owns_cuda()) {
                    finished = std::move(*pending);
                    *pending = std::move(finished->next);
                }
            }
            drained_owners.reset();
            error.raise();
        }
    }

    static void retain(std::unique_ptr<State> entry) {
        auto& queue = deferred();
        const std::scoped_lock lock(queue.mutex);
        entry->next = std::move(queue.first);
        queue.first = std::move(entry);
    }

    static void* operator new(std::size_t size) {
        return ::operator new(size);
    }

    static void* operator new(std::size_t size, const StreamStorage& storage) {
        if (storage.size > std::numeric_limits<std::size_t>::max() - size)
            throw std::bad_alloc{};
        return ::operator new(size + storage.size);
    }

    static void operator delete(void* memory) noexcept {
        ::operator delete(memory);
    }

    static void operator delete(void* memory,
                                [[maybe_unused]] const StreamStorage& storage) noexcept {
        ::operator delete(memory);
    }

    explicit State(int owner, RequestBlockCache* cache = nullptr, bool retired = false,
                   const StreamStorage* storage = nullptr)
        : device(owner), cache(cache), arena(DeviceArena::current(owner)),
          execution(current_cuda_execution()), api(&cuda_execution_api(execution)),
          storage(storage) {
        if ((cache != nullptr) && !cache->accepts(owner)) {
            throw std::invalid_argument("Decoder request cache device mismatch");
        }
        if (!retired)
            reclaim(std::span{&owner, 1});
        if (storage != nullptr)
            storage->construct(stream_storage());
    }

    ~State() {
        if (storage != nullptr)
            storage->destroy(stream_storage());
    }

    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;

    void* stream_storage() noexcept {
        return reinterpret_cast<std::byte*>(this) + sizeof(State);
    }

    void reset_stream_storage() noexcept {
        if (storage != nullptr)
            storage->reset(stream_storage());
    }

    bool owns_cuda() const {
        return (stream != nullptr) || (pinned_readback != nullptr) || !blocks.empty();
    }

    CleanupError close_stream(std::shared_ptr<const void>& drained_owners, Fence fence);
    CleanupError release_selected(std::shared_ptr<const void>& drained_owners, Fence fence);
    CleanupError release(std::shared_ptr<const void>& drained_owners, Fence fence = Fence::stream);
    bool terminal_before_fence(Fence fence) const;
    CleanupError failure(CleanupError error);
    template <typename Handle, typename Destroy>
    CleanupError destroy_handle(Handle& handle, Destroy destroy, const char* operation);
    cudaError_t begin_capture() const;
    cudaError_t end_capture(Graph& graph) const;
    cudaError_t instantiate_graph(Graph& graph) const;
    CleanupError capture_nodes(Graph& graph, const std::function<void()>& enqueue) const;
    bool build_graph(GraphSlot& slot, const GraphReplay& replay);
    bool decline_graph(GraphSlot& slot, const GraphReplay& replay, CleanupError rejected);
    cudaError_t launch(const Graph& graph, cudaStream_t target) const;
    cudaError_t synchronize() const;
    CleanupError destroy_capture(Graph& graph);
    CleanupError destroy_graph(Graph& graph);

    template <typename Element>
    CleanupError release_pinned(Element*& pointer, const char* operation) {
        if (!pointer)
            return {};
        const CleanupError error{cudaFreeHost(pointer), operation};
        if (error)
            return failure(error);
        pointer = nullptr;
        return {};
    }

    int device;
    RequestBlockCache* cache;
    std::shared_ptr<DeviceArena> arena;
    SglangCapabilityV1 execution;
    const SglangCudaExecutionV1* api;
    SglangCudaStreamV1* owner_stream = nullptr;
    cudaStream_t stream = nullptr;
    Graph graph;
    std::array<GraphSlot, batch_graph_slots + verification_graph_slots> batch_graphs{};
    bool verification_graph_incomplete = false;
    bool uncertain_stream = false;
    bool uncertain_graph = false;
    bool failed_stream_fence = false;
    std::vector<DeviceBlock> blocks;
    std::size_t bytes = 0;
    bool quarantined = false;
    CleanupError uncertain;
    CleanupError terminal;
    const StreamStorage* storage;
    void* pinned_readback = nullptr;
    const char* release_readback_operation = nullptr;
    std::shared_ptr<const void> owners;
    std::unique_ptr<State> next;
};

CleanupError Allocations::State::failure(CleanupError error) {
    if (CudaError::terminal(error.status)) {
        terminal = error;
        failed_stream_fence = false;
    }
    return error;
}

template <typename Handle, typename Destroy>
CleanupError Allocations::State::destroy_handle(Handle& handle, Destroy destroy,
                                                const char* operation) {
    if (handle == nullptr)
        return {};
    const CleanupError error{destroy(handle), operation};
    if (error) {
        uncertain_graph = true;
        uncertain = error;
        return failure(error);
    }
    handle = nullptr;
    return {};
}

cudaError_t Allocations::State::begin_capture() const {
    return static_cast<cudaError_t>(api->begin_capture(execution.context, stream));
}

cudaError_t Allocations::State::end_capture(Graph& graph) const {
    return static_cast<cudaError_t>(api->end_capture(execution.context, stream, &graph.capture));
}

cudaError_t Allocations::State::instantiate_graph(Graph& graph) const {
    return static_cast<cudaError_t>(
        api->instantiate_graph(execution.context, graph.capture, &graph.executable));
}

CleanupError Allocations::State::capture_nodes(Graph& graph,
                                               const std::function<void()>& enqueue) const {
    const auto begun = begin_capture();
    if (begun != cudaSuccess)
        return {begun, "Begin batch graph capture"};
    cudaError_t enqueue_status = cudaSuccess;
    try {
        enqueue();
    } catch (const CudaError& error) {
        enqueue_status = error.status;
        if (!capture_rejected(enqueue_status)) {
            report_cleanup(end_capture(graph), "End failed batch graph capture");
            throw;
        }
    } catch (...) {
        report_cleanup(end_capture(graph), "End interrupted batch graph capture");
        throw;
    }
    const auto ended = end_capture(graph);
    if (ended != cudaSuccess)
        return {ended, "End batch graph capture"};
    return {enqueue_status, "Record batch graph"};
}

cudaError_t Allocations::State::launch(const Graph& graph, cudaStream_t target) const {
    return static_cast<cudaError_t>(api->launch_graph(execution.context, graph.executable, target));
}

cudaError_t Allocations::State::synchronize() const {
    return static_cast<cudaError_t>(api->synchronize_stream(execution.context, stream));
}

CleanupError Allocations::State::destroy_capture(Graph& graph) {
    const auto destroy = [this](SglangCudaGraphV1* source) {
        return static_cast<cudaError_t>(api->destroy_graph(execution.context, source));
    };
    return destroy_handle(graph.capture, destroy, "Destroy decode capture graph");
}

CleanupError Allocations::State::destroy_graph(Graph& graph) {
    const auto destroy = [this](SglangCudaGraphExecV1* executable) {
        return static_cast<cudaError_t>(api->destroy_graph_exec(execution.context, executable));
    };
    if (const auto error =
            destroy_handle(graph.executable, destroy, "Destroy decode executable graph")) {
        return error;
    }
    return destroy_capture(graph);
}

bool Allocations::State::terminal_before_fence(Fence fence) const {
    return terminal && (fence != Fence::device || !failed_stream_fence);
}

CleanupError Allocations::State::close_stream(std::shared_ptr<const void>& drained_owners,
                                              Fence fence) {
    if (terminal_before_fence(fence) || uncertain_stream || uncertain_graph || stream == nullptr) {
        return terminal ? terminal : uncertain;
    }
    if (fence == Fence::stream) {
        const CleanupError sync{synchronize(), "Synchronize decoder stream"};
        if (sync) {
            const auto error = failure(sync);
            failed_stream_fence = static_cast<bool>(terminal);
            return error;
        }
    }
    if (failed_stream_fence) {
        failed_stream_fence = false;
        terminal = {};
    }
    if (const auto error = destroy_graph(graph)) {
        return error;
    }
    for (auto& batch : batch_graphs) {
        if (const auto error = destroy_graph(batch.graph)) {
            return error;
        }
    }
    reset_stream_storage();
    drained_owners = std::move(owners);
    const CleanupError destroy{
        static_cast<cudaError_t>(api->destroy_stream(execution.context, owner_stream)),
        "Destroy decoder stream",
    };
    if (destroy) {
        uncertain_stream = true;
        uncertain = destroy;
        return failure(destroy);
    }
    stream = nullptr;
    owner_stream = nullptr;
    return {};
}

CleanupError Allocations::State::release_selected(std::shared_ptr<const void>& drained_owners,
                                                  Fence fence) {
    const auto error = close_stream(drained_owners, fence);
    if (terminal || ((stream != nullptr) && !uncertain_stream)) {
        return error;
    }
    const auto readback = release_pinned(pinned_readback, release_readback_operation);
    if (terminal)
        return terminal;
    while (!blocks.empty()) {
        auto& block = blocks.back();
        if (!detach_exported_block(block))
            arena->release(block.pointer);
        bytes -= block.bytes;
        blocks.pop_back();
    }
    if (uncertain)
        return uncertain;
    return readback;
}

CleanupError Allocations::State::release(std::shared_ptr<const void>& drained_owners, Fence fence) {
    if (terminal_before_fence(fence) || !owns_cuda()) {
        return terminal;
    }
    int previous = 0;
    const CleanupError current{cudaGetDevice(&previous), "Get CUDA device for decoder cleanup"};
    if (current) {
        return failure(current);
    }
    if (previous == device) {
        return release_selected(drained_owners, fence);
    }
    const CleanupError select{cudaSetDevice(device), "Select CUDA device for decoder cleanup"};
    if (select) {
        return failure(select);
    }
    const auto error = release_selected(drained_owners, fence);
    const CleanupError restore{cudaSetDevice(previous), "Restore CUDA device after cleanup", true};
    if (restore) {
        report_cleanup(error.status, error.operation);
        return failure(restore);
    }
    return error;
}

std::size_t available_device_bytes() {
    int device = 0;
    check(cudaGetDevice(&device), "Read current CUDA arena device");
    return DeviceArena::current(device)->available_bytes();
}

DeviceScope::DeviceScope(int device)
    : previous_([] {
          int previous = 0;
          check(cudaGetDevice(&previous), "Get current CUDA device");
          return previous;
      }()),
      changed_(device != previous_) {
    if (changed_) {
        check(cudaSetDevice(device), "Select CUDA device");
    }
}

DeviceScope::~DeviceScope() {
    if (changed_) {
        report_cleanup(cudaSetDevice(previous_), "Restore CUDA device");
    }
}

void DeviceScope::restore() {
    if (changed_) {
        check(cudaSetDevice(previous_), "Restore CUDA device");
        changed_ = false;
    }
}

RequestBlockCache::RequestBlockCache(int device, bool resident, bool detached_reclamation)
    : state_(std::make_unique<Allocations::State>(device, nullptr, true)),
      detached_bytes_(std::make_shared<DetachedDeviceBytes>()), resident_(resident),
      reusable_(resident) {
    if (resident || detached_reclamation)
        enable_detached_reclamation();
    if (resident)
        state_->blocks.reserve(resident_blocks_limit());
}

RequestBlockCache::~RequestBlockCache() {
    std::shared_ptr<const void> drained_owners;
    try {
        clear();
    } catch (const CudaError& error) {
        report_cleanup(error.status, "Drain retired decoder allocations during shutdown");
    }
    const auto error = state_->release(drained_owners);
    report_cleanup(error.status, error.operation);
    if (state_->owns_cuda()) {
        state_->quarantined = true;
        Allocations::State::retain(std::move(state_));
    }
}

bool RequestBlockCache::accepts(int device) const {
    return state_->device == device;
}

std::size_t RequestBlockCache::bytes() const {
    return reusable_ ? state_->bytes : 0;
}

std::size_t RequestBlockCache::unavailable_bytes() const {
    const std::scoped_lock lock(detached_bytes_->mutex);
    return quarantined_bytes_ + (state_->bytes - bytes()) + detached_bytes_->value +
           pending_bytes();
}

std::size_t RequestBlockCache::pending_bytes() const {
    return reclaimer_ ? reclaimer_->pending_bytes() : 0;
}

std::size_t RequestBlockCache::failed_release_bytes() const {
    return quarantined_bytes_;
}

void RequestBlockCache::enable_detached_reclamation() {
    if (!reclamation_enabled_) {
        reclaimer_ = RetiredBlockReclaimer::create(state_->device);
        reclamation_enabled_ = true;
    }
}

void RequestBlockCache::check_releases() const {
    state_->arena->reclaim();
}

void* RequestBlockCache::take(std::size_t bytes, bool cache_storage) {
    if (this->bytes() == 0U)
        return nullptr;
    auto& blocks = state_->blocks;
    const auto block = std::find_if(blocks.begin(), blocks.end(), [=](const DeviceBlock& block) {
        return block.bytes == bytes && block.cache_storage == cache_storage;
    });
    if (block == blocks.end())
        return nullptr;
    auto* const pointer = block->pointer;
    *block = blocks.back();
    blocks.pop_back();
    state_->bytes -= bytes;
    return pointer;
}

bool RequestBlockCache::retain(const DeviceBlock& block) {
    auto& state = *state_;
    if ((block.pointer == nullptr) || !reusable_ ||
        state.blocks.size() == resident_blocks_limit() ||
        block.bytes > resident_bytes_limit() - state.bytes) {
        return false;
    }
    state.blocks.push_back(block);
    state.bytes += block.bytes;
    return true;
}

std::size_t RequestBlockCache::resident_bytes_limit() const {
    return reclaimer_ ? RetiredBlockReclaimer::byte_limit : max_bytes;
}

std::size_t RequestBlockCache::resident_blocks_limit() const {
    return reclaimer_ ? RetiredBlockReclaimer::block_limit : max_blocks;
}

void RequestBlockCache::release_blocks(Allocations::State& state, bool keep) {
    for (std::size_t count = state.blocks.size(); count > 0; --count) {
        auto& block = state.blocks[count - 1];
        if (detach_exported_block(block) || (keep && retain(block)) ||
            (resident_ && reclaimer_ && reclaimer_->submit(block))) {
            const auto bytes = block.bytes;
            if (count != state.blocks.size())
                block = std::move(state.blocks.back());
            state.blocks.pop_back();
            state.bytes -= bytes;
        }
    }
}

void RequestBlockCache::quarantine(Allocations::State& state) {
    quarantined_bytes_ += state.bytes;
    state.quarantined = true;
    state.cache = nullptr;
}

void RequestBlockCache::clear() {
    if (!state_->uncertain && !state_->terminal)
        release_blocks(*state_, false);
    if (reclaimer_)
        reclaimer_->drain();
    check_releases();
    if (!state_->terminal && state_->blocks.empty())
        return;
    std::shared_ptr<const void> drained_owners;
    const auto error = state_->release(drained_owners);
    if (error)
        reusable_ = false;
    finish_retired_cleanup(error);
}

Allocations::Allocations(int device, RequestBlockCache* cache)
    : state_(std::make_unique<State>(device, cache)) {
}

Allocations::Allocations(int device, RequestBlockCache* cache, const StreamStorage& storage)
    : state_(new (storage) State(device, cache, false, &storage)) {
}

Allocations::~Allocations() {
    std::shared_ptr<const void> drained_owners;
    if (!state_->quarantined) {
        const auto error = state_->release(drained_owners);
        report_cleanup(error.status, error.operation);
        if (error && (state_->cache != nullptr) && (state_->stream == nullptr) &&
            state_->owns_cuda()) {
            state_->reset_stream_storage();
            state_->cache->quarantine(*state_);
        }
    }
    if (state_->owns_cuda()) {
        State::retain(std::move(state_));
    }
}

std::size_t Allocations::bytes() const {
    return state_->bytes;
}

void* Allocations::stream_storage() noexcept {
    return state_->stream_storage();
}

void* Allocations::prepare_pinned_readback(std::size_t bytes,
                                           const PinnedReadbackOperations& operations) {
    auto& host = state_->pinned_readback;
    if (host == nullptr) {
        void* memory = nullptr;
        check(cudaMallocHost(&memory, bytes), operations.allocate);
        host = memory;
        state_->release_readback_operation = operations.release;
    }
    return host;
}

cudaStream_t Allocations::stream() const {
    return state_->stream;
}

const SglangCudaGraphExecV1* Allocations::graph() const {
    return state_->graph.executable;
}

void Allocations::capture_graph(const std::function<void()>& enqueue) {
    auto& graph = state_->graph;
    check(state_->begin_capture(), "Begin decode graph capture");
    try {
        enqueue();
    } catch (...) {
        report_cleanup(state_->end_capture(graph), "End interrupted decode graph capture");
        throw;
    }
    check(state_->end_capture(graph), "End decode graph capture");
    check(state_->instantiate_graph(graph), "Instantiate decode graph");
}

void Allocations::launch_graph(cudaStream_t stream) const {
    check(state_->launch(state_->graph, stream), "Replay decode graph");
}

bool Allocations::replay_batch_graph(int width, const std::function<void()>& prepare,
                                     const std::function<void()>& capture_nodes,
                                     const std::function<bool()>& bind, int slot) {
    return replay_graph_slot(
        {slot < 0 ? width - 1 : slot, width, &prepare, &capture_nodes, &bind, false});
}

void Allocations::reset_batch_graph(int slot) {
    reset_graph_slot(slot);
}

bool Allocations::replay_verification_graph(int slot, int rows,
                                            const std::function<void()>& prepare,
                                            const std::function<void()>& capture_nodes,
                                            const std::function<bool()>& bind) {
    return replay_graph_slot(
        {batch_graph_slots + slot, rows, &prepare, &capture_nodes, &bind, true});
}

void Allocations::reset_verification_graph(int slot) {
    reset_graph_slot(batch_graph_slots + slot);
}

void Allocations::reset_graph_slot(int index) {
    auto& batch = state_->batch_graphs.at(index);
    state_->destroy_graph(batch.graph).raise();
    batch.disabled = false;
}

bool Allocations::State::decline_graph(GraphSlot& slot, const GraphReplay& replay,
                                       CleanupError rejected) {
    const auto previous = cudaGetLastError();
    if (previous != rejected.status && !capture_rejected(previous))
        check(previous, "Check CUDA error before eager batch fallback");
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &capture_status), "Check batch capture ended");
    if (capture_status != cudaStreamCaptureStatusNone)
        rejected.raise();
    check(synchronize(), "Drain stream before eager batch fallback");
    destroy_graph(slot.graph).raise();
    slot.disabled = true;
    if (replay.target_verify)
        verification_graph_incomplete = false;
    std::cerr << "sglang decoder: " << rejected.operation << " at width " << replay.width << ": "
              << cudaGetErrorString(rejected.status) << ", using eager "
              << (replay.target_verify ? "target verification" : "batch decode") << '\n';
    return false;
}

bool Allocations::State::build_graph(GraphSlot& slot, const GraphReplay& replay) {
    check(cudaGetLastError(), "Check CUDA error before batch graph capture");
    try {
        (*replay.prepare)();
    } catch (const CudaError& error) {
        if (error.status == cudaErrorMemoryAllocation)
            return decline_graph(slot, replay, {error.status, "Allocate batch graph scratch"});
        throw;
    }
    if (replay.target_verify) {
        if (!(*replay.bind)())
            return false;
        verification_graph_incomplete = true;
    }
    if (const auto recorded = capture_nodes(slot.graph, *replay.capture_nodes)) {
        if (capture_rejected(recorded.status))
            return decline_graph(slot, replay, recorded);
        recorded.raise();
    }
    const auto built = instantiate_graph(slot.graph);
    if (capture_rejected(built) || built == cudaErrorInvalidValue)
        return decline_graph(slot, replay, {built, "Instantiate batch graph"});
    check(built, "Instantiate batch graph");
    destroy_capture(slot.graph).raise();
    if (replay.target_verify)
        verification_graph_incomplete = false;
    return true;
}

bool Allocations::replay_graph_slot(const GraphReplay& replay) {
    auto& slot = state_->batch_graphs.at(replay.index);
    if (slot.disabled)
        return false;
    const bool needs_capture = slot.graph.executable == nullptr;
    if (needs_capture && !state_->build_graph(slot, replay))
        return false;
    if ((!needs_capture || !replay.target_verify) && !(*replay.bind)())
        return false;
    check(cudaGetLastError(), "Check CUDA error before batch graph launch");
    const auto launched = state_->launch(slot.graph, state_->stream);
    if (replay.target_verify && launched != cudaSuccess) {
        state_->verification_graph_incomplete = true;
    } else if (launched == cudaErrorInvalidValue || launched == cudaErrorInvalidResourceHandle ||
               launched == cudaErrorNotSupported) {
        return state_->decline_graph(slot, replay, {launched, "Launch batch graph"});
    }
    check(launched, "Launch batch graph");
    return true;
}

bool Allocations::verification_graph_failed() const {
    return state_->verification_graph_incomplete || state_->uncertain_graph;
}

void Allocations::reclaim_deferred() {
    State::reclaim(std::span{&state_->device, 1});
}

void reclaim_deferred_after_quiesce(std::span<const int> devices) {
    Allocations::State::reclaim(devices, Fence::device);
}

void Allocations::open_stream(std::shared_ptr<const void> owners, unsigned int flags) {
    if (state_->stream != nullptr)
        throw std::logic_error("Decoder stream is already open");
    void* native = nullptr;
    check(static_cast<cudaError_t>(state_->api->create_stream(state_->execution.context, flags,
                                                              &state_->owner_stream, &native)),
          "Create decoder stream");
    state_->stream = static_cast<cudaStream_t>(native);
    state_->owners = std::move(owners);
}

void Allocations::retain_stream_owner(std::shared_ptr<const void> owner) {
    state_->owners = std::move(owner);
}

void Allocations::close_stream() {
    std::shared_ptr<const void> drained_owners;
    state_->close_stream(drained_owners, Fence::stream).raise();
}

void Allocations::close_stream_after_quiesce() {
    std::shared_ptr<const void> drained_owners;
    state_->close_stream(drained_owners, Fence::device).raise();
}

void Allocations::close() {
    std::shared_ptr<const void> drained_owners;
    state_->release(drained_owners).raise();
}

void Allocations::recycle_after_completion() {
    auto& state = *state_;
    if ((state.cache == nullptr) || (state.stream != nullptr)) {
        close();
        return;
    }
    if (!state.uncertain && !state.terminal) {
        state.cache->release_blocks(state, true);
    }
    std::shared_ptr<const void> drained_owners;
    const auto error = state.release(drained_owners);
    if (error && state.owns_cuda()) {
        state.reset_stream_storage();
        state.cache->quarantine(state);
    }
    finish_retired_cleanup(error);
}

void Allocations::discard_graph() {
    state_->destroy_graph(state_->graph).raise();
}

std::shared_ptr<const void> Allocations::retain_block(const void* pointer) const {
    auto& blocks = state_->blocks;
    const auto block =
        std::find_if(blocks.begin(), blocks.end(),
                     [pointer](const DeviceBlock& item) { return item.pointer == pointer; });
    if (block == blocks.end())
        throw std::logic_error("Unknown decoder export allocation");
    if (!block->export_owner) {
        const auto* cache = state_->cache;
        block->export_owner = std::make_shared<ExportedDeviceBlock>(
            state_->arena, cache != nullptr ? cache->detached_bytes_ : nullptr);
    }
    return block->export_owner;
}

void Allocations::free_block(void* pointer, std::size_t bytes) {
    auto& blocks = state_->blocks;
    const auto block =
        std::find_if(blocks.begin(), blocks.end(),
                     [pointer](const DeviceBlock& block) { return block.pointer == pointer; });
    if (block == blocks.end() || block->bytes != bytes) {
        throw std::logic_error("Unknown decoder allocation");
    }
    if (!detach_exported_block(*block))
        state_->arena->release(pointer);
    blocks.erase(block);
    state_->bytes -= bytes;
}

void* Allocations::allocate_bytes(std::size_t bytes, bool cache_storage) {
    if (bytes == 0)
        return nullptr;
    if (bytes > std::numeric_limits<std::size_t>::max() - state_->bytes) {
        throw std::overflow_error("CUDA allocation total overflow");
    }
    auto& blocks = state_->blocks;
    blocks.push_back({nullptr, bytes, {}, cache_storage});
    auto& pointer = blocks.back().pointer;
    auto* cache = state_->cache;
    if (cache != nullptr)
        pointer = cache->take(bytes, cache_storage);
    const auto allocate = [&] {
        return cache_storage ? state_->arena->allocate_cache(bytes)
                             : state_->arena->allocate(bytes);
    };
    try {
        if (pointer == nullptr) {
            try {
                pointer = allocate();
            } catch (const CudaError& error) {
                if (error.status != cudaErrorMemoryAllocation || cache == nullptr ||
                    (cache->bytes() == 0 && cache->pending_bytes() == 0)) {
                    throw;
                }
                cache->clear();
                pointer = allocate();
            }
        }
    } catch (...) {
        blocks.pop_back();
        throw;
    }
    state_->bytes += bytes;
    return pointer;
}
}

namespace sglang::decoder {

void copy_cuda_async(void* destination, const void* source, std::size_t bytes, cudaMemcpyKind kind,
                     cudaStream_t stream, const char* operation) {
    check(cudaMemcpyAsync(destination, source, bytes, kind, stream), operation);
}

void zero_cuda_async(void* destination, std::size_t bytes, cudaStream_t stream,
                     const char* operation) {
    check(cudaMemsetAsync(destination, 0, bytes, stream), operation);
}

void synchronize_cuda(cudaStream_t stream, const char* operation) {
    const auto binding = current_cuda_execution();
    const auto& api = cuda_execution_api(binding);
    check(static_cast<cudaError_t>(api.synchronize_stream(binding.context, stream)), operation);
}

void* Allocations::allocate_elements(std::size_t count, std::size_t element_size) {
    if (element_size == 0 || count > std::numeric_limits<std::size_t>::max() / element_size) {
        throw std::overflow_error("CUDA allocation size overflow");
    }
    return allocate_bytes(count * element_size, false);
}

void* Allocations::allocate_cache_elements(std::size_t count, std::size_t element_size) {
    if (element_size == 0 || count > std::numeric_limits<std::size_t>::max() / element_size) {
        throw std::overflow_error("CUDA cache allocation size overflow");
    }
    return allocate_bytes(count * element_size, true);
}

template <typename Element> Element* Allocations::allocate(std::size_t count) {
    return static_cast<Element*>(allocate_elements(count, sizeof(Element)));
}

template __nv_bfloat16* Allocations::allocate<__nv_bfloat16>(std::size_t);
template float* Allocations::allocate<float>(std::size_t);
template int* Allocations::allocate<int>(std::size_t);
template std::uint8_t* Allocations::allocate<std::uint8_t>(std::size_t);
template std::uint32_t* Allocations::allocate<std::uint32_t>(std::size_t);
template std::byte* Allocations::allocate<std::byte>(std::size_t);

template <typename Element> Element* Allocations::allocate_cache(std::size_t count) {
    return static_cast<Element*>(allocate_cache_elements(count, sizeof(Element)));
}

template __nv_bfloat16* Allocations::allocate_cache<__nv_bfloat16>(std::size_t);
template float* Allocations::allocate_cache<float>(std::size_t);
template std::uint8_t* Allocations::allocate_cache<std::uint8_t>(std::size_t);
template std::byte* Allocations::allocate_cache<std::byte>(std::size_t);
}
