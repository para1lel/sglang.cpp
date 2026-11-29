#include "sglang/execution_cuda/detail/arena.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace sglang::execution {

ArenaError::ArenaError(cudaError_t status, const char* operation)
    : std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status)),
      status(status) {
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw ArenaError(status, operation);
}

namespace {

constexpr std::size_t block_alignment = 256;
constexpr std::size_t backing_alignment = std::size_t{2} * 1024 * 1024;
constexpr std::size_t startup_backing = std::size_t{1024} * 1024 * 1024;
constexpr std::size_t driver_headroom = std::size_t{2} * 1024 * 1024 * 1024;

std::size_t align_up(std::size_t bytes, std::size_t alignment) {
    if (bytes > std::numeric_limits<std::size_t>::max() - alignment + 1) {
        throw std::overflow_error("CUDA arena allocation size overflow");
    }
    return (bytes + alignment - 1) / alignment * alignment;
}

std::size_t align_down(std::size_t bytes, std::size_t alignment) {
    return bytes / alignment * alignment;
}

void report(cudaError_t status, const char* operation) noexcept {
    if (status != cudaSuccess) {
        static_cast<void>(std::fputs(operation, stderr));
        static_cast<void>(std::fputs(": ", stderr));
        static_cast<void>(std::fputs(cudaGetErrorString(status), stderr));
        static_cast<void>(std::fputc('\n', stderr));
    }
}

class ArenaDevice {
  public:
    explicit ArenaDevice(int device) noexcept {
        status = cudaGetDevice(&previous_);
        if (status == cudaSuccess && previous_ != device) {
            status = cudaSetDevice(device);
            switched_ = status == cudaSuccess;
        }
    }

    ArenaDevice(const ArenaDevice&) = delete;
    ArenaDevice& operator=(const ArenaDevice&) = delete;
    ArenaDevice(ArenaDevice&&) = delete;
    ArenaDevice& operator=(ArenaDevice&&) = delete;

    ~ArenaDevice() {
        if (switched_) {
            report(cudaSetDevice(previous_), "Restore device after CUDA arena operation");
        }
    }

    cudaError_t status;

  private:
    int previous_ = 0;
    bool switched_ = false;
};

struct ReleaseBacking {
    ArenaRegistry* registry = nullptr;
    void operator()(void* pointer) const noexcept {
        const auto status = cudaFree(pointer);
        if (status != cudaSuccess)
            registry->cleanup_error.store(status);
        report(status, "Destroy CUDA arena backing");
    }
};

struct Regions {
    std::unique_ptr<void, ReleaseBacking> backing;
    std::size_t bytes = 0;
    std::size_t available = 0;
    std::map<std::size_t, std::size_t> free;
    std::map<std::size_t, std::size_t> occupied;

    explicit Regions(ArenaRegistry* registry = nullptr, std::size_t size = 0)
        : backing(nullptr, ReleaseBacking{registry}) {
        if (size == 0)
            return;
        free.emplace(0, size);
        void* base = nullptr;
        check(cudaMalloc(&base, size), "Create CUDA arena backing");
        backing.reset(base);
        bytes = available = size;
    }

    bool contains(const void* pointer) const {
        const auto address = reinterpret_cast<std::uintptr_t>(pointer);
        const auto first = reinterpret_cast<std::uintptr_t>(backing.get());
        return address >= first && address - first < bytes;
    }

    std::size_t offset(const void* pointer) const {
        return reinterpret_cast<std::uintptr_t>(pointer) -
               reinterpret_cast<std::uintptr_t>(backing.get());
    }

    void* take(std::size_t count) {
        const auto block = std::find_if(
            free.begin(), free.end(), [count](const auto& entry) { return count <= entry.second; });
        if (block == free.end())
            return nullptr;
        const auto [start, size] = *block;
        occupied.emplace(start, count);
        auto remainder = free.extract(block);
        if (size > count) {
            remainder.key() += count;
            remainder.mapped() -= count;
            free.insert(std::move(remainder));
        }
        available -= count;
        return static_cast<std::byte*>(backing.get()) + start;
    }

    void give(void* pointer) noexcept {
        auto block = occupied.extract(offset(pointer));
        if (block.empty())
            return;
        available += block.mapped();
        auto next = free.lower_bound(block.key());
        if (next != free.end() && block.key() + block.mapped() == next->first) {
            block.mapped() += next->second;
            next = free.erase(next);
        }
        if (next != free.begin()) {
            const auto previous = std::prev(next);
            if (previous->first + previous->second == block.key()) {
                previous->second += block.mapped();
                return;
            }
        }
        free.insert(next, std::move(block));
    }
};

}

struct Arena::State {
    struct Deferred {
        void* pointer;
        cudaEvent_t event;
    };

    struct Config {
        int device;
        double utilization;
        ArenaRegistry* registry;
    };

    explicit State(Config config)
        : device(config.device), utilization(config.utilization), registry(*config.registry) {
        if (!std::isfinite(utilization) || utilization <= 0.0 || utilization > 1.0) {
            throw std::invalid_argument("GPU memory utilization must be in (0, 1]");
        }
        const ArenaDevice selected(device);
        check(selected.status, "Select device for CUDA arena startup");
        std::size_t free = 0;
        std::size_t total = 0;
        check(cudaMemGetInfo(&free, &total), "Measure CUDA arena budget");
        budget = std::min(static_cast<std::size_t>(static_cast<double>(total) * utilization),
                          free - std::min(free, driver_headroom));
    }

    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;

    ~State() {
        const ArenaDevice selected(device);
        auto status = selected.status;
        if (status != cudaSuccess) {
            report(status, "Select device to destroy CUDA arena");
        } else if (!deferred.empty() || unsafe_release) {
            status = cudaDeviceSynchronize();
            report(status, "Drain CUDA arena before teardown");
        }
        if (status == cudaSuccess) {
            for (const auto& entry : deferred) {
                const auto destroyed = cudaEventDestroy(entry.event);
                if (destroyed != cudaSuccess)
                    registry.cleanup_error.store(destroyed);
                report(destroyed, "Destroy arena event");
            }
        } else {
            registry.cleanup_error.store(status);
        }
        const auto dispose = [status](Regions& region) {
            if (status == cudaSuccess)
                region.backing.reset();
            else
                std::ignore = region.backing.release();
        };
        dispose(cache);
        dispose(general);
        for (auto& region : startup)
            dispose(region);
    }

    std::size_t remaining() const {
        std::size_t free = 0;
        std::size_t total = 0;
        check(cudaMemGetInfo(&free, &total), "Measure remaining CUDA arena budget");
        return std::min(budget - charged, free - std::min(free, driver_headroom));
    }

    void charge(std::size_t bytes) {
        if (committed) {
            if (bytes > external_reserved - external_in_use)
                throw ArenaError(cudaErrorMemoryAllocation, "Recharge CUDA arena reservation");
            external_in_use += bytes;
            return;
        }
        if (bytes > remaining()) {
            throw ArenaError(cudaErrorMemoryAllocation, "Charge CUDA arena startup allocation");
        }
        charged += bytes;
        external_in_use += bytes;
        external_reserved += bytes;
    }

    void* allocate_startup(std::size_t bytes) {
        if (auto* pointer = take_startup(bytes))
            return pointer;
        const auto minimum = align_up(bytes, backing_alignment);
        const auto limit = align_down(remaining(), backing_alignment);
        if (minimum > limit) {
            throw ArenaError(cudaErrorMemoryAllocation, "Lease startup CUDA model storage");
        }
        const auto backing = std::min(limit, std::max(minimum, startup_backing));
        startup.emplace_back(&registry, backing);
        charged += backing;
        return startup.back().take(bytes);
    }

    void* take_startup(std::size_t count) {
        for (auto& region : startup) {
            if (auto* pointer = region.take(count))
                return pointer;
        }
        return nullptr;
    }

    void give(void* pointer) noexcept {
        if (general.contains(pointer)) {
            general.give(pointer);
        } else if (cache.contains(pointer)) {
            cache.give(pointer);
        } else {
            for (auto& region : startup) {
                if (region.contains(pointer)) {
                    region.give(pointer);
                    return;
                }
            }
        }
    }

    void reclaim() {
        if (deferred.empty())
            return;
        const ArenaDevice selected(device);
        check(selected.status, "Select device to reclaim CUDA arena leases");
        for (std::size_t i = 0; i < deferred.size();) {
            const auto entry = deferred[i];
            const auto status = cudaEventQuery(entry.event);
            if (status == cudaErrorNotReady) {
                ++i;
                continue;
            }
            check(status, "Query CUDA arena lease completion");
            check(cudaEventDestroy(entry.event), "Destroy completed CUDA arena event");
            give(entry.pointer);
            deferred[i] = deferred.back();
            deferred.pop_back();
        }
    }

    void* allocate(Regions& region, std::size_t bytes) {
        reclaim();
        const auto count = align_up(bytes, block_alignment);
        if (auto* pointer = region.take(count))
            return pointer;
        if (&region == &general) {
            if (auto* pointer = take_startup(count))
                return pointer;
        }
        throw ArenaError(cudaErrorMemoryAllocation, "Lease CUDA arena storage");
    }

    int device;
    const double utilization;
    ArenaRegistry& registry;
    mutable std::mutex mutex;
    std::size_t budget = 0;
    std::size_t charged = 0;
    std::size_t external_reserved = 0;
    std::size_t external_in_use = 0;
    bool committed = false;
    bool unsafe_release = false;
    std::vector<int> peer_readers;
    Regions general;
    Regions cache;
    std::vector<Regions> startup;
    std::vector<Deferred> deferred;
};

std::shared_ptr<Arena> Arena::start(ArenaRegistry& entries, int device, double utilization) {
    const std::scoped_lock lock(entries.mutex);
    auto& slot = entries.devices[device];
    if (auto arena = slot.lock()) {
        if (arena->state_->utilization != utilization) {
            throw std::invalid_argument(
                "CUDA arena already has a different GPU memory utilization");
        }
        if (!arena->committed())
            throw std::logic_error("CUDA arena startup is still in progress");
        return arena;
    }
    auto arena = std::shared_ptr<Arena>(
        new Arena(std::make_unique<State>(State::Config{device, utilization, &entries})));
    slot = arena;
    return arena;
}

std::shared_ptr<Arena> Arena::current(ArenaRegistry& entries, int device) {
    const std::scoped_lock lock(entries.mutex);
    const auto slot = entries.devices.find(device);
    if (slot != entries.devices.end()) {
        if (auto arena = slot->second.lock())
            return arena;
    }
    throw std::logic_error("CUDA device has no startup arena");
}

bool Arena::active(ArenaRegistry& entries, int device) {
    const std::scoped_lock lock(entries.mutex);
    const auto slot = entries.devices.find(device);
    return slot != entries.devices.end() && !slot->second.expired();
}

Arena::Arena(std::unique_ptr<State> state) : state_(std::move(state)) {
}

Arena::~Arena() = default;

void Arena::charge_startup_bytes(std::size_t bytes) {
    const std::scoped_lock lock(state_->mutex);
    const ArenaDevice selected(state_->device);
    check(selected.status, "Select device for CUDA arena startup charge");
    state_->charge(bytes);
}

void Arena::refund_startup_bytes(std::size_t bytes) noexcept {
    const std::scoped_lock lock(state_->mutex);
    const auto refund = std::min(state_->external_in_use, bytes);
    state_->external_in_use -= refund;
    if (!state_->committed) {
        state_->external_reserved -= refund;
        state_->charged -= refund;
    }
}

std::size_t Arena::startup_remaining_bytes() const {
    const std::scoped_lock lock(state_->mutex);
    if (state_->committed)
        throw std::logic_error("CUDA arena has already started");
    const ArenaDevice selected(state_->device);
    check(selected.status, "Select device to measure CUDA arena budget");
    return state_->remaining();
}

bool Arena::committed() const {
    const std::scoped_lock lock(state_->mutex);
    return state_->committed;
}

void Arena::commit(std::size_t cache_bytes) {
    const std::scoped_lock lock(state_->mutex);
    if (state_->committed)
        throw std::logic_error("CUDA arena has already started");
    const ArenaDevice selected(state_->device);
    check(selected.status, "Select device to reserve CUDA arena backing");
    const auto amount = align_down(state_->remaining(), backing_alignment);
    const auto cache_amount = align_down(std::min(cache_bytes, amount), backing_alignment);
    Regions general(&state_->registry, amount - cache_amount);
    Regions cache(&state_->registry, cache_amount);
    state_->general = std::move(general);
    state_->cache = std::move(cache);
    state_->committed = true;
}

void Arena::enable_peer_access(int reader) {
    const std::scoped_lock lock(state_->mutex);
    const auto& readers = state_->peer_readers;
    if (std::find(readers.begin(), readers.end(), reader) != readers.end())
        return;
    if (reader == state_->device)
        return;
    int access = 0;
    check(cudaDeviceCanAccessPeer(&access, reader, state_->device), "Check CUDA arena peer access");
    if (access == 0)
        return;
    const ArenaDevice selected(reader);
    check(selected.status, "Select reader for CUDA arena peer access");
    const auto status = cudaDeviceEnablePeerAccess(state_->device, 0);
    if (status == cudaErrorPeerAccessAlreadyEnabled || status == cudaErrorTooManyPeers ||
        status == cudaErrorPeerAccessUnsupported || status == cudaErrorMemoryAllocation) {
        const auto recorded = cudaGetLastError();
        if (recorded != status)
            check(recorded, "Check state after CUDA arena peer setup");
        if (status != cudaErrorPeerAccessAlreadyEnabled)
            return;
    } else {
        check(status, "Enable CUDA arena peer access");
    }
    state_->peer_readers.push_back(reader);
}

bool Arena::allows_peer_access(int reader) const {
    const std::scoped_lock lock(state_->mutex);
    const auto& readers = state_->peer_readers;
    return std::find(readers.begin(), readers.end(), reader) != readers.end();
}

std::size_t Arena::budget_bytes() const {
    return state_->budget;
}

void* Arena::allocate(std::size_t bytes) {
    if (bytes == 0)
        throw ArenaError(cudaErrorInvalidValue, "Lease empty CUDA arena storage");
    const std::scoped_lock lock(state_->mutex);
    if (state_->committed)
        return state_->allocate(state_->general, bytes);
    const ArenaDevice selected(state_->device);
    check(selected.status, "Select device to allocate startup CUDA storage");
    return state_->allocate_startup(align_up(bytes, block_alignment));
}

void* Arena::allocate_cache(std::size_t bytes) {
    if (bytes == 0)
        throw ArenaError(cudaErrorInvalidValue, "Lease empty CUDA cache storage");
    const std::scoped_lock lock(state_->mutex);
    if (!state_->committed)
        throw std::logic_error("CUDA arena cache backing is not initialized");
    return state_->allocate(state_->cache, bytes);
}

void Arena::release(void* pointer) noexcept {
    if (pointer == nullptr)
        return;
    const std::scoped_lock lock(state_->mutex);
    state_->give(pointer);
}

cudaError_t Arena::release_after(void* pointer, cudaStream_t stream) noexcept {
    if (pointer == nullptr)
        return cudaSuccess;
    const std::scoped_lock lock(state_->mutex);
    const ArenaDevice selected(state_->device);
    if (selected.status != cudaSuccess) {
        state_->unsafe_release = true;
        return selected.status;
    }
    cudaEvent_t event = nullptr;
    auto status = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    if (status == cudaSuccess)
        status = cudaEventRecord(event, stream);
    if (status == cudaSuccess) {
        try {
            state_->deferred.push_back({pointer, event});
            return cudaSuccess;
        } catch (...) {
            status = cudaErrorMemoryAllocation;
        }
    }
    if (event != nullptr)
        report(cudaEventDestroy(event), "Destroy unqueued CUDA arena event");
    if (cudaStreamSynchronize(stream) == cudaSuccess)
        state_->give(pointer);
    else
        state_->unsafe_release = true;
    return status;
}

void Arena::quarantine() noexcept {
    const std::scoped_lock lock(state_->mutex);
    state_->unsafe_release = true;
}

void Arena::reclaim() {
    const std::scoped_lock lock(state_->mutex);
    state_->reclaim();
}

std::size_t Arena::capacity() const {
    const std::scoped_lock lock(state_->mutex);
    return state_->charged + state_->general.bytes + state_->cache.bytes;
}

std::size_t Arena::available_bytes() {
    const std::scoped_lock lock(state_->mutex);
    state_->reclaim();
    auto available = state_->general.available;
    for (const auto& region : state_->startup)
        available += region.available;
    return available;
}

std::size_t Arena::cache_capacity() const {
    const std::scoped_lock lock(state_->mutex);
    return state_->cache.bytes;
}

std::size_t Arena::cache_available_bytes() {
    const std::scoped_lock lock(state_->mutex);
    state_->reclaim();
    return state_->cache.available;
}

SglangCudaArenaAddressV1 Arena::export_address(const void* pointer, std::size_t bytes) const {
    const std::scoped_lock lock(state_->mutex);
    if (bytes == 0 || !state_->cache.contains(pointer)) {
        throw std::invalid_argument("CUDA IPC address is outside the cache backing");
    }
    const auto offset = state_->cache.offset(pointer);
    auto block = state_->cache.occupied.upper_bound(offset);
    if (block == state_->cache.occupied.begin()) {
        throw std::invalid_argument("CUDA IPC address has no cache lease");
    }
    --block;
    const auto inside = offset - block->first;
    if (inside >= block->second || bytes > block->second - inside) {
        throw std::invalid_argument("CUDA IPC span exceeds its cache lease");
    }
    return {state_->cache.backing.get(), state_->cache.bytes, offset};
}

int Arena::device() const noexcept {
    return state_->device;
}

void Arena::report_cleanup_error(cudaError_t status) const noexcept {
    if (status != cudaSuccess)
        state_->registry.cleanup_error.store(status);
}

}
