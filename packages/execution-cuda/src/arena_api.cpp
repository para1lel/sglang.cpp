#include "sglang/execution_cuda/detail/arena.h"
#include "sglang/sequence_cache_api.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <new>
#include <string_view>
#include <utility>

using sglang::execution::Arena;

struct SglangCudaArenaV1 {
    std::shared_ptr<Arena> arena;
    std::atomic_size_t references{1};
};

namespace sglang::execution {
namespace {

struct ReadyEvent {
    ReadyEvent() = default;
    ReadyEvent(const ReadyEvent&) = delete;
    ReadyEvent& operator=(const ReadyEvent&) = delete;
    ReadyEvent(ReadyEvent&&) = delete;
    ReadyEvent& operator=(ReadyEvent&&) = delete;

    ~ReadyEvent() {
        if (event != nullptr)
            arena->report_cleanup_error(cudaEventDestroy(event));
    }

    std::shared_ptr<Arena> arena;
    cudaEvent_t event = nullptr;
    std::atomic_size_t references{1};
};

template <typename Handle> void retain(void* context) noexcept {
    static_cast<Handle*>(context)->references.fetch_add(1, std::memory_order_relaxed);
}

template <typename Handle> void release(void* context) noexcept {
    auto* const handle = static_cast<Handle*>(context);
    if (handle->references.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete handle;
}

void set_error(SglangErrorV1* error, std::string_view message) noexcept {
    if (error != nullptr) {
        const auto length = std::min(message.size(), sizeof(error->message) - 1);
        std::memcpy(error->message, message.data(), length);
        error->message[length] = '\0';
    }
}

template <typename Action> int32_t invoke(SglangErrorV1* error, Action action) noexcept {
    try {
        action();
        return cudaSuccess;
    } catch (const ArenaError& failure) {
        set_error(error, failure.what());
        return failure.status;
    } catch (const std::bad_alloc& failure) {
        set_error(error, failure.what());
        return cudaErrorMemoryAllocation;
    } catch (const std::logic_error& failure) {
        set_error(error, failure.what());
        return cudaErrorInvalidValue;
    } catch (const std::exception& failure) {
        set_error(error, failure.what());
        return cudaErrorUnknown;
    } catch (...) {
        set_error(error, "Unknown CUDA arena failure");
        return cudaErrorUnknown;
    }
}

template <typename Action> void on_device(int device, Action action) {
    int previous = 0;
    check(cudaGetDevice(&previous), "Get CUDA arena device");
    if (previous == device) {
        action();
        return;
    }
    check(cudaSetDevice(device), "Select CUDA arena device");
    try {
        action();
    } catch (...) {
        check(cudaSetDevice(previous), "Restore CUDA device after arena operation");
        throw;
    }
    check(cudaSetDevice(previous), "Restore CUDA device after arena operation");
}

int cache_available(void* context, uint64_t* bytes, SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        *bytes = static_cast<SglangCudaArenaV1*>(context)->arena->cache_available_bytes();
    });
}

int cache_allocate(void* context, size_t bytes, void** pointer, SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        *pointer = static_cast<SglangCudaArenaV1*>(context)->arena->allocate_cache(bytes);
    });
}

void cache_deallocate(void* context, void* pointer) noexcept {
    static_cast<SglangCudaArenaV1*>(context)->arena->release(pointer);
}

void cache_quarantine(void* context) noexcept {
    static_cast<SglangCudaArenaV1*>(context)->arena->quarantine();
}

int cache_export(void* const context, const void* pointer, size_t bytes,
                 SglangCacheExportV1* result, SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        const auto& arena = *static_cast<SglangCudaArenaV1*>(context)->arena;
        const auto address = arena.export_address(pointer, bytes);
        cudaIpcMemHandle_t handle{};
        on_device(arena.device(), [&] {
            check(cudaIpcGetMemHandle(&handle, address.base), "Export CUDA arena backing");
        });
        static_assert(sizeof(handle) == sizeof(result->allocation.handle));
        std::memcpy(result->allocation.handle, &handle, sizeof(handle));
        result->allocation.bytes = address.bytes;
        result->offset = address.offset;
        result->base = reinterpret_cast<uintptr_t>(address.base);
    });
}

int cache_copy(void* const context, void* to, size_t to_pitch, const void* from, size_t from_pitch,
               size_t width, size_t height, void* stream, SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        const auto& arena = *static_cast<SglangCudaArenaV1*>(context)->arena;
        on_device(arena.device(), [&] {
            check(cudaMemcpy2DAsync(to, to_pitch, from, from_pitch, width, height,
                                    cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)),
                  "Copy CUDA cache storage");
        });
    });
}

int cache_ready(void* context, uint8_t* device, uint8_t* event, SglangCacheRefV1* ready,
                SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        auto receipt = std::make_unique<ReadyEvent>();
        receipt->arena = static_cast<SglangCudaArenaV1*>(context)->arena;
        const int id = receipt->arena->device();
        cudaDeviceProp properties{};
        cudaIpcEventHandle_t handle{};
        on_device(id, [&] {
            check(cudaGetDeviceProperties(&properties, id), "Read CUDA cache device UUID");
            check(cudaEventCreateWithFlags(&receipt->event,
                                           cudaEventInterprocess | cudaEventDisableTiming),
                  "Create CUDA cache readiness event");
            check(cudaEventRecord(receipt->event, cudaStreamPerThread),
                  "Record CUDA cache readiness event");
            check(cudaIpcGetEventHandle(&handle, receipt->event), "Export CUDA cache event");
        });
        std::memcpy(device, &properties.uuid, sizeof(properties.uuid));
        std::memcpy(event, &handle, sizeof(handle));
        *ready = {receipt.release(), retain<ReadyEvent>, release<ReadyEvent>};
    });
}

void cache_memory(SglangCudaArenaV1* arena, SglangCacheMemoryV1* memory,
                  uint64_t* identity) noexcept {
    if (memory != nullptr) {
        *memory = {
            {arena, retain<SglangCudaArenaV1>, release<SglangCudaArenaV1>},
            cache_available,
            cache_allocate,
            cache_deallocate,
            cache_quarantine,
            cache_export,
            cache_copy,
            cache_ready,
        };
    }
    if (identity != nullptr)
        *identity = reinterpret_cast<uintptr_t>(arena->arena.get());
}

int32_t start(void* context, int32_t device, double utilization, SglangCudaArenaV1** output,
              SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        if (output == nullptr)
            throw std::invalid_argument("Missing CUDA arena owner output");
        check(track_device(context, device), "Track CUDA arena device");
        auto owner = std::make_unique<SglangCudaArenaV1>();
        owner->arena = Arena::start(arena_registry(context), device, utilization);
        *output = owner.release();
    });
}

int32_t current(void* context, int32_t device, SglangCudaArenaV1** output,
                SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        if (output == nullptr)
            throw std::invalid_argument("Missing CUDA arena owner output");
        auto owner = std::make_unique<SglangCudaArenaV1>();
        owner->arena = Arena::current(arena_registry(context), device);
        *output = owner.release();
    });
}

int32_t active(void* context, int32_t device) noexcept {
    return static_cast<int32_t>(Arena::active(arena_registry(context), device));
}

void release_owner(SglangCudaArenaV1* arena) noexcept {
    release<SglangCudaArenaV1>(arena);
}

int32_t allocate(SglangCudaArenaV1* arena, size_t bytes, int32_t cache, void** pointer,
                 SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        *pointer = cache != 0 ? arena->arena->allocate_cache(bytes) : arena->arena->allocate(bytes);
    });
}

template <void (Arena::*action)()>
int32_t invoke_action(SglangCudaArenaV1* arena, SglangErrorV1* error) noexcept {
    return invoke(error, [&] { ((*arena->arena).*action)(); });
}

template <typename Value, void (Arena::*action)(Value)>
int32_t invoke_argument(SglangCudaArenaV1* arena, Value value, SglangErrorV1* error) noexcept {
    return invoke(error, [&] { ((*arena->arena).*action)(value); });
}

template <auto query>
int32_t invoke_query(SglangCudaArenaV1* arena, size_t* output, SglangErrorV1* error) noexcept {
    return invoke(error, [&] { *output = ((*arena->arena).*query)(); });
}

int32_t export_address(SglangCudaArenaV1* arena, const void* pointer, size_t bytes,
                       SglangCudaArenaAddressV1* address, SglangErrorV1* error) noexcept {
    return invoke(error, [&] { *address = arena->arena->export_address(pointer, bytes); });
}

int32_t checkpoint_loan_memory(SglangCudaArenaV1* const* arenas, size_t count,
                               SglangCacheLoanMemoryV1* out, SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        if (out == nullptr)
            throw std::invalid_argument("CUDA checkpoint loan output is required");
        *out = {};
        if (arenas == nullptr || count == 0 || count > SGLANG_SEQUENCE_CACHE_MAX_RANKS)
            return;
        std::array<std::shared_ptr<Arena>, SGLANG_SEQUENCE_CACHE_MAX_RANKS> owners;
        for (size_t rank = 0; rank < count; ++rank) {
            if (arenas[rank] == nullptr)
                return;
            owners[rank] = arenas[rank]->arena;
        }
        Arena::checkpoint_loan_memory(std::span(owners).first(count), *out);
    });
}

int32_t loan_stats(SglangCudaArenaV1* arena, SglangCudaArenaLoanStatsV1* stats,
                   SglangErrorV1* error) noexcept {
    return invoke(error, [&] {
        if (arena == nullptr || stats == nullptr)
            throw std::invalid_argument("CUDA checkpoint loan arena and stats are required");
        *stats = arena->arena->loan_stats();
    });
}

constexpr SglangCudaArenaApiV1 api{
    sizeof(SglangCudaArenaApiV1),
    start,
    current,
    active,
    release_owner,
    invoke_argument<size_t, &Arena::charge_startup_bytes>,
    [](SglangCudaArenaV1* arena, size_t bytes) { arena->arena->refund_startup_bytes(bytes); },
    invoke_query<&Arena::startup_remaining_bytes>,
    [](SglangCudaArenaV1* arena) -> int32_t { return arena->arena->committed(); },
    invoke_argument<size_t, &Arena::commit>,
    invoke_argument<int, &Arena::enable_peer_access>,
    [](SglangCudaArenaV1* arena, int32_t reader) -> int32_t {
        return arena->arena->allows_peer_access(reader);
    },
    allocate,
    [](SglangCudaArenaV1* arena, void* pointer) { arena->arena->release(pointer); },
    [](SglangCudaArenaV1* arena, void* const pointer, void* stream) -> int32_t {
        return arena->arena->release_after(pointer, static_cast<cudaStream_t>(stream));
    },
    [](SglangCudaArenaV1* arena) { arena->arena->quarantine(); },
    invoke_action<&Arena::reclaim>,
    [](SglangCudaArenaV1* arena) { return arena->arena->capacity(); },
    [](SglangCudaArenaV1* arena) { return arena->arena->budget_bytes(); },
    invoke_query<&Arena::available_bytes>,
    [](SglangCudaArenaV1* arena) { return arena->arena->cache_capacity(); },
    invoke_query<&Arena::cache_available_bytes>,
    export_address,
    cache_memory,
    checkpoint_loan_memory,
    loan_stats,
};
}

const SglangCudaArenaApiV1& arena_api() noexcept {
    return api;
}

}