#include "sglang/decoder_internal.h"
#include "sglang/runtime/backend/device_arena.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {
using sglang::decoder::CudaError;
using sglang::decoder::DeviceArena;

constexpr std::size_t binding_bytes = sizeof(sglang::decoder::BatchGraphBindings);
constexpr std::size_t first_workspace_bytes =
    sizeof(sglang::decoder::Bf16) * sglang::decoder::hidden_size;

struct ScratchFault {
    DeviceArena* arena = nullptr;
    void* binding = nullptr;
    bool injected = false;
};

ScratchFault& scratch_fault() {
    static thread_local ScratchFault fault;
    return fault;
}

bool requested() {
    const auto* mode = std::getenv("BATCH_GRAPH_FAILURE");
    return mode != nullptr && std::string_view(mode) == "scratch-oom";
}
}

extern "C" void* real_graph_arena_allocate(DeviceArena* arena, std::size_t bytes) asm(
    "__real__ZN6sglang7decoder11DeviceArena8allocateEm");
extern "C" void* wrap_graph_arena_allocate(DeviceArena* arena, std::size_t bytes) asm(
    "__wrap__ZN6sglang7decoder11DeviceArena8allocateEm");
extern "C" void real_graph_arena_release(DeviceArena* arena, void* address) noexcept
    asm("__real__ZN6sglang7decoder11DeviceArena7releaseEPv");
extern "C" void wrap_graph_arena_release(DeviceArena* arena, void* address) noexcept
    asm("__wrap__ZN6sglang7decoder11DeviceArena7releaseEPv");

void* wrap_graph_arena_allocate(DeviceArena* arena, std::size_t bytes) {
    auto& fault = scratch_fault();
    if (!fault.injected && fault.binding != nullptr && fault.arena == arena &&
        bytes == first_workspace_bytes) {
        fault.injected = true;
        (void)std::fputs("inject: scratch-oom after allocating graph bindings\n", stderr);
        throw CudaError(cudaErrorMemoryAllocation, "Lease graph workspace from device arena");
    }
    auto* address = real_graph_arena_allocate(arena, bytes);
    if (!fault.injected && requested()) {
        fault.arena = arena;
        fault.binding = bytes == binding_bytes ? address : nullptr;
    }
    return address;
}

void wrap_graph_arena_release(DeviceArena* arena, void* address) noexcept {
    auto& fault = scratch_fault();
    real_graph_arena_release(arena, address);
    if (address != nullptr && address == fault.binding && arena == fault.arena) {
        if (fault.injected) {
            (void)std::fputs("released partial graph scratch bindings\n", stderr);
        }
        fault.binding = nullptr;
    }
}
