#include "sglang/parallel/detail/mnnvl_workspace.h"

#include "sglang/parallel/detail/cuda_error.h"

#include <iostream>
#include <new>
#include <stdexcept>
#include <string>

namespace sglang::decoder::parallel {
namespace {

void require_cu(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS)
        return;
    const char* text = nullptr;
    cuGetErrorString(status, &text);
    throw std::runtime_error(std::string(operation) + ": " +
                             (text != nullptr ? text : "unknown driver error"));
}

}

std::uint64_t round_up(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

MnnvlAllReduce::MnnvlAllReduce(const std::vector<int>& devices)
    : state_(std::make_unique<State>()) {
    state_->devices = devices;
}

MnnvlAllReduce::~MnnvlAllReduce() = default;

bool MnnvlAllReduce::State::map_wide_submission() {
    void* memory = nullptr;
    constexpr unsigned flags = cudaHostAllocMapped | cudaHostAllocPortable;
    if (cudaHostAlloc(&memory, sizeof(std::uint64_t), flags) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    wide_rejected = new (memory) std::uint64_t{0};
    const CallerDevice device_scope;
    void* device_word = nullptr;
    if (cudaSetDevice(devices[0]) != cudaSuccess ||
        cudaHostGetDevicePointer(&device_word, memory, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    wide_device_word = static_cast<std::uint64_t*>(device_word);
    return true;
}

void MnnvlAllReduce::State::release() {
    if (initialization_pending) {
        const CallerDevice device_scope;
        for (const int device : devices) {
            select_device(device, "Select an MNNVL rank for cleanup");
            check(cudaDeviceSynchronize(), "Fence MNNVL initialization");
        }
        initialization_pending = false;
    }
    if (mapped_mc) {
        require_cu(cuMemUnmap(mc_va, allocation_size), "Unmap the multicast range");
        mapped_mc = false;
    }
    if (reserved_mc) {
        require_cu(cuMemAddressFree(mc_va, allocation_size), "Free the multicast address range");
        reserved_mc = false;
    }
    for (int rank = kRanks - 1; rank >= 0; --rank) {
        if (mapped_uc[rank]) {
            require_cu(cuMemUnmap(uc_ptrs[rank], allocation_size), "Unmap a rank buffer");
            mapped_uc[rank] = false;
        }
    }
    if (reserved_uc) {
        require_cu(cuMemAddressFree(uc_base, allocation_size * kRanks), "Free the unicast range");
        reserved_uc = false;
    }
    for (int rank = kRanks - 1; rank >= 0; --rank) {
        if (bound_multicast[rank]) {
            require_cu(cuMulticastUnbind(multicast, devices[rank], 0, allocation_size),
                       "Unbind a rank from the multicast object");
            bound_multicast[rank] = false;
        }
        if (created_physical[rank]) {
            require_cu(cuMemRelease(physical[rank]), "Release a rank buffer");
            created_physical[rank] = false;
        }
        if (arenas[rank] != nullptr) {
            if (charged[rank])
                arena_api->refund_startup(arenas[rank], allocation_size);
            arena_api->release_owner(arenas[rank]);
            arenas[rank] = nullptr;
            charged[rank] = false;
        }
    }
    if (created_multicast) {
        require_cu(cuMemRelease(multicast), "Release the multicast object");
        created_multicast = false;
    }
    if (wide_rejected != nullptr) {
        check(cudaFreeHost(wide_rejected), "Release the MNNVL submission signal");
        wide_rejected = nullptr;
        wide_device_word = nullptr;
    }
}

std::size_t MnnvlAllReduce::workspace_bytes() const noexcept {
    return state_->allocation_size;
}

void MnnvlAllReduce::close() {
    state_->release();
}

void MnnvlAllReduce::probe_devices(State& state) {
    for (const int device : state.devices) {
        int major = 0;
        int minor = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device),
              "Read the CUDA compute capability major version");
        check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device),
              "Read the CUDA compute capability minor version");
        if (major != 10 || minor != 0)
            throw std::runtime_error("The MNNVL transport requires SM100a devices.");
    }
}

std::uint64_t MnnvlAllReduce::size_workspace(State& state, std::uint64_t requested) {
    CUmemAllocationProp alloc_prop{};
    alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    alloc_prop.location.id = state.devices[0];
    alloc_prop.allocFlags.gpuDirectRDMACapable = 1;
    std::size_t granularity = 0;
    require_cu(cuMemGetAllocationGranularity(&granularity, &alloc_prop,
                                             CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
               "Query allocation granularity");
    state.allocation_size = round_up(requested + kSignalPad, granularity);

    CUmulticastObjectProp mc_prop{};
    mc_prop.numDevices = kRanks;
    std::size_t mc_granularity = 0;
    for (int query = 0; query < 2; ++query) {
        mc_prop.size = state.allocation_size;
        require_cu(cuMulticastGetGranularity(&mc_granularity, &mc_prop,
                                             CU_MULTICAST_GRANULARITY_RECOMMENDED),
                   "Query multicast granularity");
        state.allocation_size = round_up(state.allocation_size, mc_granularity);
    }
    return mc_granularity;
}

void MnnvlAllReduce::State::reserve_arenas(const SglangCapabilityV1& execution,
                                           const std::size_t* workspace_limits) {
    arena_api = static_cast<const SglangCudaExecutionV1*>(execution.api)->arena;
    for (int rank = 0; rank < kRanks; ++rank) {
        if (workspace_limits != nullptr && allocation_size > workspace_limits[rank])
            throw std::runtime_error("The MNNVL workspace exceeds the rank's workspace limit.");
        const int device = devices[rank];
        if (arena_api->active(execution.context, device) == 0)
            continue;
        SglangErrorV1 error{};
        if (arena_api->current(execution.context, device, &arenas[rank], &error) != 0 ||
            arena_api->charge_startup(arenas[rank], allocation_size, &error) != 0)
            throw std::runtime_error(error.message);
        charged[rank] = true;
    }
}

void MnnvlAllReduce::create_physical(State& state, const SglangCapabilityV1& execution,
                                     const std::size_t* workspace_limits) {
    state.reserve_arenas(execution, workspace_limits);
    const CallerDevice device_scope;
    CUmemAllocationProp alloc_prop{};
    alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    alloc_prop.allocFlags.gpuDirectRDMACapable = 1;

    for (int rank = 0; rank < kRanks; ++rank) {
        select_device(state.devices[rank], "Select a rank device");
        alloc_prop.location.id = state.devices[rank];
        require_cu(cuMemCreate(&state.physical[rank], state.allocation_size, &alloc_prop, 0),
                   "Create the rank buffer");
        state.created_physical[rank] = true;
    }
    CUmulticastObjectProp mc_prop{};
    mc_prop.numDevices = kRanks;
    mc_prop.size = state.allocation_size;
    require_cu(cuMulticastCreate(&state.multicast, &mc_prop), "Create the multicast object");
    state.created_multicast = true;
    for (const int device : state.devices) {
        require_cu(cuMulticastAddDevice(state.multicast, device),
                   "Add a device to the multicast object");
    }
    for (int rank = 0; rank < kRanks; ++rank) {
        require_cu(cuMulticastBindMem(state.multicast, 0, state.physical[rank], 0,
                                      state.allocation_size, 0),
                   "Bind a rank buffer to the multicast object");
        state.bound_multicast[rank] = true;
    }
}

void MnnvlAllReduce::map_workspace(State& state, std::uint64_t mc_granularity) {
    const auto bytes = state.allocation_size;
    require_cu(cuMemAddressReserve(&state.uc_base, bytes * kRanks, mc_granularity, 0, 0),
               "Reserve the unicast range");
    state.reserved_uc = true;
    CUmemAccessDesc access[kRanks]{};
    for (int rank = 0; rank < kRanks; ++rank) {
        state.uc_ptrs[rank] = state.uc_base + (static_cast<std::uint64_t>(rank) * bytes);
        require_cu(cuMemMap(state.uc_ptrs[rank], bytes, 0, state.physical[rank], 0),
                   "Map a rank buffer");
        state.mapped_uc[rank] = true;
        access[rank].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access[rank].location.id = state.devices[rank];
        access[rank].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    require_cu(cuMemSetAccess(state.uc_base, bytes * kRanks, access, kRanks),
               "Grant unicast access");

    require_cu(cuMemAddressReserve(&state.mc_va, bytes, mc_granularity, 0, 0),
               "Reserve the multicast range");
    state.reserved_mc = true;
    require_cu(cuMemMap(state.mc_va, bytes, 0, state.multicast, 0), "Map the multicast range");
    state.mapped_mc = true;
    require_cu(cuMemSetAccess(state.mc_va, bytes, access, kRanks), "Grant multicast access");
}

const char* MnnvlAllReduce::try_initialize(const SglangCapabilityV1& execution,
                                           const std::size_t* workspace_limits) {
    auto& state = *state_;
    try {
        probe_devices(state);
    } catch (const std::exception&) {
        return "device_unsupported";
    }
    std::uint64_t granularity = 0;
    try {
        state.max_elements = kOneshotMaxBytes / (kElementSize * kRanks);
        const auto buffer_size = round_up(kOneshotMaxBytes, kBufferAlignment);
        granularity = size_workspace(state, buffer_size * kNumLamportBuffers);
        create_physical(state, execution, workspace_limits);
    } catch (const std::exception&) {
        return "multicast_create_failed";
    }
    try {
        map_workspace(state, granularity);
        init_lamport(state);
    } catch (const std::exception&) {
        return "no_vmm";
    }
    return nullptr;
}

bool MnnvlAllReduce::initialize(const SglangCapabilityV1& execution,
                                const std::size_t* workspace_limits) {
    const char* failure = try_initialize(execution, workspace_limits);
    const bool ready = failure == nullptr;
    if (!ready)
        close();
    const auto& state = *state_;
    const char* reason = ready ? "ok" : failure;
    std::cout << "tp2_transport status=" << (ready ? "mnnvl" : "nccl") << " ranks=" << kRanks
              << " devices=" << state.devices[0] << ',' << state.devices[1]
              << " oneshot_max_bytes=" << kOneshotMaxBytes
              << " workspace_bytes_per_rank=" << state.allocation_size << " reason=" << reason
              << '\n';
    return ready;
}

}
