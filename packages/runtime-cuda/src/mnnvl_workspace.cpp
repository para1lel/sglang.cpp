#include "sglang/runtime_cuda/detail/runtime.h"

#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sglang::runtime_cuda {
namespace {

void drv(CUresult s, const char* op) {
    if (s == CUDA_SUCCESS)
        return;
    const char* t = nullptr;
    cuGetErrorString(s, &t);
    throw std::runtime_error(std::string(op) + ": " + (t != nullptr ? t : "CUDA error"));
}

unsigned bit(int r) noexcept {
    return 1U << static_cast<unsigned>(r);
}

CUmemAllocationProp alloc_prop(int dev) noexcept {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED, p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    return p.location.id = dev, p.allocFlags.gpuDirectRDMACapable = 1, p;
}

void probe_devices(MnnvlAllReduce& m) {
    for (int r = 0; r < kTpRanks; ++r) {
        int maj = 0;
        int min = 0;
        const auto attr = [&](cudaDeviceAttr a, int& o) {
            check_cuda(cudaDeviceGetAttribute(&o, a, m.devices[r]), "Read SM attr");
        };
        attr(cudaDevAttrComputeCapabilityMajor, maj), attr(cudaDevAttrComputeCapabilityMinor, min);
        if (maj != 10 || min != 0)
            throw std::runtime_error("MNNVL requires SM100a devices.");
        attr(cudaDevAttrMultiProcessorCount, m.multiprocessors[r]);
    }
}

std::uint64_t size_and_alloc(MnnvlAllReduce& m, RuntimeState& rt, const std::size_t* lims) {
    m.max_elements = kOneshotMaxBytes / (kElementSize * kTpRanks);
    auto ap = alloc_prop(m.devices[0]);
    std::size_t g = 0;
    drv(cuMemGetAllocationGranularity(&g, &ap, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED), "Alloc gran");
    m.allocation_size = round_up(
        (round_up(kOneshotMaxBytes, kBufferAlignment) * kNumLamportBuffers) + kSignalPad, g);
    CUmulticastObjectProp mp{};
    mp.numDevices = kTpRanks;
    std::size_t mg = 0;
    for (int q = 0; q < 2; ++q) {
        mp.size = m.allocation_size;
        drv(cuMulticastGetGranularity(&mg, &mp, CU_MULTICAST_GRANULARITY_RECOMMENDED), "MC gran");
        m.allocation_size = round_up(m.allocation_size, mg);
    }
    for (int r = 0; r < kTpRanks; ++r) {
        if (lims != nullptr && m.allocation_size > lims[r])
            throw std::runtime_error("MNNVL workspace exceeds limit.");
        SglangErrorV1 e{};
        if (!arena_charge_if_active(rt, {m.devices[r], m.allocation_size}, &m.arenas[r], &e))
            throw std::runtime_error(e.message);
        if (m.arenas[r] != nullptr)
            m.charge_mask |= bit(r);
    }
    const CallerDevice scope;
    for (int r = 0; r < kTpRanks; ++r) {
        select_device(m.devices[r], "Select rank"), ap.location.id = m.devices[r];
        drv(cuMemCreate(&m.physical[r], m.allocation_size, &ap, 0), "Create rank buffer");
        m.own_mask |= bit(r);
    }
    mp.size = m.allocation_size;
    drv(cuMulticastCreate(&m.multicast, &mp), "Create multicast"), m.own_mask |= 1U << 2U;
    for (int r = 0; r < kTpRanks; ++r)
        drv(cuMulticastAddDevice(m.multicast, m.devices[r]), "Add multicast device");
    for (int r = 0; r < kTpRanks; ++r) {
        drv(cuMulticastBindMem(m.multicast, 0, m.physical[r], 0, m.allocation_size, 0),
            "Bind multicast");
        m.bound_mask |= bit(r);
    }
    return mg;
}

void map_all(MnnvlAllReduce& m, std::uint64_t mg) {
    const auto b = m.allocation_size;
    drv(cuMemAddressReserve(&m.uc_base, b * kTpRanks, mg, 0, 0), "Reserve unicast"),
        m.uc_mask |= 1U << 2;
    CUmemAccessDesc acc[kTpRanks]{};
    for (int r = 0; r < kTpRanks; ++r) {
        m.uc_ptrs[r] = m.uc_base + (static_cast<std::uint64_t>(r) * b);
        drv(cuMemMap(m.uc_ptrs[r], b, 0, m.physical[r], 0), "Map unicast");
        m.uc_mask |= bit(r);
        acc[r].location.type = CU_MEM_LOCATION_TYPE_DEVICE, acc[r].location.id = m.devices[r];
        acc[r].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    drv(cuMemSetAccess(m.uc_base, b * kTpRanks, acc, kTpRanks), "Unicast access");
    drv(cuMemAddressReserve(&m.mc_va, b, mg, 0, 0), "Reserve multicast"), m.uc_mask |= 1U << 3;
    drv(cuMemMap(m.mc_va, b, 0, m.multicast, 0), "Map multicast"), m.uc_mask |= 1U << 4;
    drv(cuMemSetAccess(m.mc_va, b, acc, kTpRanks), "Multicast access");
    void* mem = nullptr;
    void* dev = nullptr;
    const CallerDevice scope;
    if (cudaHostAlloc(&mem, sizeof(std::uint64_t), cudaHostAllocMapped | cudaHostAllocPortable) ==
            cudaSuccess &&
        cudaSetDevice(m.devices[0]) == cudaSuccess &&
        cudaHostGetDevicePointer(&dev, mem, 0) == cudaSuccess)
        m.wide_rejected = new (mem) std::uint64_t{0},
        m.wide_device_word = static_cast<std::uint64_t*>(dev);
    else
        (void)cudaGetLastError(), m.wide_rejected = static_cast<std::uint64_t*>(mem),
                                  m.rn_ok[1] = m.rn_ok[2] = false;
}

}

MnnvlAllReduce::MnnvlAllReduce(const std::vector<int>& devs) : devices(devs) {
}

MnnvlAllReduce::~MnnvlAllReduce() {
    release();
}

void MnnvlAllReduce::release() {
    if ((uc_mask & (1U << 4)) != 0U)
        (void)cuMemUnmap(mc_va, allocation_size);
    if ((uc_mask & (1U << 3)) != 0U)
        (void)cuMemAddressFree(mc_va, allocation_size);
    for (int r = kTpRanks - 1; r >= 0; --r)
        if ((uc_mask & bit(r)) != 0U)
            (void)cuMemUnmap(uc_ptrs[r], allocation_size);
    if ((uc_mask & (1U << 2U)) != 0U)
        (void)cuMemAddressFree(uc_base, allocation_size * kTpRanks);
    uc_mask = 0;
    for (int r = kTpRanks - 1; r >= 0; --r) {
        if ((bound_mask & bit(r)) != 0U)
            (void)cuMulticastUnbind(multicast, devices[r], 0, allocation_size);
        if ((own_mask & bit(r)) != 0U)
            (void)cuMemRelease(physical[r]);
        if (arenas[r] != nullptr) {
            arena_refund_and_close(arenas[r], allocation_size, (charge_mask & bit(r)) != 0U);
            arenas[r] = nullptr;
        }
    }
    if ((own_mask & (1U << 2)) != 0U)
        (void)cuMemRelease(multicast);
    own_mask = bound_mask = charge_mask = 0;
    if (wide_rejected != nullptr)
        (void)cudaFreeHost(wide_rejected), wide_rejected = wide_device_word = nullptr;
}

bool MnnvlAllReduce::initialize(RuntimeState& rt, const std::size_t* lims) {
    const char* reason = "ok";
    const auto step = [&](const char* fail_reason, const auto& fn) {
        if (std::string_view(reason) != "ok")
            return;
        try {
            fn();
        } catch (const std::exception&) {
            reason = fail_reason;
        }
    };
    std::uint64_t mg = 0;
    step("device_unsupported", [&] { probe_devices(*this); });
    step("multicast_create_failed", [&] { mg = size_and_alloc(*this, rt, lims); });
    step("no_vmm", [&] { map_all(*this, mg), init_lamport(); });
    const bool ready = std::string_view(reason) == "ok";
    if (!ready)
        release();
    std::cout << "tp2_transport status=" << (ready ? "mnnvl" : "nccl") << " ranks=" << kTpRanks
              << " devices=" << devices[0] << ',' << devices[1]
              << " oneshot_max_bytes=" << kOneshotMaxBytes
              << " workspace_bytes_per_rank=" << allocation_size << " reason=" << reason << '\n';
    return ready;
}

}
