#include "sglang/runtime_cuda/detail/runtime.h"

#include <algorithm>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sglang::runtime_cuda {
namespace {

constexpr unsigned kOwnMulticastBit = 1U << 8U;
constexpr unsigned kUcBaseBit = 1U << 8U;
constexpr unsigned kMcReserveBit = 1U << 9U;
constexpr unsigned kMcMapBit = 1U << 10U;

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
    if (m.num_ranks != kTp2Ranks && m.num_ranks != kMaxTpRanks)
        throw std::runtime_error("MNNVL requires 2 or 4 ranks.");
    m.min_mps = 0;
    for (int r = 0; r < m.num_ranks; ++r) {
        int maj = 0;
        int min = 0;
        const auto attr = [&](cudaDeviceAttr a, int& o) {
            check_cuda(cudaDeviceGetAttribute(&o, a, m.devices[r]), "Read SM attr");
        };
        attr(cudaDevAttrComputeCapabilityMajor, maj), attr(cudaDevAttrComputeCapabilityMinor, min);
        if (maj != 10 || min != 0)
            throw std::runtime_error("MNNVL requires SM100a devices.");
        attr(cudaDevAttrMultiProcessorCount, m.multiprocessors[r]);
        m.min_mps = r == 0 ? m.multiprocessors[r] : std::min(m.min_mps, m.multiprocessors[r]);
    }
}

std::uint64_t size_and_alloc(MnnvlAllReduce& m, RuntimeState& rt, const std::size_t* lims) {
    std::size_t target_bytes = 0;
    if (m.num_ranks == kTp2Ranks) {
        m.max_elements = kTp2OneshotRows * kTokenDim;
        m.twoshot_max_elements = kTp2TwoshotRows * kTokenDim;
        const std::size_t per_buf =
            round_up(std::max({kTp2OneshotBufferBytes, kTp2TwoshotBufferBytes, kRnMaxBufferBytes}),
                     kBufferAlignment);
        target_bytes = std::max(kTp2WorkspaceMinBytes, (per_buf * kNumLamportBuffers) + kSignalPad);
    } else {
        m.max_elements = kTp4OneshotRows * kTokenDim;
        m.twoshot_max_elements = kTp4TwoshotRows * kTokenDim;
        const std::size_t per_buf =
            round_up(std::max(kTp4OneshotBufferBytes, kTp4TwoshotBufferBytes), kBufferAlignment);
        target_bytes = std::max(kTp4WorkspaceMinBytes, (per_buf * kNumLamportBuffers) + kSignalPad);
    }
    auto ap = alloc_prop(m.devices[0]);
    std::size_t g = 0;
    drv(cuMemGetAllocationGranularity(&g, &ap, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED), "Alloc gran");
    m.allocation_size = round_up(target_bytes, g);
    CUmulticastObjectProp mp{};
    mp.numDevices = static_cast<unsigned>(m.num_ranks);
    std::size_t mg = 0;
    for (int q = 0; q < 2; ++q) {
        mp.size = m.allocation_size;
        drv(cuMulticastGetGranularity(&mg, &mp, CU_MULTICAST_GRANULARITY_RECOMMENDED), "MC gran");
        m.allocation_size = round_up(m.allocation_size, mg);
    }
    for (int r = 0; r < m.num_ranks; ++r) {
        if (lims != nullptr && m.allocation_size > lims[r])
            throw std::runtime_error("MNNVL workspace exceeds limit.");
        SglangErrorV1 e{};
        if (!arena_charge_if_active(rt, {m.devices[r], m.allocation_size}, &m.arenas[r], &e))
            throw std::runtime_error(e.message);
        if (m.arenas[r] != nullptr)
            m.charge_mask |= bit(r);
    }
    const CallerDevice scope;
    for (int r = 0; r < m.num_ranks; ++r) {
        select_device(m.devices[r], "Select rank"), ap.location.id = m.devices[r];
        drv(cuMemCreate(&m.physical[r], m.allocation_size, &ap, 0), "Create rank buffer");
        m.own_mask |= bit(r);
    }
    mp.size = m.allocation_size;
    drv(cuMulticastCreate(&m.multicast, &mp), "Create multicast"), m.own_mask |= kOwnMulticastBit;
    for (int r = 0; r < m.num_ranks; ++r)
        drv(cuMulticastAddDevice(m.multicast, m.devices[r]), "Add multicast device");
    for (int r = 0; r < m.num_ranks; ++r) {
        drv(cuMulticastBindMem(m.multicast, 0, m.physical[r], 0, m.allocation_size, 0),
            "Bind multicast");
        m.bound_mask |= bit(r);
    }
    return mg;
}

void map_all(MnnvlAllReduce& m, std::uint64_t mg) {
    const auto b = m.allocation_size;
    const auto n = static_cast<std::uint64_t>(m.num_ranks);
    drv(cuMemAddressReserve(&m.uc_base, b * n, mg, 0, 0), "Reserve unicast"),
        m.uc_mask |= kUcBaseBit;
    CUmemAccessDesc acc[kMaxTpRanks]{};
    for (int r = 0; r < m.num_ranks; ++r) {
        m.uc_ptrs[r] = m.uc_base + (static_cast<std::uint64_t>(r) * b);
        drv(cuMemMap(m.uc_ptrs[r], b, 0, m.physical[r], 0), "Map unicast");
        m.uc_mask |= bit(r);
        acc[r].location.type = CU_MEM_LOCATION_TYPE_DEVICE, acc[r].location.id = m.devices[r];
        acc[r].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    drv(cuMemSetAccess(m.uc_base, b * n, acc, static_cast<std::size_t>(m.num_ranks)),
        "Unicast access");
    drv(cuMemAddressReserve(&m.mc_va, b, mg, 0, 0), "Reserve multicast"),
        m.uc_mask |= kMcReserveBit;
    drv(cuMemMap(m.mc_va, b, 0, m.multicast, 0), "Map multicast"), m.uc_mask |= kMcMapBit;
    drv(cuMemSetAccess(m.mc_va, b, acc, static_cast<std::size_t>(m.num_ranks)), "Multicast access");
    if (m.num_ranks != kTp2Ranks) {
        m.rn_ok[0] = m.rn_ok[1] = m.rn_ok[2] = false;
        return;
    }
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

MnnvlAllReduce::MnnvlAllReduce(const std::vector<int>& devs)
    : devices(devs), num_ranks(static_cast<int>(devs.size())) {
}

MnnvlAllReduce::~MnnvlAllReduce() {
    release();
}

void MnnvlAllReduce::release() {
    if ((uc_mask & kMcMapBit) != 0U)
        (void)cuMemUnmap(mc_va, allocation_size);
    if ((uc_mask & kMcReserveBit) != 0U)
        (void)cuMemAddressFree(mc_va, allocation_size);
    for (int r = num_ranks - 1; r >= 0; --r)
        if ((uc_mask & bit(r)) != 0U)
            (void)cuMemUnmap(uc_ptrs[r], allocation_size);
    if ((uc_mask & kUcBaseBit) != 0U)
        (void)cuMemAddressFree(uc_base, allocation_size * static_cast<std::uint64_t>(num_ranks));
    uc_mask = 0;
    for (int r = num_ranks - 1; r >= 0; --r) {
        if ((bound_mask & bit(r)) != 0U)
            (void)cuMulticastUnbind(multicast, devices[r], 0, allocation_size);
        if ((own_mask & bit(r)) != 0U)
            (void)cuMemRelease(physical[r]);
        if (arenas[r] != nullptr) {
            arena_refund_and_close(arenas[r], allocation_size, (charge_mask & bit(r)) != 0U);
            arenas[r] = nullptr;
        }
    }
    if ((own_mask & kOwnMulticastBit) != 0U)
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
    std::cout << (num_ranks == kTp2Ranks ? "tp2_transport" : "tp4_transport")
              << " status=" << (ready ? "mnnvl" : "nccl") << " ranks=" << num_ranks << " devices=";
    for (int r = 0; r < num_ranks; ++r)
        std::cout << (r != 0 ? "," : "") << devices[r];
    const std::uint64_t os_bytes =
        num_ranks == kTp2Ranks ? kTp2OneshotBufferBytes : kTp4OneshotBufferBytes;
    std::cout << " oneshot_max_bytes=" << os_bytes
              << " workspace_bytes_per_rank=" << allocation_size << " reason=" << reason << '\n';
    return ready;
}

}
