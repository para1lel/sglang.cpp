#include "sglang/model_deepseek_v41/detail/engram_host.h"
#include <cuda.h>
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
namespace sglang::deepseek_v41::detail {
namespace {
using Devices = std::span<const int>;
struct NumaGroup {
    int node = -1;
    std::vector<size_t> ranks;
    std::vector<int> devices;
};
constexpr size_t huge_page = 2UL << 20U;
constexpr size_t chunk_size = 2UL << 30U;
constexpr size_t host_reserve = 32UL << 30U;
constexpr size_t max_kib = std::numeric_limits<size_t>::max() / 1024;
static_assert(sizeof(size_t) >= 8);
size_t round_up(size_t bytes, size_t alignment) noexcept {
    return (bytes + alignment - 1) & ~(alignment - 1);
}
std::optional<size_t> kib(std::string_view value) noexcept {
    const auto pos = value.find_first_not_of(" \t");
    if (pos == std::string_view::npos)
        return std::nullopt;
    size_t count = 0;
    const auto* end = value.data() + value.size();
    const auto [tail, ec] = std::from_chars(value.data() + pos, end, count);
    if (ec != std::errc{} || count > max_kib || std::string_view(tail, end) != " kB")
        return std::nullopt;
    return count;
}
std::optional<size_t> host_available_kib() {
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    constexpr std::string_view key = "MemAvailable:";
    while (std::getline(meminfo, line)) {
        if (line.starts_with(key))
            return kib(std::string_view(line).substr(key.size()));
    }
    return std::nullopt;
}
struct NodeMemory {
    size_t free = 0, inactive = 0, active = 0, dirty = 0, writeback = 0;
    size_t available = 0;
};
std::optional<NodeMemory> node_available_kib(const std::string& id) {
    std::ifstream meminfo("/sys/devices/system/node/node" + id + "/meminfo");
    const auto prefix = "Node " + id + " ";
    constexpr std::array<std::string_view, 5> keys{
        "MemFree:", "Inactive(file):", "Active(file):", "Dirty:", "Writeback:",
    };
    std::array<std::optional<size_t>, keys.size()> fields{};
    std::string line;
    while (std::getline(meminfo, line)) {
        std::string_view text(line);
        if (!text.starts_with(prefix))
            continue;
        text.remove_prefix(prefix.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            if (!text.starts_with(keys[i]))
                continue;
            if (fields[i])
                return std::nullopt;
            fields[i] = kib(text.substr(keys[i].size()));
            if (!fields[i])
                return std::nullopt;
            break;
        }
    }
    const auto& [free, inactive, active, dirty, writeback] = fields;
    if (meminfo.bad() || !free || !inactive || !active || !dirty || !writeback)
        return std::nullopt;
    if (*inactive > max_kib - *active || *dirty > max_kib - *writeback)
        return std::nullopt;
    const size_t files = *inactive + *active;
    const size_t pending = *dirty + *writeback;
    const size_t clean_inactive = *inactive - std::min(*inactive, pending);
    const size_t clean_files = files - std::min(files, pending);
    const size_t reclaimable = clean_inactive + ((clean_files - clean_inactive) / 2);
    if (*free > max_kib - reclaimable)
        return std::nullopt;
    return NodeMemory{*free, *inactive, *active, *dirty, *writeback, *free + reclaimable};
}
struct MemoryRequirement {
    size_t bytes = 0;
    int node = -1;
    size_t global_bytes = 0;
};
void check_headroom(std::string_view phase, MemoryRequirement request) {
    const size_t global_req = request.global_bytes != 0 ? request.global_bytes : request.bytes;
    const auto fits = [](size_t available_kib, size_t need) {
        const size_t available = available_kib * 1024;
        return available >= need && available - need >= host_reserve;
    };
    const auto global = host_available_kib();
    const auto details = [&](size_t need) {
        return " phase=" + std::string(phase) + " node=" + std::to_string(request.node) +
               " remaining_bytes=" + std::to_string(need) +
               " MemAvailable=" + (global ? std::to_string(*global) + " kB" : "unknown");
    };
    if (!global)
        throw std::runtime_error("Cannot verify MemAvailable for Engram host allocation" +
                                 details(global_req));
    if (!fits(*global, global_req))
        throw std::runtime_error("Engram host allocation requires 32 GiB spare MemAvailable" +
                                 details(global_req));
    if (request.node < 0)
        return;
    const auto id = std::to_string(request.node);
    const auto local = node_available_kib(id);
    if (!local)
        throw std::runtime_error("Cannot verify Engram host memory on NUMA node " + id +
                                 details(request.bytes));
    if (!fits(local->available, request.bytes))
        throw std::runtime_error("Engram host allocation requires 32 GiB spare on NUMA node " + id +
                                 details(request.bytes) +
                                 " MemFree=" + std::to_string(local->free) +
                                 " kB Inactive(file)=" + std::to_string(local->inactive) +
                                 " kB Active(file)=" + std::to_string(local->active) +
                                 " kB Dirty=" + std::to_string(local->dirty) +
                                 " kB Writeback=" + std::to_string(local->writeback) +
                                 " kB available_kib=" + std::to_string(local->available));
}
struct Region {
    uintptr_t low = 0, high = 0;
    size_t page_kib = 0, anon_huge_kib = 0, rss_kib = 0;
};
bool parse_range(std::string_view line, Region& region) noexcept {
    uintptr_t low = 0;
    uintptr_t high = 0;
    const auto* begin = line.data();
    const auto* end = begin + line.size();
    const auto first = std::from_chars(begin, end, low, 16);
    if (first.ec != std::errc{} || first.ptr == end || *first.ptr != '-')
        return false;
    const auto last = std::from_chars(first.ptr + 1, end, high, 16);
    if (last.ec != std::errc{} || last.ptr == end || *last.ptr != ' ' || low >= high)
        return false;
    region = {low, high};
    return true;
}
size_t host_huge_bytes(const void* address, size_t bytes) {
    const auto start = reinterpret_cast<uintptr_t>(address);
    const auto end = start + bytes;
    std::ifstream smaps("/proc/self/smaps");
    std::string line;
    Region region;
    size_t total = 0;
    while (std::getline(smaps, line)) {
        const std::string_view text = line;
        if (parse_range(text, region)) {
            if (region.low >= end)
                break;
            continue;
        }
        if (region.high <= start)
            continue;
        const auto pos = text.find(':');
        if (pos == std::string_view::npos)
            continue;
        const auto key = text.substr(0, pos);
        const auto value = text.substr(pos + 1);
        if (key == "KernelPageSize") {
            region.page_kib = kib(value).value_or(0);
        } else if (key == "AnonHugePages") {
            region.anon_huge_kib = kib(value).value_or(0);
        } else if (key == "Rss") {
            region.rss_kib = kib(value).value_or(0);
        } else if (key == "VmFlags" && !value.contains(" pf ")) {
            const auto extent_kib = (region.high - region.low) / 1024;
            if (region.anon_huge_kib == extent_kib ||
                (region.page_kib >= huge_page / 1024 && region.rss_kib == extent_kib))
                total += std::min(end, region.high) - std::max(start, region.low);
            else if (region.low >= start && region.high <= end)
                total += region.anon_huge_kib * 1024;
        }
    }
    return total;
}
template <class F> void parallel_ranges(size_t count, const F& consume) {
    std::array<std::jthread, 15> workers;
    const size_t step = (count + workers.size()) / (workers.size() + 1);
    size_t start = 0;
    for (auto& worker : workers) {
        if (start + step >= count)
            break;
        worker = std::jthread(consume, start, start + step);
        start += step;
    }
    consume(start, count);
}
void pack(void* dst, EngramHostSource source) {
    auto* out = static_cast<char*>(dst);
    parallel_ranges(source.rows, [=](size_t begin, size_t end) {
        for (size_t row = begin; row < end; ++row) {
            auto* target = out + (row * sizeof(EngramPackedRow));
            std::memcpy(target, source.values.data() + (row * engram_row_width), engram_row_width);
            std::memcpy(target + engram_row_width,
                        source.scales.data() + (row * engram_scale_width), engram_scale_width);
        }
    });
}
int attribute(int ordinal, CUdevice_attribute attr) noexcept {
    CUdevice dev{};
    int value = -1;
    if (cuDeviceGet(&dev, ordinal) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&value, attr, dev) != CUDA_SUCCESS)
        return -1;
    return value;
}
struct Chunk {
    CUmemGenericAllocationHandle handle{};
    bool owned = false, mapped = false;
};
struct GroupAlloc {
    int numa_node = -1;
    void* host = nullptr;
    CUdeviceptr base = 0;
    bool reserved = false;
    std::vector<Chunk> chunks;
    void* anonymous = MAP_FAILED;
    int registered_on = -1;
    size_t mapped_bytes = 0, huge_page_bytes = 0, vmm_alignment_bytes = 0;
};
struct Allocation {
    EngramHostTable table;
    std::vector<GroupAlloc> groups;
    Allocation* next = nullptr;
};
std::vector<NumaGroup> group_devices(Devices devices) {
    std::vector<NumaGroup> groups;
    for (size_t rank = 0; rank < devices.size(); ++rank) {
        const int dev = devices[rank];
        const int node = attribute(dev, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID);
        const auto it = std::ranges::find(groups, node, &NumaGroup::node);
        if (it == groups.end()) {
            groups.push_back({node, {rank}, {dev}});
        } else {
            it->ranks.push_back(rank);
            it->devices.push_back(dev);
        }
    }
    return groups;
}
template <typename Status> bool succeeded(Status result, const char* operation) noexcept {
    if (result == Status{})
        return true;
    const char* error = nullptr;
    if constexpr (std::is_same_v<Status, CUresult>)
        static_cast<void>(cuGetErrorName(result, &error));
    else
        error = cudaGetErrorName(result);
    static_cast<void>(std::fputs("Engram host cleanup failed in ", stderr));
    static_cast<void>(std::fputs(operation, stderr));
    static_cast<void>(std::fputs(": ", stderr));
    static_cast<void>(std::fputs(error != nullptr ? error : "unknown CUDA error", stderr));
    static_cast<void>(std::fputc('\n', stderr));
    return false;
}
bool release_vmm(GroupAlloc& alloc) noexcept {
    if (!alloc.reserved)
        return true;
    bool done = true;
    for (size_t i = alloc.chunks.size(); i != 0; --i) {
        auto& chunk = alloc.chunks[i - 1];
        const size_t offset = (i - 1) * chunk_size;
        const size_t len = std::min(chunk_size, alloc.mapped_bytes - offset);
        if (chunk.mapped && succeeded(cuMemUnmap(alloc.base + offset, len), "cuMemUnmap"))
            chunk.mapped = false;
        if (chunk.owned && succeeded(cuMemRelease(chunk.handle), "cuMemRelease"))
            chunk.owned = false;
        if (chunk.mapped || chunk.owned)
            done = false;
    }
    if (done && succeeded(cuMemAddressFree(alloc.base, alloc.mapped_bytes), "cuMemAddressFree"))
        alloc.reserved = false;
    return !alloc.reserved;
}
bool release_anonymous(GroupAlloc& alloc) noexcept {
    if (alloc.anonymous == MAP_FAILED)
        return true;
    if (alloc.registered_on >= 0) {
        int prev = -1;
        if (!succeeded(cudaGetDevice(&prev), "cudaGetDevice"))
            return false;
        const bool change = prev != alloc.registered_on;
        if (change && !succeeded(cudaSetDevice(alloc.registered_on), "cudaSetDevice"))
            return false;
        const bool released = succeeded(cudaHostUnregister(alloc.host), "cudaHostUnregister");
        if (change)
            static_cast<void>(succeeded(cudaSetDevice(prev), "cudaSetDevice restore"));
        if (!released)
            return false;
        alloc.registered_on = -1;
    }
    if (munmap(alloc.anonymous, alloc.mapped_bytes + huge_page) == 0) {
        alloc.anonymous = MAP_FAILED;
        return true;
    }
    std::perror("Engram host cleanup failed in munmap");
    return false;
}
std::atomic<Allocation*>& retained() noexcept {
    static std::atomic<Allocation*> head{nullptr};
    return head;
}
void dispose(Allocation* alloc) noexcept {
    bool done = true;
    for (auto& g : alloc->groups)
        if (!release_vmm(g) || !release_anonymous(g))
            done = false;
    if (done) {
        delete alloc;
        return;
    }
    auto& head = retained();
    alloc->next = head.load();
    while (!head.compare_exchange_weak(alloc->next, alloc)) {
    }
}
struct AllocSpec {
    size_t bytes = 0;
    size_t remaining_groups = 1;
};
bool allocate_vmm(GroupAlloc& alloc, EngramHostTable& table, const NumaGroup& group,
                  AllocSpec spec) {
    if (group.node < 0)
        return false;
    alloc.numa_node = group.node;
    for (const int dev : group.devices)
        if (attribute(dev, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED) != 1 ||
            attribute(dev, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED) != 1)
            return false;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id = group.node;
    size_t gran = 0;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
            CUDA_SUCCESS ||
        !std::has_single_bit(gran) || gran > chunk_size)
        return false;
    const size_t alignment = std::max(huge_page, gran);
    const size_t extent = round_up(spec.bytes, alignment);
    check_headroom(
        "vmm_reserve",
        {.bytes = extent, .node = group.node, .global_bytes = extent * spec.remaining_groups});
    alloc.mapped_bytes = extent;
    alloc.chunks.resize((extent + chunk_size - 1) / chunk_size);
    if (cuMemAddressReserve(&alloc.base, extent, alignment, 0, 0) != CUDA_SUCCESS)
        return false;
    alloc.reserved = true;
    size_t offset = 0;
    for (auto& chunk : alloc.chunks) {
        const size_t len = std::min(chunk_size, extent - offset);
        if (offset != 0)
            check_headroom("vmm_chunk",
                           {
                               .bytes = extent - offset,
                               .node = group.node,
                               .global_bytes = (extent * spec.remaining_groups) - offset,
                           });
        if (cuMemCreate(&chunk.handle, len, &prop, 0) != CUDA_SUCCESS)
            return false;
        chunk.owned = true;
        if (cuMemMap(alloc.base + offset, len, 0, chunk.handle, 0) != CUDA_SUCCESS)
            return false;
        chunk.mapped = true;
        offset += len;
    }
    std::vector<CUmemAccessDesc> access(group.devices.size() + 1);
    access.front().location = prop.location;
    access.front().flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    for (size_t i = 0; i < group.devices.size(); ++i) {
        auto& desc = access[i + 1];
        desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc.location.id = group.devices[i];
        desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    if (cuMemSetAccess(alloc.base, extent, access.data(), access.size()) != CUDA_SUCCESS)
        return false;
    alloc.host = reinterpret_cast<void*>(alloc.base);
    for (const size_t rank : group.ranks)
        table.packed_rows[rank] = alloc.host, table.rank_numa_nodes[rank] = group.node;
    alloc.vmm_alignment_bytes = alignment;
    return true;
}
bool bind_node(const GroupAlloc& alloc) {
    if (alloc.numa_node < 0)
        return false;
    constexpr size_t bits = std::numeric_limits<unsigned long>::digits;
    const auto id = static_cast<size_t>(alloc.numa_node);
    const auto maxnode = id + 2;
    std::vector<unsigned long> mask((maxnode + bits - 1) / bits);
    mask[id / bits] = 1UL << (id % bits);
    return std::invoke(::syscall, SYS_mbind, alloc.host, alloc.mapped_bytes, MPOL_BIND, mask.data(),
                       maxnode, 0UL) == 0;
}
void prefault(void* address, AllocSpec spec, int node) {
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0)
        throw std::runtime_error("Cannot determine Engram host page size");
    const auto stride = static_cast<size_t>(page);
    auto* base = static_cast<char*>(address);
    for (size_t offset = 0; offset < spec.bytes; offset += chunk_size) {
        const size_t len = std::min(chunk_size, spec.bytes - offset);
        check_headroom("prefault",
                       {
                           .bytes = spec.bytes - offset,
                           .node = node,
                           .global_bytes = (spec.bytes * spec.remaining_groups) - offset,
                       });
        parallel_ranges(len / stride, [=](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i)
                base[offset + (i * stride)] = 0;
        });
    }
}
void allocate_anonymous(GroupAlloc& alloc, EngramHostTable& table, const NumaGroup& group,
                        AllocSpec spec) {
    for (const int dev : group.devices)
        if (attribute(dev, CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED) != 1 ||
            attribute(dev, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY) != 1)
            throw std::runtime_error("Engram host registration unavailable on a rank device");
    const size_t extent = round_up(spec.bytes, huge_page);
    alloc.numa_node = group.node;
    check_headroom("mmap",
                   {.bytes = extent, .node = -1, .global_bytes = extent * spec.remaining_groups});
    alloc.mapped_bytes = extent;
    alloc.anonymous = mmap(nullptr, extent + huge_page, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (alloc.anonymous == MAP_FAILED)
        throw std::runtime_error("Cannot map Engram host table");
    const auto address = round_up(reinterpret_cast<uintptr_t>(alloc.anonymous), huge_page);
    alloc.host = reinterpret_cast<void*>(address);
    if (!bind_node(alloc))
        alloc.numa_node = -1;
    static_cast<void>(madvise(alloc.host, extent, MADV_HUGEPAGE));
    prefault(alloc.host, {extent, spec.remaining_groups}, alloc.numa_node);
    check_headroom("register", {.bytes = 0, .node = alloc.numa_node});
    {
        const DeviceGuard reg_guard(group.devices.front());
        check_cuda(
            cudaHostRegister(alloc.host, extent, cudaHostRegisterMapped | cudaHostRegisterPortable),
            "Register Engram host table");
        alloc.registered_on = group.devices.front();
    }
    for (size_t i = 0; i < group.devices.size(); ++i) {
        const DeviceGuard guard(group.devices[i]);
        void* alias = nullptr;
        check_cuda(cudaHostGetDevicePointer(&alias, alloc.host, 0), "Map Engram host table");
        table.packed_rows[group.ranks[i]] = alias;
        table.rank_numa_nodes[group.ranks[i]] = alloc.numa_node;
    }
}
}
bool retry_engram_host_releases() noexcept {
    static std::atomic_flag draining{};
    if (draining.test_and_set())
        return false;
    auto* pending = retained().exchange(nullptr);
    while (pending != nullptr) {
        auto* next = pending->next;
        dispose(pending);
        pending = next;
    }
    const bool done = retained().load() == nullptr;
    draining.clear();
    return done;
}
std::shared_ptr<const EngramHostTable> load_engram_host_table(Devices devices,
                                                              EngramHostSource source) {
    const size_t rows = source.rows;
    if (devices.empty() || devices.size() > max_ranks || rows == 0 ||
        source.values.size() != rows * engram_row_width ||
        source.scales.size() != rows * engram_scale_width)
        throw std::invalid_argument("Invalid Engram host table dimensions");
    const DeviceGuard guard(devices.front());
    if (!retry_engram_host_releases())
        throw std::runtime_error("Previous Engram host cleanup still pending");
    const auto groups = group_devices(devices);
    const size_t bytes = rows * sizeof(EngramPackedRow);
    std::shared_ptr<Allocation> alloc(new Allocation(), dispose);
    auto& table = alloc->table;
    table.rank_numa_nodes.fill(-1);
    table.numa_nodes.fill(-1);
    alloc->groups.resize(groups.size());
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        auto& ga = alloc->groups[gi];
        const AllocSpec spec{bytes, groups.size() - gi};
        if (!allocate_vmm(ga, table, groups[gi], spec)) {
            if (!release_vmm(ga))
                throw std::runtime_error("Cannot unwind Engram host VMM allocation");
            allocate_anonymous(ga, table, groups[gi], spec);
        }
        check_headroom("before_pack", {.bytes = 0, .node = ga.numa_node});
        pack(ga.host, source);
        check_headroom("after_pack", {.bytes = 0, .node = ga.numa_node});
        ga.huge_page_bytes = host_huge_bytes(ga.host, ga.mapped_bytes);
    }
    table.total_rows = source.rows;
    table.numa_copies = static_cast<int>(alloc->groups.size());
    table.numa_node = alloc->groups.front().numa_node;
    table.vmm_alignment_bytes = alloc->groups.front().vmm_alignment_bytes;
    for (size_t gi = 0; gi < alloc->groups.size(); ++gi) {
        const auto& ga = alloc->groups[gi];
        table.numa_nodes[gi] = ga.numa_node;
        if (table.numa_node != ga.numa_node)
            table.numa_node = -1;
        table.mapped_bytes += ga.mapped_bytes;
        table.huge_page_bytes += ga.huge_page_bytes;
        table.vmm_alignment_bytes = std::min(table.vmm_alignment_bytes, ga.vmm_alignment_bytes);
    }
    return {std::move(alloc), &table};
}
}
