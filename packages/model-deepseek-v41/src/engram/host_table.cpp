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
using Devices = std::array<int, dep_ranks>;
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
};
void check_headroom(std::string_view phase, MemoryRequirement request) {
    const auto fits = [bytes = request.bytes](size_t available_kib) {
        const size_t available = available_kib * 1024;
        return available >= bytes && available - bytes >= host_reserve;
    };
    const auto global = host_available_kib();
    const auto details = [&] {
        return " phase=" + std::string(phase) + " node=" + std::to_string(request.node) +
               " remaining_bytes=" + std::to_string(request.bytes) +
               " MemAvailable=" + (global ? std::to_string(*global) + " kB" : "unknown");
    };
    if (!global)
        throw std::runtime_error("Cannot verify MemAvailable for Engram host allocation" +
                                 details());
    if (!fits(*global))
        throw std::runtime_error("Engram host allocation requires 32 GiB spare MemAvailable" +
                                 details());
    if (request.node < 0)
        return;
    const auto id = std::to_string(request.node);
    const auto local = node_available_kib(id);
    if (!local)
        throw std::runtime_error("Cannot verify Engram host memory on NUMA node " + id + details());
    if (!fits(local->available))
        throw std::runtime_error("Engram host allocation requires 32 GiB spare on NUMA node " + id +
                                 details() + " MemFree=" + std::to_string(local->free) +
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
struct Allocation {
    EngramHostTable table;
    void* host = nullptr;
    CUdeviceptr base = 0;
    bool reserved = false;
    std::vector<Chunk> chunks;
    void* anonymous = MAP_FAILED;
    int registered_on = -1;
    Allocation* next = nullptr;
};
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
bool release_vmm(Allocation& alloc) noexcept {
    if (!alloc.reserved)
        return true;
    bool done = true;
    for (size_t i = alloc.chunks.size(); i != 0; --i) {
        auto& chunk = alloc.chunks[i - 1];
        const size_t offset = (i - 1) * chunk_size;
        const size_t len = std::min(chunk_size, alloc.table.mapped_bytes - offset);
        if (chunk.mapped && succeeded(cuMemUnmap(alloc.base + offset, len), "cuMemUnmap"))
            chunk.mapped = false;
        if (chunk.owned && succeeded(cuMemRelease(chunk.handle), "cuMemRelease"))
            chunk.owned = false;
        if (chunk.mapped || chunk.owned)
            done = false;
    }
    if (done &&
        succeeded(cuMemAddressFree(alloc.base, alloc.table.mapped_bytes), "cuMemAddressFree"))
        alloc.reserved = false;
    return !alloc.reserved;
}
bool release_anonymous(Allocation& alloc) noexcept {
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
    if (munmap(alloc.anonymous, alloc.table.mapped_bytes + huge_page) == 0)
        return true;
    std::perror("Engram host cleanup failed in munmap");
    return false;
}
std::atomic<Allocation*>& retained() noexcept {
    static std::atomic<Allocation*> head{nullptr};
    return head;
}
void dispose(Allocation* alloc) noexcept {
    if (release_vmm(*alloc) && release_anonymous(*alloc)) {
        delete alloc;
        return;
    }
    auto& head = retained();
    alloc->next = head.load();
    while (!head.compare_exchange_weak(alloc->next, alloc)) {
    }
}
bool allocate_vmm(Allocation& alloc, const Devices& devices, size_t bytes) {
    const int node = attribute(devices.front(), CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID);
    if (node < 0)
        return false;
    alloc.table.numa_node = node;
    for (const int dev : devices)
        if (attribute(dev, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED) != 1 ||
            attribute(dev, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED) != 1)
            return false;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id = node;
    size_t gran = 0;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
            CUDA_SUCCESS ||
        !std::has_single_bit(gran) || gran > chunk_size)
        return false;
    const size_t alignment = std::max(huge_page, gran);
    const size_t extent = round_up(bytes, alignment);
    check_headroom("vmm_reserve", {.bytes = extent, .node = node});
    alloc.table.mapped_bytes = extent;
    alloc.chunks.resize((extent + chunk_size - 1) / chunk_size);
    if (cuMemAddressReserve(&alloc.base, extent, alignment, 0, 0) != CUDA_SUCCESS)
        return false;
    alloc.reserved = true;
    size_t offset = 0;
    for (auto& chunk : alloc.chunks) {
        const size_t len = std::min(chunk_size, extent - offset);
        if (offset != 0)
            check_headroom("vmm_chunk", {.bytes = extent - offset, .node = node});
        if (cuMemCreate(&chunk.handle, len, &prop, 0) != CUDA_SUCCESS)
            return false;
        chunk.owned = true;
        if (cuMemMap(alloc.base + offset, len, 0, chunk.handle, 0) != CUDA_SUCCESS)
            return false;
        chunk.mapped = true;
        offset += len;
    }
    std::array<CUmemAccessDesc, dep_ranks + 1> access{};
    access.front().location = prop.location;
    access.front().flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    for (size_t rank = 0; rank < devices.size(); ++rank) {
        auto& desc = access[rank + 1];
        desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc.location.id = devices[rank];
        desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    if (cuMemSetAccess(alloc.base, extent, access.data(), access.size()) != CUDA_SUCCESS)
        return false;
    alloc.host = reinterpret_cast<void*>(alloc.base);
    alloc.table.packed_rows.fill(alloc.host);
    alloc.table.vmm_alignment_bytes = alignment;
    return true;
}
bool bind_node(const Allocation& alloc) {
    if (alloc.table.numa_node < 0)
        return false;
    constexpr size_t bits = std::numeric_limits<unsigned long>::digits;
    const auto id = static_cast<size_t>(alloc.table.numa_node);
    const auto maxnode = id + 2;
    std::vector<unsigned long> mask((maxnode + bits - 1) / bits);
    mask[id / bits] = 1UL << (id % bits);
    return std::invoke(::syscall, SYS_mbind, alloc.host, alloc.table.mapped_bytes, MPOL_BIND,
                       mask.data(), maxnode, 0UL) == 0;
}
void prefault(void* address, size_t bytes, int node) {
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0)
        throw std::runtime_error("Cannot determine Engram host page size");
    const auto stride = static_cast<size_t>(page);
    auto* base = static_cast<char*>(address);
    for (size_t offset = 0; offset < bytes; offset += chunk_size) {
        const size_t len = std::min(chunk_size, bytes - offset);
        check_headroom("prefault", {.bytes = bytes - offset, .node = node});
        parallel_ranges(len / stride, [=](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i)
                base[offset + (i * stride)] = 0;
        });
    }
}
void allocate_anonymous(Allocation& alloc, const Devices& devices, size_t bytes) {
    for (const int dev : devices)
        if (attribute(dev, CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED) != 1 ||
            attribute(dev, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY) != 1)
            throw std::runtime_error("Engram host registration unavailable on a rank device");
    const size_t extent = round_up(bytes, huge_page);
    check_headroom("mmap", {.bytes = extent});
    alloc.table.mapped_bytes = extent;
    alloc.anonymous = mmap(nullptr, extent + huge_page, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (alloc.anonymous == MAP_FAILED)
        throw std::runtime_error("Cannot map Engram host table");
    const auto address = round_up(reinterpret_cast<uintptr_t>(alloc.anonymous), huge_page);
    alloc.host = reinterpret_cast<void*>(address);
    if (!bind_node(alloc))
        alloc.table.numa_node = -1;
    static_cast<void>(madvise(alloc.host, extent, MADV_HUGEPAGE));
    prefault(alloc.host, extent, alloc.table.numa_node);
    check_headroom("register", {.bytes = 0, .node = alloc.table.numa_node});
    check_cuda(
        cudaHostRegister(alloc.host, extent, cudaHostRegisterMapped | cudaHostRegisterPortable),
        "Register Engram host table");
    alloc.registered_on = devices.front();
    for (size_t rank = 0; rank < devices.size(); ++rank) {
        const DeviceGuard guard(devices[rank]);
        void* alias = nullptr;
        check_cuda(cudaHostGetDevicePointer(&alias, alloc.host, 0), "Map Engram host table");
        alloc.table.packed_rows[rank] = alias;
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
std::shared_ptr<const EngramHostTable> load_engram_host_table(const Devices& devices,
                                                              EngramHostSource source) {
    const size_t rows = source.rows;
    if (rows == 0 || source.values.size() != rows * engram_row_width ||
        source.scales.size() != rows * engram_scale_width)
        throw std::invalid_argument("Invalid Engram host table dimensions");
    const DeviceGuard guard(devices.front());
    if (!retry_engram_host_releases())
        throw std::runtime_error("Previous Engram host cleanup still pending");
    const size_t bytes = rows * sizeof(EngramPackedRow);
    std::shared_ptr<Allocation> alloc(new Allocation(), dispose);
    if (!allocate_vmm(*alloc, devices, bytes)) {
        if (!release_vmm(*alloc))
            throw std::runtime_error("Cannot unwind Engram host VMM allocation");
        allocate_anonymous(*alloc, devices, bytes);
    }
    check_headroom("before_pack", {.bytes = 0, .node = alloc->table.numa_node});
    pack(alloc->host, source);
    check_headroom("after_pack", {.bytes = 0, .node = alloc->table.numa_node});
    auto& table = alloc->table;
    table.total_rows = source.rows;
    table.huge_page_bytes = host_huge_bytes(alloc->host, table.mapped_bytes);
    return {std::move(alloc), &table};
}
}
