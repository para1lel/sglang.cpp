#include "sglang/model_deepseek_v41/detail/engram_host.h"
#include <cuda.h>
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace model = sglang::deepseek_v41;
namespace detail = model::detail;
using model::check_cuda;
constexpr std::array<int, model::dep_ranks> devices{2, 0, 3, 1};
constexpr int caller = 0;
constexpr size_t huge_page = 2UL << 20U;
constexpr unsigned rows = 8193;
constexpr size_t stride = 264;
static_assert(sizeof(model::EngramPackedRow) == stride);

#ifdef MADV_COLLAPSE
constexpr int collapse = MADV_COLLAPSE;
#else
constexpr int collapse = 25;
#endif
constexpr size_t node_count = 4096;
constexpr size_t word_bits = std::numeric_limits<unsigned long>::digits;
using NodeMask = std::array<unsigned long, node_count / word_bits>;

constexpr int unavailable_node = 65535;
enum class Path { vmm, fallback, advice_failure, partial };
enum class Memory {
    system,
    low_global,
    low,
    cached,
    dirty,
    after_map,
    malformed,
    missing,
    overflow,
    unavailable,
};
struct Observation {
    Path path = Path::vmm;
    int requested_node = -1;
    Memory memory = Memory::system;
    int allocation_node = -1;
    bool read_global = false, read_node = false;
    bool advised = false, injected = false, pin_attempted = false, hidden_smaps = false;
    CUdeviceptr base = 0;
    CUmemGenericAllocationHandle handle{};
    size_t extent = 0;
    void* host = nullptr;
    size_t host_bytes = 0;
    std::array<void*, devices.size()> aliases{};
    size_t ranks = 0;
    bool mapped = false, owned = false, reserved = false;
    bool registered = false;
    void* anonymous = MAP_FAILED;
    bool denied = false, alias_failed = false, hold = false, invalid = false;
    unsigned blocked = 0;
};
Observation& observed() noexcept {
    static Observation state;
    return state;
}
bool current(int expected) noexcept {
    int actual = -1;
    return cudaGetDevice(&actual) == cudaSuccess && actual == expected;
}
bool released_vmm() noexcept {
    const auto& state = observed();
    return !state.mapped && !state.owned && !state.reserved;
}
void require(bool ok, const char* reason) {
    if (!ok)
        throw std::runtime_error(reason);
}
void driver(CUresult result, const char* operation) {
    if (result == CUDA_SUCCESS)
        return;
    const char* name = nullptr;
    static_cast<void>(cuGetErrorName(result, &name));
    throw std::runtime_error(std::string(operation) + ": " + (name != nullptr ? name : "unknown"));
}
std::string node_info(int node, Memory memory) {
    const auto prefix = "Node " + std::to_string(node) + " ";
    std::string free = "67108864 kB";
    std::string inactive = "0 kB";
    if (memory == Memory::low)
        free = "33558527 kB";
    if (memory == Memory::after_map && observed().mapped)
        free = "33554431 kB";
    if (memory == Memory::cached || memory == Memory::dirty) {
        free = "1048576 kB";
        inactive = observed().path == Path::vmm ? "67108864 kB" : "33558528 kB";
        if (memory == Memory::dirty)
            inactive = "33554432 kB";
    }
    if (memory == Memory::malformed)
        inactive = "67108864 MB";
    if (memory == Memory::overflow)
        inactive = "18014398509481984 kB";
    auto text = prefix + "MemFree:    " + free + "\n" + prefix + "Inactive(file): " + inactive +
                "\n" + prefix + "Dirty: 524288 kB\n";
    if (memory != Memory::missing)
        text += prefix + "Writeback: 524288 kB\n";
    return text;
}
}

extern "C" {
using Open = std::filebuf*(std::filebuf*, const char*, std::ios::openmode);
Open real_open asm("__real__ZNSt13basic_filebufIcSt11char_traitsIcEE4openEPKcSt13_Ios_Openmode");
Open open_file asm("__wrap__ZNSt13basic_filebufIcSt11char_traitsIcEE4openEPKcSt13_Ios_Openmode");
decltype(cuMemAddressReserve) real_reserve asm("__real_cuMemAddressReserve");
decltype(cuMemAddressReserve) reserve_address asm("__wrap_cuMemAddressReserve");
decltype(cuDeviceGetAttribute) real_attribute asm("__real_cuDeviceGetAttribute");
decltype(cuDeviceGetAttribute) get_attribute asm("__wrap_cuDeviceGetAttribute");
decltype(cuMemMap) real_map asm("__real_cuMemMap");
decltype(cuMemMap) map_chunk asm("__wrap_cuMemMap");
decltype(cuMemSetAccess) real_access asm("__real_cuMemSetAccess");
decltype(cuMemSetAccess) set_access asm("__wrap_cuMemSetAccess");
decltype(cuMemUnmap) real_unmap asm("__real_cuMemUnmap");
decltype(cuMemUnmap) unmap_chunk asm("__wrap_cuMemUnmap");
decltype(cuMemRelease) real_release asm("__real_cuMemRelease");
decltype(cuMemRelease) release_chunk asm("__wrap_cuMemRelease");
decltype(cuMemAddressFree) real_free asm("__real_cuMemAddressFree");
decltype(cuMemAddressFree) free_address asm("__wrap_cuMemAddressFree");
decltype(cudaHostRegister) real_register asm("__real_cudaHostRegister");
decltype(cudaHostRegister) register_host asm("__wrap_cudaHostRegister");
using AliasLookup = cudaError_t(void**, void*, unsigned);
AliasLookup real_alias asm("__real_cudaHostGetDevicePointer");
AliasLookup get_alias asm("__wrap_cudaHostGetDevicePointer");
decltype(cudaHostUnregister) real_unregister asm("__real_cudaHostUnregister");
decltype(cudaHostUnregister) unregister_host asm("__wrap_cudaHostUnregister");
decltype(mmap) real_mmap asm("__real_mmap");
decltype(mmap) map_host asm("__wrap_mmap");
decltype(madvise) real_advise asm("__real_madvise");
decltype(madvise) advise_host asm("__wrap_madvise");
decltype(munmap) real_munmap asm("__real_munmap");
decltype(munmap) unmap_host asm("__wrap_munmap");

std::filebuf* open_file(std::filebuf* file, const char* name, std::ios::openmode mode) {
    auto& s = observed();
    const std::string_view path = name;
    constexpr std::string_view nodes = "/sys/devices/system/node/node";
    if (s.path == Path::advice_failure && path == "/proc/self/smaps") {
        s.hidden_smaps = true;
        return nullptr;
    }
    if (s.memory == Memory::system || (path != "/proc/meminfo" && !path.starts_with(nodes)))
        return real_open(file, name, mode);
    std::string text;
    if (path == "/proc/meminfo") {
        s.read_global = true;
        text = s.memory == Memory::low_global ? "MemAvailable: 33558527 kB\n"
                                              : "MemAvailable: 268435456 kB\n";
    } else {
        require(path == std::string(nodes) + std::to_string(s.allocation_node) + "/meminfo",
                "read headroom for the wrong NUMA node");
        s.read_node = true;
        if (s.memory == Memory::unavailable)
            return nullptr;
        text = node_info(s.allocation_node, s.memory);
    }
    const std::unique_ptr<FILE, decltype(&std::fclose)> input(std::tmpfile(), std::fclose);
    require(input && std::fwrite(text.data(), 1, text.size(), input.get()) == text.size() &&
                std::fflush(input.get()) == 0,
            "cannot prepare memory information");
    const auto source = "/proc/self/fd/" + std::to_string(fileno(input.get()));
    return real_open(file, source.c_str(), mode);
}
CUresult get_attribute(int* value, CUdevice_attribute attr, CUdevice device) {
    auto& s = observed();
    if (device == devices.front() && attr == CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID) {
        if (s.requested_node >= 0)
            *value = s.requested_node;
        else if (const auto result = real_attribute(value, attr, device); result != CUDA_SUCCESS)
            return result;
        s.allocation_node = *value;
        return CUDA_SUCCESS;
    }
    if (s.requested_node >= 0 && device == devices.front() &&
        attr == CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED) {
        s.denied = true;
        *value = 0;
        return CUDA_SUCCESS;
    }
    return real_attribute(value, attr, device);
}
CUresult reserve_address(CUdeviceptr* ptr, size_t size, size_t alignment, CUdeviceptr address,
                         unsigned long long flags) {
    auto& s = observed();
    const auto result = real_reserve(ptr, size, alignment, address, flags);
    if (result == CUDA_SUCCESS) {
        if (!released_vmm())
            s.invalid = true;
        s.base = *ptr;
        s.extent = size;
        s.reserved = true;
    }
    return result;
}

CUresult map_chunk(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle,
                   unsigned long long flags) {
    auto& s = observed();
    if (s.owned || !s.reserved || ptr != s.base || size != s.extent)
        s.invalid = true;
    s.handle = handle;
    s.owned = true;
    if (s.path == Path::partial) {
        s.denied = true;
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    const auto result = real_map(ptr, size, offset, handle, flags);
    s.mapped = result == CUDA_SUCCESS;
    return result;
}
CUresult set_access(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc, size_t count) {
    auto& s = observed();
    if (!s.mapped || ptr != s.base || size != s.extent)
        s.invalid = true;
    if (s.path == Path::fallback || s.path == Path::advice_failure) {
        s.denied = true;
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    return real_access(ptr, size, desc, count);
}
CUresult unmap_chunk(CUdeviceptr ptr, size_t size) {
    auto& s = observed();
    if (!s.mapped || ptr != s.base || size != s.extent)
        s.invalid = true;
    if (s.hold) {
        ++s.blocked;
        return CUDA_ERROR_NOT_PERMITTED;
    }
    const auto result = real_unmap(ptr, size);
    if (result == CUDA_SUCCESS)
        s.mapped = false;
    return result;
}
CUresult release_chunk(CUmemGenericAllocationHandle handle) {
    auto& s = observed();
    if (!s.owned || s.handle != handle)
        s.invalid = true;
    const auto result = real_release(handle);
    if (result == CUDA_SUCCESS)
        s.owned = false;
    return result;
}
CUresult free_address(CUdeviceptr ptr, size_t size) {
    auto& s = observed();
    if (!s.reserved || s.mapped || ptr != s.base || size != s.extent)
        s.invalid = true;
    const auto result = real_free(ptr, size);
    if (result == CUDA_SUCCESS)
        s.reserved = false;
    return result;
}
void* map_host(void* ptr, size_t size, int prot, int flags, int fd, off_t offset) noexcept {
    auto& s = observed();
    auto* region = real_mmap(ptr, size, prot, flags, fd, offset);
    if (region != MAP_FAILED && s.denied && size > huge_page) {
        if (s.anonymous != MAP_FAILED || !released_vmm())
            s.invalid = true;
        s.anonymous = region;
        s.host_bytes = size - huge_page;
    }
    return region;
}
int advise_host(void* ptr, size_t size, int advice) noexcept {
    auto& s = observed();
    if (advice == collapse) {
        s.invalid = true;
        errno = EINVAL;
        return -1;
    }
    if (advice != MADV_HUGEPAGE)
        return real_advise(ptr, size, advice);
    const auto offset = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(s.anonymous);
    if (s.advised || s.pin_attempted || offset >= huge_page || s.host_bytes != size)
        s.invalid = true;
    s.host = ptr;
    s.advised = true;
    if (s.path == Path::advice_failure) {
        s.injected = true;
        errno = EAGAIN;
        return -1;
    }
    return real_advise(ptr, size, advice);
}
cudaError_t register_host(void* ptr, size_t size, unsigned flags) {
    auto& s = observed();
    s.pin_attempted = true;
    const auto page = sysconf(_SC_PAGESIZE);
    require(page > 0 && size % static_cast<size_t>(page) == 0, "invalid prefault granularity");
    std::vector<unsigned char> resident(size / static_cast<size_t>(page));
    require(s.advised && s.host == ptr && s.host_bytes == size &&
                mincore(ptr, size, resident.data()) == 0 &&
                std::ranges::all_of(resident, [](unsigned char bit) { return (bit & 1U) != 0; }),
            "missing MADV_HUGEPAGE or prefault before registration");
    constexpr unsigned required = cudaHostRegisterMapped | cudaHostRegisterPortable;
    if (!released_vmm() || !current(devices.front()) || (flags & required) != required)
        s.invalid = true;
    const auto result = real_register(ptr, size, flags);
    s.registered = result == cudaSuccess;
    return result;
}
cudaError_t get_alias(void** alias, void* host, unsigned flags) {
    auto& s = observed();
    if (!s.registered || host != s.host || s.ranks >= devices.size() || !current(devices[s.ranks]))
        s.invalid = true;
    if (s.path == Path::partial && s.ranks == 2) {
        s.alias_failed = true;
        return cudaErrorNotSupported;
    }
    const auto result = real_alias(alias, host, flags);
    if (result == cudaSuccess && s.ranks < devices.size())
        s.aliases[s.ranks++] = *alias;
    return result;
}
cudaError_t unregister_host(void* host) {
    auto& s = observed();
    if (!s.registered || host != s.host || !current(devices.front()))
        s.invalid = true;
    if (s.hold) {
        ++s.blocked;
        return cudaErrorNotSupported;
    }
    const auto result = real_unregister(host);
    if (result == cudaSuccess)
        s.registered = false;
    return result;
}
int unmap_host(void* ptr, size_t size) noexcept {
    auto& s = observed();
    if (s.anonymous == MAP_FAILED)
        return real_munmap(ptr, size);
    if (s.registered || ptr != s.anonymous || size != s.host_bytes + huge_page)
        s.invalid = true;
    if (s.memory == Memory::low && s.host != nullptr && !s.pin_attempted) {
        unsigned char resident = 0;
        if (mincore(s.host, 1, &resident) != 0 || (resident & 1U) != 0)
            s.invalid = true;
    }
    const int result = real_munmap(ptr, size);
    if (result == 0) {
        unsigned char resident = 0;
        if (mincore(ptr, 1, &resident) != -1 || errno != ENOMEM)
            s.invalid = true;
        s.anonymous = MAP_FAILED;
    }
    return result;
}
}

namespace {
constexpr char copy_rows[] = R"ptx(
.version 8.7
.target sm_100
.address_size 64
.visible .entry copy_rows(.param .u64 source, .param .u64 output) {
    .reg .b32 r<3>;
    .reg .b64 d<4>;
    ld.param.u64 d0, [source];
    ld.param.u64 d1, [output];
    mov.u32 r0, %ctaid.x;
    mov.u32 r1, %tid.x;
    mad.lo.u32 r2, r0, 33, r1;
    mul.wide.u32 d2, r2, 8;
    add.u64 d0, d0, d2;
    add.u64 d1, d1, d2;
    ld.global.u64 d3, [d0];
    st.global.u64 [d1], d3;
    ret;
}
)ptx";
void read_alias(const void* alias, std::string_view expected) {
    CUmodule module = nullptr;
    driver(cuModuleLoadData(&module, copy_rows), "cuModuleLoadData");
    std::unique_ptr<CUmod_st, decltype(&cuModuleUnload)> code(module, cuModuleUnload);
    CUfunction kernel = nullptr;
    driver(cuModuleGetFunction(&kernel, module, "copy_rows"), "cuModuleGetFunction");
    void* output = nullptr;
    check_cuda(cudaMalloc(&output, expected.size()));
    std::unique_ptr<void, decltype(&cudaFree)> buffer(output, cudaFree);
    auto input = reinterpret_cast<CUdeviceptr>(alias);
    std::array<void*, 2> args{&input, static_cast<void*>(&output)};
    std::string actual(expected.size(), '\0');
    driver(cuLaunchKernel(kernel, rows, 1, 1, 33, 1, 1, 0, nullptr, args.data(), nullptr),
           "copy_rows");
    check_cuda(cudaMemcpy(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost));
    check_cuda(cudaFree(buffer.release()));
    driver(cuModuleUnload(code.release()), "cuModuleUnload");
    require(actual == expected, "GPU read disagrees with interleaved values and scales");
}
std::string packed_rows() {
    std::string expected(rows * stride, '\0');
    uint32_t seed = 41;
    for (auto& byte : expected) {
        seed = (1664525U * seed) + 1013904223U;
        byte = static_cast<char>(seed >> 24U);
    }
    return expected;
}
auto load(std::string_view packed) {
    constexpr size_t width = 256;
    constexpr size_t scale_width = stride - width;
    std::string values;
    std::string scales;
    values.reserve(rows * width);
    scales.reserve(rows * scale_width);
    for (size_t start = 0; start < packed.size(); start += stride) {
        values.append(packed.substr(start, width));
        scales.append(packed.substr(start + width, scale_width));
    }
    return detail::load_engram_host_table(devices, {rows, values, scales});
}
void check_vmm(const detail::EngramHostTable& table) {
    const auto& s = observed();
    require(s.mapped && s.owned && s.reserved && s.anonymous == MAP_FAILED,
            "missing live VMM backing");
    CUmemAllocationProp prop{};
    driver(cuMemGetAllocationPropertiesFromHandle(&prop, s.handle), "VMM allocation properties");
    int node = -1;
    driver(cuDeviceGetAttribute(&node, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, devices.front()),
           "host NUMA ID");
    require(node >= 0 && prop.type == CU_MEM_ALLOCATION_TYPE_PINNED &&
                prop.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA && prop.location.id == node &&
                table.numa_node == node,
            "VMM backing is not pinned to the local host NUMA node");
    size_t granularity = 0;
    driver(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
           "VMM granularity");
    const auto alignment = std::max(huge_page, granularity);
    require(table.vmm_alignment_bytes == alignment && s.base % alignment == 0 &&
                table.mapped_bytes == s.extent && s.extent % alignment == 0,
            "VMM address or extent disagrees with driver granularity");
    for (size_t rank = 0; rank < devices.size(); ++rank) {
        const CUmemLocation location{CU_MEM_LOCATION_TYPE_DEVICE, {devices[rank]}};
        unsigned long long flags = 0;
        driver(cuMemGetAccess(&flags, &location, s.base), "GPU access to VMM mapping");
        require(flags == CU_MEM_ACCESS_FLAGS_PROT_READWRITE &&
                    reinterpret_cast<CUdeviceptr>(table.packed_rows[rank]) == s.base,
                "missing shared read/write VMM alias");
    }
}
NodeMask single_node(size_t node) {
    NodeMask mask{};
    mask[node / word_bits] = 1UL << (node % word_bits);
    return mask;
}
void check_binding(const detail::EngramHostTable& table) {
    const auto& s = observed();
    require(table.numa_node == s.requested_node, "fallback did not report the allowed NUMA node");
    const auto expected = single_node(static_cast<size_t>(s.requested_node));
    for (size_t offset = 0; offset < s.host_bytes; offset += huge_page) {
        auto* address = static_cast<char*>(s.host) + offset;
        int mode = -1;
        NodeMask actual{};
        require(std::invoke(::syscall, SYS_get_mempolicy, &mode, actual.data(), node_count, address,
                            MPOL_F_ADDR) == 0,
                "cannot read fallback NUMA policy");
        require(mode == MPOL_BIND && actual == expected, "fallback has the wrong NUMA policy");
    }
    std::cout << "fallback MPOL_BIND node=" << table.numa_node << '\n';
}
void check_fallback(const detail::EngramHostTable& table) {
    const auto& s = observed();
    require(s.denied && released_vmm(), "failed VMM setup was not unwound before fallback");
    require(s.registered && s.anonymous != MAP_FAILED && s.ranks == devices.size(),
            "missing registered region");
    if (s.path == Path::advice_failure) {
        require(s.injected, "MADV_HUGEPAGE fault was not injected");
        require(s.hidden_smaps && table.huge_page_bytes == 0, "claimed unobserved huge pages");
    }
    if (s.requested_node == unavailable_node)
        require(table.numa_node == -1 && !s.read_node, "failed bind retained a node constraint");
    else if (s.requested_node >= 0)
        check_binding(table);
    const auto address = reinterpret_cast<uintptr_t>(s.host);
    require(table.vmm_alignment_bytes == 0 && table.mapped_bytes == s.host_bytes &&
                s.host_bytes % huge_page == 0 && address % huge_page == 0,
            "anonymous backing alignment or extent mismatch");
    for (size_t rank = 0; rank < devices.size(); ++rank)
        require(table.packed_rows[rank] == s.aliases[rank], "wrong registered GPU alias");
}
void check_released() {
    const auto& s = observed();
    require(released_vmm() && !s.registered && s.anonymous == MAP_FAILED,
            "mapping resources still live");
    require(!s.invalid && current(caller), "invalid mapping transition or device change");
    require(detail::retry_engram_host_releases(), "unexpected pending release");
}
void check_deferred() {
    auto& s = observed();
    require(s.blocked == 1 && current(caller), "last owner did not attempt teardown");
    require(!detail::retry_engram_host_releases(), "failed retry reported successful teardown");
    require(s.blocked == 2 && !s.invalid && current(caller), "retry lost resource or context");
    if (s.path == Path::vmm)
        require(s.mapped && s.reserved, "freed reservation before successful unmap");
    else
        require(s.registered && s.anonymous != MAP_FAILED, "unmapped memory while registered");
    s.hold = false;
    require(detail::retry_engram_host_releases(), "deferred cleanup failed after clearing fault");
}
void shared_release(Path path, std::string_view expected, bool defer, int node = -1,
                    Memory memory = Memory::system) {
    observed() = {.path = path, .requested_node = node, .memory = memory};
    auto owner = load(expected);
    if (memory != Memory::system)
        require(observed().read_global && observed().read_node == (node != unavailable_node),
                "wrong headroom checks for the selected memory policy");
    const std::weak_ptr weak(owner);
    require(owner && current(caller), "load failed to publish a table or restore caller device");
    std::array<model::RankWeights, devices.size()> ranks{};
    for (auto& rank : ranks)
        rank.engram_host_.front() = owner;
    owner.reset();
    for (size_t i = 1; i < ranks.size(); ++i)
        ranks[i].engram_host_.front().reset();
    auto& last = ranks.front().engram_host_.front();
    require(!weak.expired() && !observed().invalid, "mapping lost before final rank release");
    require(last->total_rows == rows && last->mapped_bytes >= expected.size() &&
                last->huge_page_bytes <= last->mapped_bytes,
            "invalid table dimensions or page coverage");
    if (path == Path::vmm)
        check_vmm(*last);
    else
        check_fallback(*last);
    if (!defer) {
        for (size_t rank = 0; rank < devices.size(); ++rank) {
            const model::DeviceGuard guard(devices[rank]);
            read_alias(last->packed_rows[rank], expected);
        }
        const auto* backing = path == Path::vmm ? "cumem_host_numa" : "mmap_thp_pinned";
        std::cout << backing << " rows=" << rows << " aliases=" << devices.size()
                  << " mapped_bytes=" << last->mapped_bytes
                  << " huge_page_bytes=" << last->huge_page_bytes;
        if (path != Path::vmm)
            std::cout << " madv_hugepage=1 injected_eagain=" << observed().injected
                      << " smaps_unavailable=" << observed().hidden_smaps;
        std::cout << '\n';
    }
    observed().hold = defer;
    last.reset();
    require(weak.expired(), "owner survived final rank release");
    if (defer)
        check_deferred();
    check_released();
}
void refused_memory(std::string_view expected, Memory memory, int node = -1) {
    auto& s = observed();
    s = {.path = node < 0 ? Path::vmm : Path::fallback, .requested_node = node, .memory = memory};
    try {
        static_cast<void>(load(expected));
    } catch (const std::runtime_error& error) {
        const std::string_view message = error.what();
        const bool global = memory == Memory::low_global;
        const auto id = std::to_string(s.allocation_node);
        const auto field = global ? "MemAvailable" : "NUMA node " + id;
        const bool shortage = global || memory == Memory::low || memory == Memory::dirty ||
                              memory == Memory::after_map;
        require(s.read_global && (global || s.read_node) && message.contains(field) &&
                    message.contains(shortage ? "32 GiB spare" : "Cannot verify"),
                "wrong memory rejection");
        require((s.base != 0) == (memory == Memory::after_map) && !s.pin_attempted &&
                    s.denied == (node >= 0),
                "rejected memory at the wrong allocation boundary");
        check_released();
        return;
    }
    throw std::runtime_error("published a table with insufficient or invalid node headroom");
}
void allowed_nodes(std::string_view expected) {
    NodeMask allowed{};
    if (std::invoke(::syscall, SYS_get_mempolicy, nullptr, allowed.data(), node_count, nullptr,
                    MPOL_F_MEMS_ALLOWED) != 0) {
        const int error = errno;
        require(error == EPERM || error == EACCES || error == ENOSYS,
                "cannot enumerate allowed NUMA nodes");
        std::cout << "NUMA policy unavailable get_mempolicy errno=" << error << '\n';
        return;
    }
    unsigned tested = 0;
    for (size_t node = 0; node < node_count && tested < 2; ++node) {
        if ((allowed[node / word_bits] & (1UL << (node % word_bits))) == 0)
            continue;
        auto* probe =
            mmap(nullptr, huge_page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(probe != MAP_FAILED, "cannot allocate NUMA control region");
        const auto mask = single_node(node);
        const auto result = std::invoke(::syscall, SYS_mbind, probe, huge_page, MPOL_BIND,
                                        mask.data(), node_count, 0UL);
        const int error = errno;
        require(munmap(probe, huge_page) == 0, "cannot release NUMA control region");
        if (result != 0) {
            require(error == EPERM || error == EACCES || error == ENOSYS || error == EINVAL,
                    "unexpected NUMA control bind failure");
            std::cout << "NUMA binding unavailable node=" << node << " errno=" << error << '\n';
            continue;
        }
        refused_memory(expected, Memory::low, static_cast<int>(node));
        shared_release(Path::fallback, expected, false, static_cast<int>(node), Memory::cached);
        ++tested;
    }
    std::cout << "NUMA bindings checked=" << tested << '\n';
}
void partial_setup(std::string_view expected) {
    observed() = {.path = Path::partial};
    try {
        static_cast<void>(load(expected));
    } catch (const std::runtime_error& error) {
        const auto& s = observed();
        require(s.denied && s.alias_failed && s.ranks == 2 &&
                    std::string_view(error.what()).starts_with("Map Engram host table"),
                "partial allocation failed at the wrong boundary");
        check_released();
        return;
    }
    throw std::runtime_error("published an incomplete set of mapped aliases");
}
}

int main(int argc, char* const* argv) {
    try {
        require(argc == 2 && std::string_view(argv[1]) == "--lmcache-disable",
                "usage: engram_host_mapping --lmcache-disable");
        driver(cuInit(0), "cuInit");
        for (const auto device : devices)
            check_cuda(cudaSetDevice(device));
        check_cuda(cudaSetDevice(caller));
        const auto expected = packed_rows();
        for (const auto path : {Path::vmm, Path::fallback}) {
            shared_release(path, expected, false);
            shared_release(path, expected, true);
        }
        shared_release(Path::advice_failure, expected, false);
        constexpr std::array rejected{
            Memory::low_global, Memory::low,     Memory::dirty,    Memory::after_map,
            Memory::malformed,  Memory::missing, Memory::overflow, Memory::unavailable,
        };
        for (const auto memory : rejected)
            refused_memory(expected, memory);
        shared_release(Path::vmm, expected, false, -1, Memory::cached);
        shared_release(Path::fallback, expected, false, unavailable_node, Memory::low);
        allowed_nodes(expected);
        partial_setup(expected);
        for (const auto device : devices) {
            check_cuda(cudaSetDevice(device));
            check_cuda(cudaDeviceReset());
        }
        std::cout << "engram_host_mapping passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "engram_host_mapping: " << error.what() << '\n';
        return 1;
    }
}
