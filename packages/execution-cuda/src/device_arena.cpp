#include "sglang/runtime/backend/device_arena.h"

#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/sequence_cache_api.h"

#include <tuple>

namespace sglang::decoder {
namespace {

void check_arena(int32_t status, const SglangErrorV1& error, const char* operation) {
    if (status == cudaErrorInvalidValue && error.message[0] != '\0')
        throw std::invalid_argument(error.message);
    check(static_cast<cudaError_t>(status), error.message[0] != '\0' ? error.message : operation);
}

std::size_t query(SglangCudaArenaV1* owner,
                  int32_t (*operation)(SglangCudaArenaV1*, std::size_t*, SglangErrorV1*),
                  const char* name) {
    std::size_t value = 0;
    SglangErrorV1 error{};
    check_arena(operation(owner, &value, &error), error, name);
    return value;
}

void* allocate(const SglangCudaArenaApiV1& api, SglangCudaArenaV1* owner, std::size_t bytes,
               bool cache) {
    void* pointer = nullptr;
    SglangErrorV1 error{};
    check_arena(api.allocate(owner, bytes, static_cast<int32_t>(cache), &pointer, &error), error,
                "Allocate CUDA arena");
    return pointer;
}

}

DeviceArena::DeviceArena(const SglangCudaArenaApiV1& api, SglangCudaArenaV1* owner)
    : api_(api), owner_(owner) {
}

DeviceArena::~DeviceArena() {
    api_.release_owner(owner_);
}

std::shared_ptr<DeviceArena> DeviceArena::start(int device, double utilization) {
    const auto binding = current_cuda_execution();
    const auto& api = *cuda_execution_api(binding).arena;
    SglangCudaArenaV1* owner = nullptr;
    SglangErrorV1 error{};
    check_arena(api.start(binding.context, device, utilization, &owner, &error), error,
                "Start CUDA arena");
    std::unique_ptr<SglangCudaArenaV1, decltype(api.release_owner)> guard(owner, api.release_owner);
    auto facade = std::unique_ptr<DeviceArena>(new DeviceArena(api, owner));
    std::ignore = guard.release();
    return {std::move(facade)};
}

std::shared_ptr<DeviceArena> DeviceArena::current(int device) {
    const auto binding = current_cuda_execution();
    const auto& api = *cuda_execution_api(binding).arena;
    SglangCudaArenaV1* owner = nullptr;
    SglangErrorV1 error{};
    check_arena(api.current(binding.context, device, &owner, &error), error, "Get CUDA arena");
    std::unique_ptr<SglangCudaArenaV1, decltype(api.release_owner)> guard(owner, api.release_owner);
    auto facade = std::unique_ptr<DeviceArena>(new DeviceArena(api, owner));
    std::ignore = guard.release();
    return {std::move(facade)};
}

bool DeviceArena::active(int device) {
    const auto binding = current_cuda_execution();
    const auto& api = *cuda_execution_api(binding).arena;
    return api.active(binding.context, device) != 0;
}

void DeviceArena::charge_startup_bytes(std::size_t bytes) {
    SglangErrorV1 error{};
    check_arena(api_.charge_startup(owner_, bytes, &error), error, "Charge CUDA arena startup");
}

void DeviceArena::refund_startup_bytes(std::size_t bytes) noexcept {
    api_.refund_startup(owner_, bytes);
}

std::size_t DeviceArena::startup_remaining_bytes() const {
    return query(owner_, api_.startup_remaining, "Measure CUDA arena startup budget");
}

bool DeviceArena::committed() const {
    return api_.committed(owner_) != 0;
}

void DeviceArena::commit(std::size_t cache_bytes) {
    SglangErrorV1 error{};
    check_arena(api_.commit(owner_, cache_bytes, &error), error, "Commit CUDA arena");
}

void DeviceArena::enable_peer_access(int reader) {
    SglangErrorV1 error{};
    check_arena(api_.enable_peer(owner_, reader, &error), error, "Enable CUDA arena peer access");
}

bool DeviceArena::allows_peer_access(int reader) const {
    return api_.allows_peer(owner_, reader) != 0;
}

void* DeviceArena::allocate(std::size_t bytes) {
    return decoder::allocate(api_, owner_, bytes, false);
}

void* DeviceArena::allocate_cache(std::size_t bytes) {
    return decoder::allocate(api_, owner_, bytes, true);
}

void DeviceArena::release(void* pointer) noexcept {
    api_.release(owner_, pointer);
}

cudaError_t DeviceArena::release_after(void* pointer, cudaStream_t stream) noexcept {
    return static_cast<cudaError_t>(api_.release_after(owner_, pointer, stream));
}

void DeviceArena::quarantine() noexcept {
    api_.quarantine(owner_);
}

void DeviceArena::reclaim() {
    SglangErrorV1 error{};
    check_arena(api_.reclaim(owner_, &error), error, "Reclaim CUDA arena");
}

std::size_t DeviceArena::capacity() const {
    return api_.capacity(owner_);
}

std::size_t DeviceArena::budget_bytes() const {
    return api_.budget(owner_);
}

std::size_t DeviceArena::available_bytes() {
    return query(owner_, api_.available, "Measure available CUDA arena bytes");
}

std::size_t DeviceArena::cache_capacity() const {
    return api_.cache_capacity(owner_);
}

std::size_t DeviceArena::cache_available_bytes() {
    return query(owner_, api_.cache_available, "Measure available CUDA arena cache bytes");
}

ArenaAddress DeviceArena::export_address(const void* pointer, std::size_t bytes) const {
    ArenaAddress address{};
    SglangErrorV1 error{};
    check_arena(api_.export_address(owner_, pointer, bytes, &address, &error), error,
                "Export CUDA arena address");
    return address;
}

SglangCacheMemoryV1 DeviceArena::cache_memory() const {
    SglangCacheMemoryV1 memory{};
    api_.cache_memory(owner_, &memory, nullptr);
    return memory;
}

uint64_t DeviceArena::identity() const {
    uint64_t identity = 0;
    api_.cache_memory(owner_, nullptr, &identity);
    return identity;
}

}
