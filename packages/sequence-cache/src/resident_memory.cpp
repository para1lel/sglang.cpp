#include "sglang/sequence_cache/detail/residency.h"

#include <limits>
#include <utility>

namespace sglang::cache {
namespace {

std::shared_ptr<void> retain_ref(SglangCacheRefV1 reference) {
    if (reference.context == nullptr || reference.retain == nullptr || reference.release == nullptr)
        throw std::invalid_argument("Incomplete sequence-cache resource lifetime");
    reference.retain(reference.context);
    return {reference.context, reference.release};
}

void check_memory(int code, const SglangErrorV1& error) {
    if (code != 0)
        throw std::runtime_error(error.message);
}

}

CapacityError::CapacityError(const char* message, bool retryable)
    : std::runtime_error(message), retryable(retryable) {
}

Checkpoint::Checkpoint(std::byte* pointer, const std::array<std::size_t, 4>& parts,
                       std::shared_ptr<void> storage)
    : data(pointer), bytes(parts), storage(std::move(storage)) {
}

PoolRank::PoolRank(const SglangCachePoolRankV1& rank)
    : memory(rank.memory), kv_heads(rank.kv_heads) {
    if (kv_heads <= 0 || kv_heads > 128)
        throw std::invalid_argument("Invalid sequence-cache KV heads");
    std::size_t total = 255;
    for (std::size_t index = 0; index < checkpoint_bytes.size(); ++index) {
        const auto bytes = rank.checkpoint_bytes[index];
        if (bytes == 0 || bytes > std::numeric_limits<std::size_t>::max() - total)
            throw std::invalid_argument("Invalid sequence-cache checkpoint plane size");
        checkpoint_bytes[index] = bytes;
        total += bytes;
    }
}

Memory::Memory(const SglangCacheMemoryV1& api) : api_(api), owner_(retain_ref(api.owner)) {
    if (api.available == nullptr || api.allocate == nullptr || api.deallocate == nullptr ||
        api.quarantine == nullptr || api.copy == nullptr) {
        throw std::invalid_argument("Incomplete sequence-cache memory table");
    }
}

std::size_t Memory::available() const {
    std::uint64_t bytes = 0;
    SglangErrorV1 error{};
    check_memory(api_.available(owner_.get(), &bytes, &error), error);
    return static_cast<std::size_t>(bytes);
}

void* Memory::allocate(std::size_t bytes) const {
    void* pointer = nullptr;
    SglangErrorV1 error{};
    check_memory(api_.allocate(owner_.get(), bytes, &pointer, &error), error);
    if (pointer == nullptr)
        throw std::runtime_error("Sequence-cache memory returned an empty allocation");
    return pointer;
}

void Memory::deallocate(void* pointer) const noexcept {
    api_.deallocate(owner_.get(), pointer);
}

void Memory::quarantine() const noexcept {
    api_.quarantine(owner_.get());
}

void Memory::copy(void* to, const void* from, std::size_t pitch, std::size_t width,
                  std::size_t height, void* stream) const {
    SglangErrorV1 error{};
    check_memory(api_.copy(owner_.get(), to, pitch, from, pitch, width, height, stream, &error),
                 error);
}

}
