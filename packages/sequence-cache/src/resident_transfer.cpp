#include "sglang/sequence_cache/detail/residency.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <utility>

namespace sglang::cache {
namespace {

std::shared_ptr<void> retain_ref(SglangCacheRefV1 reference, bool retain) {
    if (reference.context == nullptr || reference.retain == nullptr || reference.release == nullptr)
        throw std::invalid_argument("Incomplete sequence-cache resource lifetime");
    if (retain)
        reference.retain(reference.context);
    return {reference.context, reference.release};
}

void check_memory(int code, const SglangErrorV1& error) {
    if (code != 0)
        throw std::runtime_error(error.message);
}

class Exporter {
  public:
    Exporter(TransferStorage& storage, const Memory& memory);
    SglangCacheAddressV1 allocation(const void* base, std::size_t bytes);

  private:
    TransferStorage* storage_;
    const Memory* memory_;
    std::array<std::uintptr_t, 4> bases_{};
};

Exporter::Exporter(TransferStorage& storage, const Memory& memory)
    : storage_(&storage), memory_(&memory) {
    storage_->view.allocations = storage_->allocations.data();
}

SglangCacheAddressV1 Exporter::allocation(const void* base, std::size_t bytes) {
    const auto exported = memory_->export_allocation(base, bytes);
    auto& count = storage_->view.allocation_count;
    auto* const last = bases_.begin() + count;
    const auto* const found = std::find(bases_.begin(), last, exported.base);
    auto index = static_cast<std::uint32_t>(found - bases_.begin());
    if (found == last) {
        if (count >= bases_.size())
            throw std::logic_error("Too many allocations for resident prefix transfer");
        bases_[index] = exported.base;
        storage_->allocations[index] = exported.allocation;
        ++count;
    }
    return {index, exported.offset};
}

void export_pages(TransferStorage& storage, Exporter& exporter, const PrefixSlab& slab, int rank,
                  ResidentPrefixPageRange range, bool draft) {
    const auto view = slab.cache({rank, 0});
    const auto page_count = static_cast<std::size_t>(view.page_count) * slab.layers();
    const auto rows = page_count * view.kv_heads * mxfp8_page_size;
    const auto payload = rows * mxfp8_head_dim;
    const auto scales = rows * mxfp8_groups;
    auto& dest = draft ? storage.view.draft : storage.view.gqa;
    dest = {
        range.begin,
        range.end,
        slab.layers(),
        view.page_count,
        view.kv_heads,
        {
            exporter.allocation(view.key_payload, payload),
            exporter.allocation(view.value_payload, payload),
            exporter.allocation(view.key_scales, scales),
            exporter.allocation(view.value_scales, scales),
        },
        storage.page_map.data(),
        static_cast<std::size_t>(((range.end - 1) / mxfp8_page_size) + 1 -
                                 (range.begin / mxfp8_page_size)),
    };
    if (dest.physical_page_count > storage.page_map.size())
        throw std::logic_error("Resident prefix transfer crosses a chunk boundary");
    for (std::size_t index = 0; index < dest.physical_page_count; ++index)
        storage.page_map[index] = *range.pages[index];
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

Memory::Memory(const SglangCacheMemoryV1& api) : api_(api), owner_(retain_ref(api.owner, true)) {
    if (api.available == nullptr || api.allocate == nullptr || api.deallocate == nullptr ||
        api.quarantine == nullptr || api.export_allocation == nullptr || api.copy == nullptr ||
        api.record_ready == nullptr) {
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

SglangCacheExportV1 Memory::export_allocation(const void* pointer, std::size_t bytes) const {
    SglangCacheExportV1 result{};
    SglangErrorV1 error{};
    check_memory(api_.export_allocation(owner_.get(), pointer, bytes, &result, &error), error);
    return result;
}

void Memory::copy(void* to, const void* from, std::size_t pitch, std::size_t width,
                  std::size_t height, void* stream) const {
    SglangErrorV1 error{};
    check_memory(api_.copy(owner_.get(), to, pitch, from, pitch, width, height, stream, &error),
                 error);
}

std::shared_ptr<void> Memory::record_ready(PrefixDeviceTransfer& transfer) const {
    SglangCacheRefV1 ready{};
    SglangErrorV1 error{};
    check_memory(
        api_.record_ready(owner_.get(), transfer.device, transfer.ready_event, &ready, &error),
        error);
    return retain_ref(ready, false);
}

void pooled_prefix_view(TransferStorage& transfer, const Memory& memory, const PrefixSlab* slab,
                        int rank, ResidentPrefixPageRange range, bool draft,
                        const std::shared_ptr<Checkpoint>& snapshot, int endpoint) {
    Exporter exporter(transfer, memory);
    if (slab != nullptr && range.pages != nullptr && range.end > range.begin)
        export_pages(transfer, exporter, *slab, rank, range, draft);
    if (snapshot) {
        const auto bytes =
            std::accumulate(snapshot->bytes.begin(), snapshot->bytes.end(), std::size_t{0});
        auto address = exporter.allocation(snapshot->data, bytes);
        transfer.view.gdn.end = endpoint;
        for (std::size_t index = 0; index < snapshot->bytes.size(); ++index) {
            transfer.view.gdn.planes[index] = {address, snapshot->bytes[index]};
            address.offset += snapshot->bytes[index];
        }
    }
    transfer.ready = memory.record_ready(transfer.view);
}

}
