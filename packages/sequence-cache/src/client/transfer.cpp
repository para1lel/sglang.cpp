#include "sglang/runtime/cache/prefix_payload.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sglang::decoder {
namespace {

struct TransferOwner {
    explicit TransferOwner(const PrefixDeviceTransfer& transfer);
    std::atomic_size_t references{1};
    std::vector<SglangCacheAllocationV1> allocations;
    std::array<std::vector<int32_t>, 2> maps;
    std::array<int, prefix_prefill_retention_limit> endpoints;
    std::shared_ptr<void> ready;
    std::shared_ptr<const void> store;
    std::shared_ptr<PrefixPrefillSnapshot> snapshot;
    std::shared_ptr<bool> attention_only;
    void* attention_only_context;
    void (*attention_only_callback)(void*);
};

TransferOwner::TransferOwner(const PrefixDeviceTransfer& transfer)
    : allocations(transfer.transfer.allocations.size()),
      maps{transfer.layout.gqa.physical_pages, transfer.layout.draft.physical_pages},
      endpoints(transfer.retention_endpoints), ready(transfer.ready), store(transfer.store_owner),
      snapshot(transfer.restore_snapshot), attention_only(transfer.attention_only_restore),
      attention_only_context(transfer.attention_only_context),
      attention_only_callback(transfer.attention_only_callback) {
    for (std::size_t index = 0; index < allocations.size(); ++index) {
        const auto& source = transfer.transfer.allocations[index];
        auto& allocation = allocations[index];
        std::ranges::copy(source.handle, allocation.handle);
        allocation.bytes = source.bytes;
    }
}

void retain(void* context) {
    static_cast<TransferOwner*>(context)->references.fetch_add(1, std::memory_order_relaxed);
}

void release(void* context) {
    auto* owner = static_cast<TransferOwner*>(context);
    if (owner->references.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete owner;
}

void attention_only(void* context) {
    const auto& owner = *static_cast<TransferOwner*>(context);
    if (owner.attention_only != nullptr)
        *owner.attention_only = true;
    if (owner.attention_only_callback != nullptr)
        owner.attention_only_callback(owner.attention_only_context);
}

SglangCacheMxfp8V1 export_mxfp8(const PrefixDeviceMxfp8& source,
                                const std::vector<int32_t>& pages) {
    SglangCacheMxfp8V1 result{
        source.begin,    source.end, source.layers, source.page_count,
        source.kv_heads, {},         pages.data(),  pages.size(),
    };
    for (std::size_t layer = 0; layer < source.planes.size(); ++layer) {
        const auto& address = source.planes[layer];
        result.planes[layer] = {address.allocation, address.offset};
    }
    return result;
}

PrefixDeviceMxfp8 import_mxfp8(const SglangCacheMxfp8V1& source) {
    PrefixDeviceMxfp8 result;
    result.begin = source.begin;
    result.end = source.end;
    result.layers = source.layers;
    result.page_count = source.page_count;
    result.kv_heads = source.kv_heads;
    for (std::size_t plane = 0; plane < result.planes.size(); ++plane) {
        const auto& address = source.planes[plane];
        result.planes[plane] = {address.allocation, address.offset};
    }
    if (source.physical_page_count != 0) {
        if (source.physical_pages == nullptr)
            throw std::invalid_argument("Missing sequence-cache physical pages");
        result.physical_pages.assign(source.physical_pages,
                                     source.physical_pages + source.physical_page_count);
    }
    return result;
}

}

SequenceCacheTransfer::SequenceCacheTransfer(const PrefixDeviceTransfer& source) {
    if (source.retention_endpoint_count < 0 ||
        source.retention_endpoint_count > prefix_prefill_retention_limit) {
        throw std::invalid_argument("Invalid sequence-cache retention endpoint count");
    }
    auto owner = std::make_unique<TransferOwner>(source);
    std::ranges::copy(source.transfer.device, view_.device);
    std::ranges::copy(source.transfer.ready_event, view_.ready_event);
    view_.allocations = owner->allocations.data();
    view_.allocation_count = owner->allocations.size();
    view_.gqa = export_mxfp8(source.layout.gqa, owner->maps[0]);
    view_.draft = export_mxfp8(source.layout.draft, owner->maps[1]);
    view_.gdn.end = source.layout.gdn.end;
    for (std::size_t plane = 0; plane < source.layout.gdn.planes.size(); ++plane) {
        const auto& span = source.layout.gdn.planes[plane];
        view_.gdn.planes[plane] = {{span.address.allocation, span.address.offset}, span.bytes};
    }
    view_.prefill_checkpoint = static_cast<int32_t>(source.prefill_checkpoint);
    view_.retention_endpoints = owner->endpoints.data();
    view_.retention_endpoint_count = source.retention_endpoint_count;
    view_.retention_requires_draft = static_cast<int32_t>(source.retention_requires_draft);
    if (owner->attention_only || (owner->attention_only_callback != nullptr)) {
        view_.restore_context = owner.get();
        view_.attention_only = attention_only;
    }
    view_.owner = {owner.release(), retain, release};
}

SequenceCacheTransfer::~SequenceCacheTransfer() {
    if (view_.owner.context != nullptr)
        view_.owner.release(view_.owner.context);
}

SequenceCacheTransfer::SequenceCacheTransfer(SequenceCacheTransfer&& other) noexcept
    : view_(std::exchange(other.view_, {})) {
}

SequenceCacheTransfer& SequenceCacheTransfer::operator=(SequenceCacheTransfer&& other) noexcept {
    if (this != &other) {
        if (view_.owner.context != nullptr)
            view_.owner.release(view_.owner.context);
        view_ = std::exchange(other.view_, {});
    }
    return *this;
}

const SglangCacheTransferV1& SequenceCacheTransfer::view() const noexcept {
    return view_;
}

PrefixDeviceTransfer import_sequence_cache_transfer(const SglangCacheTransferV1& source) {
    const auto& owner = source.owner;
    if ((owner.context != nullptr && (owner.retain == nullptr || owner.release == nullptr)) ||
        (source.allocation_count != 0 && source.allocations == nullptr) ||
        source.retention_endpoint_count > prefix_prefill_retention_limit ||
        (source.retention_endpoint_count != 0 && source.retention_endpoints == nullptr)) {
        throw std::invalid_argument("Incomplete sequence-cache transfer");
    }
    PrefixDeviceTransfer result;
    if (owner.context != nullptr) {
        owner.retain(owner.context);
        result.ready = {owner.context, owner.release};
    }
    std::ranges::copy(source.device, result.transfer.device.begin());
    std::ranges::copy(source.ready_event, result.transfer.ready_event.begin());
    result.transfer.allocations.resize(source.allocation_count);
    for (std::size_t index = 0; index < source.allocation_count; ++index) {
        const auto& item = source.allocations[index];
        auto& allocation = result.transfer.allocations[index];
        std::ranges::copy(item.handle, allocation.handle.begin());
        allocation.bytes = item.bytes;
    }
    result.layout.gqa = import_mxfp8(source.gqa);
    result.layout.draft = import_mxfp8(source.draft);
    result.layout.gdn.end = source.gdn.end;
    for (std::size_t plane = 0; plane < result.layout.gdn.planes.size(); ++plane) {
        const auto& span = source.gdn.planes[plane];
        result.layout.gdn.planes[plane] = {
            {span.address.allocation, span.address.offset},
            span.bytes,
        };
    }
    result.prefill_checkpoint = source.prefill_checkpoint != 0;
    if (source.attention_only != nullptr) {
        result.attention_only_restore = std::make_shared<bool>(false);
        result.attention_only_context = source.restore_context;
        result.attention_only_callback = source.attention_only;
    }
    if (source.retention_endpoint_count > 0) {
        std::copy_n(source.retention_endpoints, source.retention_endpoint_count,
                    result.retention_endpoints.begin());
    }
    result.retention_endpoint_count = static_cast<int>(source.retention_endpoint_count);
    result.retention_requires_draft = source.retention_requires_draft != 0;
    return result;
}

void mark_sequence_cache_attention_only(const PrefixDeviceTransfer& transfer) {
    if (transfer.attention_only_restore)
        *transfer.attention_only_restore = true;
    if (transfer.attention_only_callback != nullptr)
        transfer.attention_only_callback(transfer.attention_only_context);
}

}
