#include "sglang/runtime/cache/prefix_snapshot.h"

#include "sglang/sequence_cache/detail/client/prefix_cuda.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/runtime/cache/kv_residency_policy.h"
#include "sglang/runtime/cache/prefix_cache_layout.h"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <utility>

namespace sglang::decoder {
namespace {

using prefix_cuda::check_prefix_cuda;
using prefix_cuda::prefix_device;

constexpr auto gdn_layers = qwen_text_model.layer_count -
                            (qwen_text_model.layer_count / qwen_text_model.full_attention_interval);

std::array<std::size_t, 4> gdn_state_bytes(const PrefixCacheLayout* layout) {
    return prefix_gdn_state_bytes(layout != nullptr ? *layout : tp1_prefix_cache_layout);
}

std::shared_ptr<void> allocate_snapshot(std::size_t size) {
    const auto arena = DeviceArena::current(prefix_device("Identify prefill checkpoint device"));
    return {arena->allocate_cache(size), [arena](void* pointer) { arena->release(pointer); }};
}

}

PrefixPrefillSnapshot::PrefixPrefillSnapshot(const PrefixCacheLayout* layout)
    : sizes_(gdn_state_bytes(layout)), storage_(allocate_snapshot(bytes())),
      data_(static_cast<std::byte*>(storage_.get())) {
}

PrefixPrefillSnapshot::PrefixPrefillSnapshot(std::array<std::size_t, 4> sizes,
                                             std::shared_ptr<void> storage, std::byte* data)
    : sizes_(sizes), storage_(std::move(storage)), data_(data) {
}

PrefixPrefillSnapshot::~PrefixPrefillSnapshot() = default;

TextGdnState PrefixPrefillSnapshot::state(int bank) const {
    return {
        reinterpret_cast<SglangOpsSm100Bf16*>(data_ + (bank * sizes_[0] / gdn_layers)),
        reinterpret_cast<float*>(data_ + sizes_[0] + (bank * sizes_[1] / gdn_layers)),
    };
}

void PrefixPrefillSnapshot::capture_row(const void* hidden, const void* residual,
                                        cudaStream_t stream) const {
    auto* destination = data_ + sizes_[0] + sizes_[1];
    check_prefix_cuda(
        cudaMemcpyAsync(destination, hidden, sizes_[2], cudaMemcpyDeviceToDevice, stream),
        "Capture prefill checkpoint hidden row");
    check_prefix_cuda(cudaMemcpyAsync(destination + sizes_[2], residual, sizes_[3],
                                      cudaMemcpyDeviceToDevice, stream),
                      "Capture prefill checkpoint residual row");
}

void PrefixPrefillSnapshot::capture_state(TextGdnState state, cudaStream_t stream) const {
    check_prefix_cuda(
        cudaMemcpyAsync(data_, state.history, sizes_[0], cudaMemcpyDeviceToDevice, stream),
        "Capture prefill checkpoint convolution");
    check_prefix_cuda(cudaMemcpyAsync(data_ + sizes_[0], state.recurrent, sizes_[1],
                                      cudaMemcpyDeviceToDevice, stream),
                      "Capture prefill checkpoint recurrent state");
}

void PrefixPrefillSnapshot::restore(const std::array<void*, 4>& destinations,
                                    cudaStream_t stream) const {
    const auto* source = data_;
    for (std::size_t plane = 0; plane < destinations.size(); ++plane) {
        check_prefix_cuda(cudaMemcpyAsync(destinations[plane], source, sizes_[plane],
                                          cudaMemcpyDeviceToDevice, stream),
                          "Restore pooled decoder checkpoint state");
        source += sizes_[plane];
    }
}

std::byte* PrefixPrefillSnapshot::data() const {
    return data_;
}

std::size_t PrefixPrefillSnapshot::bytes() const {
    return sizes_[0] + sizes_[1] + sizes_[2] + sizes_[3];
}

const std::array<std::size_t, 4>& PrefixPrefillSnapshot::sizes() const {
    return sizes_;
}

struct PrefixPrefillPool::Release {
    std::mutex mutex;
    std::condition_variable completed;
};

PrefixPrefillPool::PrefixPrefillPool() : release_(std::make_shared<Release>()) {
}

std::size_t PrefixPrefillPool::available(std::size_t capacity) const {
    const auto existing = std::min(capacity, slots_.size());
    return capacity - existing +
           std::count_if(slots_.begin(), slots_.begin() + static_cast<std::ptrdiff_t>(existing),
                         [](const auto& slot) { return slot.use_count() == 1; });
}

void PrefixPrefillPool::wait_available(std::size_t capacity, std::size_t count) const {
    std::unique_lock lock(release_->mutex);
    release_->completed.wait(lock, [&] { return available(capacity) >= count; });
}

std::shared_ptr<PrefixPrefillSnapshot> PrefixPrefillPool::acquire(std::size_t capacity,
                                                                  const PrefixCacheLayout* layout) {
    const auto lease = [this](std::shared_ptr<PrefixPrefillSnapshot> owner) {
        auto* address = owner.get();
        return std::shared_ptr<PrefixPrefillSnapshot>(
            address,
            [owner = std::move(owner), release = release_](PrefixPrefillSnapshot*) mutable {
                const std::scoped_lock lock(release->mutex);
                owner.reset();
                release->completed.notify_one();
            });
    };
    for (std::size_t index = 0; index < std::min(capacity, slots_.size()); ++index) {
        if (slots_[index].use_count() == 1)
            return lease(slots_[index]);
    }
    if (slots_.size() >= capacity)
        return {};
    const auto sizes = gdn_state_bytes(layout);
    const auto bytes = sizes[0] + sizes[1] + sizes[2] + sizes[3];
    if (available_device_bytes() < decoder_shared_reserve + bytes)
        return {};
    try {
        return lease(slots_.emplace_back(std::make_shared<PrefixPrefillSnapshot>(layout)));
    } catch (const CudaError& error) {
        if (error.status != cudaErrorMemoryAllocation)
            throw;
        return {};
    }
}

}
