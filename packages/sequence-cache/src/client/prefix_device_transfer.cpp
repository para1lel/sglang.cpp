#include "sglang/runtime/cache/prefix_device_transfer.h"

#include "sglang/sequence_cache/detail/client/prefix_cuda.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/runtime/cache/prefix_cache_layout.h"
#include "sglang/runtime/cache/prefix_snapshot.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <tuple>
#include <utility>

namespace sglang::decoder {
namespace {

using prefix_cuda::check_prefix_cuda;
using prefix_cuda::consume_prefix_error;
using prefix_cuda::prefix_device;

class PrefixStateVersion {
  public:
    PrefixStateVersion(std::array<std::shared_ptr<const void>, 4> sources,
                       const std::array<std::size_t, 4>& bytes)
        : device_(prefix_device("Identify decoder prefix version device")),
          arena_(DeviceArena::current(device_)),
          producer_(std::make_unique<Producer>(std::move(sources))), bytes_(bytes),
          data_(static_cast<std::byte*>(arena_->allocate_cache(version_bytes()))) {
    }

    PrefixStateVersion(const PrefixStateVersion&) = delete;
    PrefixStateVersion& operator=(const PrefixStateVersion&) = delete;
    PrefixStateVersion(PrefixStateVersion&&) = delete;
    PrefixStateVersion& operator=(PrefixStateVersion&&) = delete;

    ~PrefixStateVersion() {
        if (!producer_)
            return;
        try {
            const DeviceScope device(device_);
            const auto status = complete_producer();
            if (status == cudaSuccess) {
                arena_->release(data_);
            } else {
                report(status);
            }
        } catch (const CudaError& error) {
            if (producer_->started)
                quarantine_producer();
            report(error.status);
        }
    }

    std::byte* data() const {
        return data_;
    }

    void submit(const std::array<const void*, 4>& state, cudaStream_t stream,
                const std::shared_ptr<void>& event) {
        producer_->stream = stream;
        producer_->started = true;
        try {
            auto* data = data_;
            for (std::size_t index = 0; index < bytes_.size(); ++index) {
                check_prefix_cuda(cudaMemcpyAsync(data, state[index], bytes_[index],
                                                  cudaMemcpyDeviceToDevice, stream),
                                  "Version decoder prefix state");
                data += bytes_[index];
            }
            check_prefix_cuda(cudaEventRecord(static_cast<cudaEvent_t>(event.get()), stream),
                              "Record decoder prefix readiness");
            producer_->ready = event;
        } catch (const CudaError& error) {
            const auto drained = complete_producer();
            if (CudaError::terminal(drained) && !CudaError::terminal(error.status)) {
                check(drained, "Drain failed decoder prefix copy");
            }
            report(drained);
            throw;
        }
    }

  private:
    std::size_t version_bytes() const {
        return bytes_[0] + bytes_[1] + bytes_[2] + bytes_[3];
    }

    struct Producer {
        explicit Producer(std::array<std::shared_ptr<const void>, 4> retained)
            : sources(std::move(retained)) {
        }
        std::array<std::shared_ptr<const void>, 4> sources;
        std::shared_ptr<void> ready;
        cudaStream_t stream = nullptr;
        bool started = false;
    };

    cudaError_t complete_producer() noexcept {
        if (!producer_->started)
            return cudaSuccess;
        auto* const ready = static_cast<cudaEvent_t>(producer_->ready.get());
        auto status = consume_prefix_error(
            ready != nullptr ? cudaEventQuery(ready) : cudaStreamSynchronize(producer_->stream));
        if (ready != nullptr && status == cudaErrorNotReady) {
            status = consume_prefix_error(cudaEventSynchronize(ready));
        }
        if (status == cudaSuccess)
            producer_->started = false;
        else
            quarantine_producer();
        return status;
    }

    void quarantine_producer() noexcept {
        std::ignore = producer_.release();
    }

    static void report(cudaError_t status) noexcept {
        if (status != cudaSuccess) {
            static_cast<void>(std::fputs("sglang decoder: Release prefix state version: ", stderr));
            static_cast<void>(std::fputs(cudaGetErrorString(status), stderr));
            static_cast<void>(std::fputc('\n', stderr));
        }
    }

    int device_ = 0;
    std::shared_ptr<DeviceArena> arena_;
    std::unique_ptr<Producer> producer_;
    std::array<std::size_t, 4> bytes_{};
    std::byte* data_ = nullptr;
};

}

struct PrefixViewBuilder::Owners {
    std::vector<std::shared_ptr<const void>> blocks;
    std::shared_ptr<PrefixStateVersion> version;
};

PrefixViewBuilder::PrefixViewBuilder(const PrefixCacheLayout* layout, bool store)
    : state_bytes_(prefix_gdn_state_bytes(layout != nullptr ? *layout : tp1_prefix_cache_layout)) {
    if (store) {
        owners_ = std::make_shared<Owners>();
        view_.store_owner = owners_;
    }
}

PrefixDeviceAddress PrefixViewBuilder::allocation(const void* base, std::size_t bytes,
                                                  PrefixAllocationSource source) {
    if (source.retain != nullptr)
        owners_->blocks.push_back(source.retain(source, base));
    const int device = prefix_device("Identify decoder prefix allocation device");
    const auto exported = DeviceArena::current(device)->export_address(base, bytes);
    const auto existing = std::find(bases_.begin(), bases_.end(), exported.base);
    if (existing != bases_.end()) {
        return {static_cast<std::uint32_t>(existing - bases_.begin()), exported.offset};
    }
    cudaIpcMemHandle_t handle;
    check_prefix_cuda(cudaIpcGetMemHandle(&handle, exported.base),
                      "Export decoder prefix allocation handle");
    const auto index = static_cast<std::uint32_t>(view_.transfer.allocations.size());
    auto& allocation = view_.transfer.allocations.emplace_back();
    static_assert(sizeof(handle) == sizeof(allocation.handle));
    std::memcpy(allocation.handle.data(), &handle, sizeof(handle));
    allocation.bytes = exported.bytes;
    bases_.push_back(exported.base);
    return {index, exported.offset};
}

PrefixDeviceMxfp8 PrefixViewBuilder::mxfp8(Mxfp8KvCache cache, int layers, int begin, int end,
                                           PrefixAllocationSource source,
                                           const std::int32_t* mapped) {
    if (begin == end)
        return {};
    PrefixDeviceMxfp8 result;
    result.begin = begin;
    result.end = end;
    result.layers = layers;
    result.page_count = cache.page_count;
    result.kv_heads = cache.kv_heads;
    const auto page_count = static_cast<std::size_t>(layers) * cache.page_count;
    const PrefixCacheLayout geometry{.kv_heads = cache.kv_heads};
    const auto payload = page_count * prefix_kv_payload_bytes_per_page(geometry);
    const auto scales = page_count * prefix_kv_scale_bytes_per_page(geometry);
    result.planes = {
        allocation(cache.key_payload, payload, source),
        allocation(cache.value_payload, payload),
        allocation(cache.key_scales, scales),
        allocation(cache.value_scales, scales),
    };
    if (mapped != nullptr) {
        const int last_page = (end + mxfp8_page_size - 1) / mxfp8_page_size;
        const int mapped_pages = last_page - (begin / mxfp8_page_size);
        result.physical_pages.assign(mapped, mapped + mapped_pages);
    }
    return result;
}

PrefixDeviceGdn PrefixViewBuilder::gdn(const std::array<const void*, 4>& state, int end,
                                       PrefixAllocationSource source) {
    state_ = state;
    PrefixDeviceGdn result{end, {}};
    std::array<std::shared_ptr<const void>, 4> sources;
    for (std::size_t index = 0; index < state_.size(); ++index) {
        sources[index] = source.retain(source, state_[index]);
    }
    owners_->version = std::make_shared<PrefixStateVersion>(std::move(sources), state_bytes_);
    const auto bytes = std::accumulate(state_bytes_.begin(), state_bytes_.end(), std::size_t{0});
    auto address = allocation(owners_->version->data(), bytes);
    for (std::size_t index = 0; index < state_bytes_.size(); ++index) {
        result.planes[index] = {address, state_bytes_[index]};
        address.offset += state_bytes_[index];
    }
    return result;
}

PrefixDeviceGdn PrefixViewBuilder::gdn(const std::shared_ptr<PrefixPrefillSnapshot>& snapshot,
                                       int end, bool storing) {
    if (storing) {
        owners_->blocks.push_back(snapshot);
    } else {
        view_.restore_snapshot = snapshot;
    }
    auto address = allocation(snapshot->data(), snapshot->bytes());
    PrefixDeviceGdn result{end, {}};
    const auto& sizes = snapshot->sizes();
    for (std::size_t index = 0; index < sizes.size(); ++index) {
        result.planes[index] = {address, sizes[index]};
        address.offset += sizes[index];
    }
    view_.prefill_checkpoint = true;
    return result;
}

void PrefixViewBuilder::require_metadata() {
    metadata_only_ = true;
}

PrefixDeviceTransfer PrefixViewBuilder::finish(PrefixDeviceLayout&& layout, cudaStream_t stream) {
    view_.layout = std::move(layout);
    if (view_.transfer.allocations.empty() && !metadata_only_) {
        return std::move(view_);
    }
    const int device = prefix_device("Identify decoder prefix CUDA device");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "Read decoder prefix CUDA UUID");
    static_assert(sizeof(properties.uuid.bytes) == sizeof(view_.transfer.device));
    std::memcpy(view_.transfer.device.data(), properties.uuid.bytes, sizeof(properties.uuid.bytes));
    if (view_.transfer.allocations.empty()) {
        return std::move(view_);
    }
    cudaEvent_t ready = nullptr;
    check_prefix_cuda(
        cudaEventCreateWithFlags(&ready, cudaEventInterprocess | cudaEventDisableTiming),
        "Create decoder prefix IPC event");
    view_.ready = std::shared_ptr<void>(
        ready, [](void* event) noexcept { cudaEventDestroy(static_cast<cudaEvent_t>(event)); });
    cudaIpcEventHandle_t handle;
    check_prefix_cuda(cudaIpcGetEventHandle(&handle, ready),
                      "Export decoder prefix readiness handle");
    static_assert(sizeof(handle) == sizeof(view_.transfer.ready_event));
    std::memcpy(view_.transfer.ready_event.data(), &handle, sizeof(handle));
    if (owners_ && owners_->version) {
        owners_->version->submit(state_, stream, view_.ready);
    } else {
        check_prefix_cuda(cudaEventRecord(ready, stream), "Record decoder prefix readiness");
    }
    return std::move(view_);
}

}
