#pragma once

#include "sglang/ops/sm100/gqa_records.h"
#include "sglang/runtime/cache/prefix_payload.h"

#include <cuda_runtime_api.h>

namespace sglang::decoder {

struct PrefixAllocationSource {
    const void* context = nullptr;
    std::shared_ptr<const void> (*retain)(const PrefixAllocationSource&,
                                          const void* address) = nullptr;
};

class PrefixViewBuilder {
  public:
    explicit PrefixViewBuilder(const PrefixCacheLayout* layout, bool store = false);
    PrefixDeviceMxfp8 mxfp8(Mxfp8KvCache cache, int layers, int begin, int end,
                            PrefixAllocationSource source, const std::int32_t* mapped = nullptr);
    PrefixDeviceGdn gdn(const std::array<const void*, 4>& state, int end,
                        PrefixAllocationSource source);
    PrefixDeviceGdn gdn(const std::shared_ptr<PrefixPrefillSnapshot>& snapshot, int end,
                        bool storing = true);
    void require_metadata();
    PrefixDeviceTransfer finish(PrefixDeviceLayout&& layout, cudaStream_t stream);

  private:
    PrefixDeviceAddress allocation(const void* base, std::size_t bytes,
                                   PrefixAllocationSource source = PrefixAllocationSource{});

    struct Owners;
    std::array<std::size_t, 4> state_bytes_{};
    std::array<const void*, 4> state_{};
    std::shared_ptr<Owners> owners_;
    std::vector<void*> bases_;
    bool metadata_only_ = false;
    PrefixDeviceTransfer view_;
};

}
