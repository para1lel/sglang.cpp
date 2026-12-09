#pragma once

#include "sglang/ops/sm100/gdn_records.h"
#include <cuda_runtime_api.h>
#include <array>
#include <cstddef>
#include <memory>

namespace sglang::decoder {

class PrefixPrefillSnapshot {
  public:
    PrefixPrefillSnapshot(std::array<std::size_t, 4> sizes, std::shared_ptr<void> storage,
                          std::byte* data);
    ~PrefixPrefillSnapshot();
    PrefixPrefillSnapshot(const PrefixPrefillSnapshot&) = delete;
    PrefixPrefillSnapshot& operator=(const PrefixPrefillSnapshot&) = delete;
    PrefixPrefillSnapshot(PrefixPrefillSnapshot&&) = delete;
    PrefixPrefillSnapshot& operator=(PrefixPrefillSnapshot&&) = delete;
    TextGdnState state(int bank) const;
    void capture_row(const void* hidden, const void* residual, cudaStream_t stream) const;
    void capture_state(TextGdnState state, cudaStream_t stream) const;
    void restore(const std::array<void*, 4>& destinations, cudaStream_t stream) const;
    std::byte* data() const;
    const std::array<std::size_t, 4>& sizes() const;

  private:
    friend class PrefixResidency;

    std::array<std::size_t, 4> sizes_;
    std::shared_ptr<void> storage_;
    std::byte* data_;
};

}
