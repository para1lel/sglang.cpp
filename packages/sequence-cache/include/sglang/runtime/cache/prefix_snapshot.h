#pragma once

#include "sglang/ops/sm100/gdn_records.h"
#include <cuda_runtime_api.h>
#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace sglang::decoder {

struct PrefixCacheLayout;

class PrefixPrefillSnapshot {
  public:
    explicit PrefixPrefillSnapshot(const PrefixCacheLayout* layout);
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
    std::size_t bytes() const;
    const std::array<std::size_t, 4>& sizes() const;

  private:
    friend class PrefixResidency;

    std::array<std::size_t, 4> sizes_;
    std::shared_ptr<void> storage_;
    std::byte* data_;
};

class PrefixPrefillPool {
  public:
    PrefixPrefillPool();
    std::size_t available(std::size_t capacity) const;
    void wait_available(std::size_t capacity, std::size_t count) const;
    std::shared_ptr<PrefixPrefillSnapshot> acquire(std::size_t capacity,
                                                   const PrefixCacheLayout* layout);

  private:
    struct Release;
    std::shared_ptr<Release> release_;
    std::vector<std::shared_ptr<PrefixPrefillSnapshot>> slots_;
};

}
