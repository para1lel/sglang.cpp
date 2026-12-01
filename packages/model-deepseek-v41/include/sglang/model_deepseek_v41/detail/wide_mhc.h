#pragma once

#include "sglang/model_deepseek_v41/detail/shifted_mhc.h"

namespace sglang::deepseek_v41 {

class WideMhc {
  public:
    explicit WideMhc(int device);
    bool available() const noexcept;
    void reserve(cudaStream_t stream);
    void forward(const MhcWeights& weights, DeviceBuffer& residual, const ShiftedMhcBatch& batch);
    size_t device_bytes() const noexcept;

  private:
    void forward_tile(const MhcWeights& weights, void* residual, const ShiftedMhcBatch& batch,
                      int split_count);

    int device_;
    bool available_ = false;
    DeviceBuffer partials_;
    DeviceBuffer barriers_;
    DeviceBuffer coefficients_;
};

}
