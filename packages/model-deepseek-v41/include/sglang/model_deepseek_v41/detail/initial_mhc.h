#pragma once

#include "sglang/model_deepseek_v41/device.h"
#include "sglang/model_deepseek_v41/ffn/mhc.h"

namespace sglang::deepseek_v41 {

class InitialMhc {
  public:
    explicit InitialMhc(int device);
    void forward(const MhcWeights& weights, void* input, float* coefficients, int rows,
                 cudaStream_t stream);
    size_t device_bytes() const noexcept;

  private:
    int device_;
    int sms_ = 0;
    DeviceBuffer partials_;
};

}
