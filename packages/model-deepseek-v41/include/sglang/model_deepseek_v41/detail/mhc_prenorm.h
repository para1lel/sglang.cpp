#pragma once

#include "sglang/model_deepseek_v41/device.h"
#include "sglang/model_deepseek_v41/ffn/mhc.h"

namespace sglang::deepseek_v41 {

struct MhcPrenormBatch {
    const void* residual;
    const float* previous;
    float* current;
    void* input;
    int rows;
    cudaStream_t stream;
};

class TargetMhcPrenorm {
  public:
    explicit TargetMhcPrenorm(int device);
    void initial(const MhcWeights& weights, void* input, float* coefficients, int rows,
                 cudaStream_t stream);
    void delayed(const MhcWeights& weights, const MhcPrenormBatch& batch);
    size_t device_bytes() const noexcept;

  private:
    template <int width> void project(const MhcWeights& weights, const MhcPrenormBatch& batch);

    int device_;
    int sms_ = 0;
    DeviceBuffer partials_;
};

}
