#pragma once

#include "sglang/model_deepseek_v41/device.h"
#include "sglang/model_deepseek_v41/ffn/mhc.h"

namespace sglang::deepseek_v41 {

class Operators;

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
    void reserve(int rows);
    void initial(const Operators& operators, const MhcWeights& weights, void* input,
                 float* coefficients, int rows, cudaStream_t stream);
    void delayed(const MhcWeights& weights, const MhcPrenormBatch& batch);
    void shifted(const MhcWeights& weights, const MhcPrenormBatch& batch);
    static bool shifted_post(const MhcWeights& weights, const MhcPrenormBatch& batch,
                             const void* branch, void* post);
    size_t device_bytes() const noexcept;

  private:
    template <int width> void project(const MhcWeights& weights, const MhcPrenormBatch& batch);
    static size_t wide_partial_count(int rows);
    void wide_shifted(const MhcWeights& weights, const MhcPrenormBatch& batch);

    int device_;
    DeviceBuffer partials_;
};

}
