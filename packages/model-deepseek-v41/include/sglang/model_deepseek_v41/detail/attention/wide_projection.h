#pragma once

#include "sglang/model_deepseek_v41/device.h"
#include "sglang/ops/deepseek_v41.h"

#include <span>

namespace sglang::deepseek_v41 {

inline constexpr int32_t wide_projection_threshold = 4096;
inline constexpr int32_t wide_projection_tile = 1024;
inline constexpr int32_t wide_projection_min_rows = 512;

struct WideAttentionWeights {
    Matrix query_a;
    Matrix query_b;
    Matrix window_kv;
    Matrix output_a;
    Matrix output_b;
};

struct WideProjectionBatch {
    const void* input;
    void* output;
    int32_t rows;
    cudaStream_t stream;
};

class WideAttentionProjection {
  public:
    explicit WideAttentionProjection(int device);
    bool enabled(int32_t rows) const noexcept;
    bool prepared() const noexcept;
    void prepare(std::span<WideAttentionWeights> weights, cudaStream_t stream);
    void reserve();
    void project(Matrix weight, const WideProjectionBatch& batch) const;
    bool try_project_packed_output(Matrix weight, const uint8_t* input_scales,
                                   const WideProjectionBatch& batch) const;
    void project_output(const WideAttentionWeights& weights, const uint8_t* input_scales,
                        const WideProjectionBatch& batch) const;
    size_t device_bytes() const noexcept;

  private:
    int device_;
    int sm_count_ = 0;
    DeviceBuffer input_;
    DeviceBuffer weight_scales_;
    DeviceBuffer scales_;
    DeviceBuffer intermediate_;
};

}
