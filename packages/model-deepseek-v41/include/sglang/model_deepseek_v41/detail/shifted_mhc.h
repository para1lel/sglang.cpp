#pragma once

#include "sglang/model_deepseek_v41/device.h"
#include "sglang/model_deepseek_v41/ffn/mhc.h"

#include <cuda.h>

#include <array>
#include <cstddef>

namespace sglang::deepseek_v41 {

inline constexpr int shifted_mhc_tiles = 24;
inline constexpr int shifted_mhc_max_rows = 336;

struct ShiftedMhcBatch {
    const void* output;
    const float* previous;
    float* current;
    void* input;
    int rows;
    cudaStream_t stream;
};

class ShiftedMhc {
  public:
    explicit ShiftedMhc(int device);
    ~ShiftedMhc();
    ShiftedMhc(const ShiftedMhc&) = delete;
    ShiftedMhc& operator=(const ShiftedMhc&) = delete;
    ShiftedMhc(ShiftedMhc&&) = delete;
    ShiftedMhc& operator=(ShiftedMhc&&) = delete;

    DeviceBuffer pack(const MhcWeights& weights, cudaStream_t stream) const;
    void reserve_residual(DeviceBuffer& residual, size_t bytes);
    void forward(const MhcWeights& weights, const DeviceBuffer& fragments, DeviceBuffer& residual,
                 const ShiftedMhcBatch& batch);
    size_t device_bytes() const noexcept;

  private:
    void unload() noexcept;

    int device_;
    std::array<CUmodule, shifted_mhc_tiles> modules_{};
    std::array<CUfunction, shifted_mhc_tiles> functions_{};
    DeviceBuffer residual_;
    DeviceBuffer previous_;
    DeviceBuffer current_;
};

}
