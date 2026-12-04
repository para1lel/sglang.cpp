#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace sglang::deepseek_v41 {

class RankWeights;

struct VisionGrid {
    int32_t height;
    int32_t width;
};

size_t vision_output_rows(std::span<const VisionGrid> grids);

class VisionEncoder {
  public:
    explicit VisionEncoder(const RankWeights& weights);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;
    VisionEncoder(VisionEncoder&&) = delete;
    VisionEncoder& operator=(VisionEncoder&&) = delete;

    void reserve_workspace();
    void encode(std::span<const float> normalized_patches, std::span<const VisionGrid> grids,
                void* device_output, cudaStream_t stream);
    size_t device_bytes() const noexcept;

  private:
    class State;
    std::unique_ptr<State> state_;
};

}
