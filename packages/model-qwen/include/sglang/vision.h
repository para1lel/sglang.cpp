#pragma once

#include "sglang/core/plugin_api.h"

#include <cstddef>
#include <cstdint>
#include <memory>

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace sglang {

class Checkpoint;

inline constexpr int vision_patch_width = 1536;
inline constexpr int vision_feature_width = 5120;
inline constexpr int vision_max_frame_patches = 4096;
inline constexpr int vision_max_patches = 16384;

struct VisionGrid {
    std::int64_t temporal_pairs;
    std::int64_t height;
    std::int64_t width;
};

std::size_t vision_feature_rows(VisionGrid grid);

class VisionEncoder {
  public:
    VisionEncoder(const Checkpoint& checkpoint, SglangCapabilityV1 gpu_runtime);
    ~VisionEncoder();

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;
    VisionEncoder(VisionEncoder&&) = delete;
    VisionEncoder& operator=(VisionEncoder&&) = delete;

    void encode(VisionGrid shape, const float* patches, std::size_t patch_elements,
                __nv_bfloat16* features, std::size_t feature_elements, cudaStream_t stream) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
