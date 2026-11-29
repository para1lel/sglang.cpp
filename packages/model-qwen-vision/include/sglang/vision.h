#pragma once

#include "sglang/qwen_vision_api.h"

#include <cstddef>
#include <cstdint>
#include <memory>

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace sglang {

class Checkpoint;

inline constexpr int vision_patch_width = SGLANG_QWEN_VISION_PATCH_WIDTH;
inline constexpr int vision_feature_width = SGLANG_QWEN_VISION_FEATURE_WIDTH;
inline constexpr int vision_max_frame_patches = SGLANG_QWEN_VISION_MAX_FRAME_PATCHES;
inline constexpr int vision_max_patches = SGLANG_QWEN_VISION_MAX_PATCHES;

struct VisionGrid {
    std::int64_t temporal_pairs;
    std::int64_t height;
    std::int64_t width;
};

std::size_t vision_feature_rows(VisionGrid grid);

class VisionEncoder {
  public:
    explicit VisionEncoder(const Checkpoint& checkpoint);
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
