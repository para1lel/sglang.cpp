#ifndef SGLANG_QWEN_VISION_API_H
#define SGLANG_QWEN_VISION_API_H

#include "sglang/core/plugin_api.h"

#define SGLANG_QWEN_VISION_CAPABILITY "sglang.model.qwen-vision"
#define SGLANG_QWEN_VISION_VERSION "1.0.0"

#ifdef __cplusplus
inline constexpr int SGLANG_QWEN_VISION_PATCH_WIDTH = 1536;
inline constexpr int SGLANG_QWEN_VISION_FEATURE_WIDTH = 5120;
inline constexpr int SGLANG_QWEN_VISION_MAX_FRAME_PATCHES = 4096;
inline constexpr int SGLANG_QWEN_VISION_MAX_PATCHES = 16384;
#else
enum {
    SGLANG_QWEN_VISION_PATCH_WIDTH = 1536,
    SGLANG_QWEN_VISION_FEATURE_WIDTH = 5120,
    SGLANG_QWEN_VISION_MAX_FRAME_PATCHES = 4096,
    SGLANG_QWEN_VISION_MAX_PATCHES = 16384,
};

typedef struct SglangQwenVisionEncoderV1 SglangQwenVisionEncoderV1;
typedef struct SglangQwenVisionGridV1 SglangQwenVisionGridV1;
typedef struct SglangQwenVisionV1 SglangQwenVisionV1;
#endif

struct SglangQwenVisionEncoderV1;

struct SglangQwenVisionGridV1 {
    int64_t temporal_pairs;
    int64_t height;
    int64_t width;
};

struct SglangQwenVisionV1 {
    uint32_t struct_size;
    int (*create)(const void* context, int32_t device, SglangStringV1 checkpoint,
                  SglangQwenVisionEncoderV1** encoder, SglangErrorV1* error);
    int (*destroy)(const SglangQwenVisionEncoderV1* encoder, SglangErrorV1* error);
    int (*feature_rows)(SglangQwenVisionGridV1 grid, size_t* rows, SglangErrorV1* error);
    int (*encode)(const SglangQwenVisionEncoderV1* encoder, SglangQwenVisionGridV1 grid,
                  const float* patches, size_t patch_elements, void* features,
                  size_t feature_elements, void* stream, SglangErrorV1* error);
};

#endif
