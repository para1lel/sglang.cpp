#pragma once

#include "sglang/model_deepseek_v41/detail/vision/encoder.h"
#include "sglang/model_deepseek_v41/device.h"
#include "sglang/model_dep_batch_api.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace sglang::deepseek_v41 {

struct ImageInput {
    VisionGrid grid{};
    int32_t rows = 0;
    std::vector<float> patches;
    std::array<uint8_t, 32> digest{};
    std::string digest_text;
    SglangModelMediaInfoV1 info{};
};

struct RequestImage {
    std::shared_ptr<const ImageInput> input;
    int32_t offset;
    DeviceBuffer embedding;
};

struct ImageSlice {
    RequestImage* image;
    int32_t source;
    int32_t target;
    int32_t rows;
};

int encode_media(void* instance, const SglangModelMediaPartV1* parts, size_t count,
                 int (*cancel)(void*), void* context, SglangModelMediaV1** output,
                 SglangErrorV1* error);
int media_spans(void* instance, const SglangModelMediaV1* handle, SglangModelTokensV1 tokens,
                SglangModelDepMediaSpanSinkV1 sink, void* context, SglangErrorV1* error);
std::vector<RequestImage> request_images(const void* instance, const SglangModelMediaV1* handle,
                                         std::span<const int32_t> tokens);

}
