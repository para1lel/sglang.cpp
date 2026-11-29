#pragma once

#include "sglang/decoder_media.h"
#include "sglang/qwen_model_handles.h"

#include <type_traits>

namespace sglang::model_qwen {

struct DecodedMedia {
    DecodedMedia();

    SglangModelMediaV1 handle;
    std::vector<DecoderMedia> items;
    std::vector<std::vector<SglangModelTokensV1>> timestamps;
    std::vector<SglangModelMediaInfoV1> metadata;
};

static_assert(std::is_standard_layout_v<DecodedMedia>);

DecoderMediaLayout media_layout(const SglangModelMediaPartV1& part);

}
