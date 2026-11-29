#pragma once

#include "sglang/model_api.h"
#include "sglang/multimodal_prompt.h"

#include <memory>

namespace sglang {
struct DecoderMedia;
}

struct SglangModelMediaV1 {
    std::shared_ptr<const std::vector<sglang::DecoderMedia>> items;
    std::vector<std::vector<SglangModelTokensV1>> timestamps;
    std::vector<SglangModelMediaInfoV1> info;
};

namespace sglang::model_qwen {

DecoderMediaLayout media_layout(const SglangModelMediaPartV1& part);

}
