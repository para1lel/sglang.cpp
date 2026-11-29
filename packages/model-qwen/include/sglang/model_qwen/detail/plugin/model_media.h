#pragma once

#include "sglang/qwen_model_handles.h"
#include "sglang/multimodal_prompt.h"

namespace sglang::model_qwen {

DecoderMediaLayout media_layout(const SglangModelMediaPartV1& part);

}
