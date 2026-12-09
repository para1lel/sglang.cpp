#pragma once

#include "sglang/ops_qwen/abi.h"

namespace sglang::model_qwen {

void bind_ops_qwen(const SglangOpsQwenV1* api);
void unbind_ops_qwen() noexcept;
const SglangOpsQwenV1& ops_qwen() noexcept;

}
