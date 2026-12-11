#pragma once
#include "sglang/ops_deepseek_v41/abi.h"
namespace sglang::deepseek_v41 {
void bind_ops_deepseek_v41(const SglangOpsDeepSeekV41V1* api);
void unbind_ops_deepseek_v41() noexcept;
const SglangOpsDeepSeekV41V1& ops_deepseek_v41() noexcept;
}
