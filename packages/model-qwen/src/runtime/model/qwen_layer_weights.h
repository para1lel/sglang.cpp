#pragma once

#include "sglang/ops/sm100/text_records.h"

#include <string>
#include <tuple>

namespace sglang::decoder {

class QwenWeightUpload;
struct GqaLayer;
struct WeightSharding;

GqaLayer load_qwen_gqa(QwenWeightUpload& weights, const WeightSharding& shard,
                       const std::string& prefix);
std::tuple<Fp8Weight, Fp8Weight, Fp8Weight>
load_qwen_mlp(QwenWeightUpload& weights, const WeightSharding& shard, const std::string& prefix);

}
