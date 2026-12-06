#pragma once

#include "sglang/model_deepseek_v41/checkpoint.h"

#include <string_view>

namespace sglang::deepseek_v41 {

class Operators;

enum class MhcBranch { attention, ffn };

struct MhcWeights {
    const float* projection;
    const float* scale;
    const float* base;
    const void* norm;
};

MhcWeights load_mhc(const RankWeights& weights, std::string_view layer_prefix, MhcBranch branch);
void begin_mhc(const Operators& operators, const MhcWeights& weights, const void* residual,
               const float* previous, float* current, void* input, int rows, cudaStream_t stream,
               MhcPrecision precision = MhcPrecision::fp32);
void finish_mhc(const Operators& operators, const void* output, void* residual,
                const float* current, int rows, cudaStream_t stream);
}
