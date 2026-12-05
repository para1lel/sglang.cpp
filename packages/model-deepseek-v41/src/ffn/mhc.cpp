#include "sglang/model_deepseek_v41/ffn/mhc.h"

#include "sglang/model_deepseek_v41/detail/operators.h"
#include "sglang/model_deepseek_v41/device.h"

#include <stdexcept>
#include <string>

namespace sglang::deepseek_v41 {
namespace {

constexpr float mix_epsilon = 1e-6F;
constexpr int sinkhorn_iterations = 20;

const void* load_tensor(const RankWeights& weights, const std::string& name, WeightFormat format,
                        int rows, int cols) {
    const Matrix& tensor = weights.at(name);
    if (tensor.rows != rows || tensor.cols != cols || tensor.format != format)
        throw std::invalid_argument("Invalid DeepSeek mHC tensor " + name);
    return tensor.data;
}

}

MhcWeights load_mhc(const RankWeights& weights, std::string_view layer_prefix, MhcBranch branch) {
    const std::string prefix = std::string(layer_prefix) + ".";
    const std::string sublayer = branch == MhcBranch::attention ? "attn" : "ffn";
    const std::string hc = prefix + "hc_" + sublayer;
    const auto* projection = static_cast<const float*>(load_tensor(
        weights, hc + "_fn", WeightFormat::fp32, hc_coefficients, hc_streams * hidden_width));
    const auto* scale =
        static_cast<const float*>(load_tensor(weights, hc + "_scale", WeightFormat::fp32, 3, 1));
    const auto* base = static_cast<const float*>(
        load_tensor(weights, hc + "_base", WeightFormat::fp32, hc_coefficients, 1));
    const void* norm = load_tensor(weights, prefix + sublayer + "_norm.weight", WeightFormat::bf16,
                                   hidden_width, 1);
    return {projection, scale, base, norm};
}

void begin_mhc(const Operators& operators, const MhcWeights& weights, const void* residual,
               const float* previous, float* current, void* input, int rows, cudaStream_t stream,
               MhcPrecision precision) {
    check_cuda(operators.mhc_mix(residual, weights.projection, weights.scale, weights.base, current,
                                 rows, hidden_width, rms_epsilon, mix_epsilon, sinkhorn_iterations,
                                 stream, precision),
               "Compute DeepSeek mHC coefficients");
    check_cuda(operators.mhc_pre(residual, previous, input, rows, hidden_width, stream),
               "Contract DeepSeek mHC residual");
    check_cuda(
        operators.rms_norm(input, weights.norm, input, rows, hidden_width, rms_epsilon, stream),
        "Normalize DeepSeek sublayer input");
}

void finish_mhc(const Operators& operators, const void* output, void* residual,
                const float* current, int rows, cudaStream_t stream) {
    check_cuda(operators.mhc_post(output, residual, current, residual, rows, hidden_width, stream),
               "Expand DeepSeek sublayer output");
}
}
