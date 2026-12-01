#include "sglang/model_deepseek_v41/ffn/forward.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace sglang::deepseek_v41 {
namespace {

constexpr int intermediate_width = 2304;
constexpr int target_experts = 384;
constexpr int draft_experts = 128;

Matrix expert_matrix(const RankWeights& weights, const std::string& name, WeightFormat format,
                     int rows, int cols) {
    const Matrix matrix = weights.at(name);
    if (matrix.rows != rows || matrix.cols != cols || matrix.format != format)
        throw std::invalid_argument("Invalid DeepSeek expert tensor " + name);
    return matrix;
}

ExpertWeights load_expert(const RankWeights& weights, const std::string& prefix,
                          WeightFormat format) {
    return {
        expert_matrix(weights, prefix + ".w1.weight", format, intermediate_width, hidden_width),
        expert_matrix(weights, prefix + ".w3.weight", format, intermediate_width, hidden_width),
        expert_matrix(weights, prefix + ".w2.weight", format, hidden_width, intermediate_width),
    };
}

}

FfnWeights load_ffn(const RankWeights& weights, std::string_view layer_prefix, int rank) {
    if (rank < 0 || rank >= dep_ranks)
        throw std::invalid_argument("Invalid DeepSeek expert rank");
    const std::string prefix = std::string(layer_prefix) + ".ffn";
    const Matrix router = weights.at(prefix + ".gate.weight");
    const Matrix bias = weights.at(prefix + ".gate.bias");
    if ((router.rows != target_experts && router.rows != draft_experts) ||
        router.cols != hidden_width || router.format != WeightFormat::bf16 ||
        bias.rows != router.rows || bias.cols != 1 || bias.format != WeightFormat::fp32)
        throw std::invalid_argument("Invalid DeepSeek routing tensors at " + prefix);

    const int local = router.rows / dep_ranks;
    FfnWeights ffn{
        router,
        static_cast<const float*>(bias.data),
        {},
        local,
        load_expert(weights, prefix + ".shared_experts", WeightFormat::mxfp8),
        router.rows == target_experts ? 6 : 3,
        weights.mega_weights(prefix),
    };
    std::vector<Matrix> routed;
    if (ffn.mega == nullptr)
        routed.resize(3 * static_cast<size_t>(local));
    for (int i = 0; i < local; ++i) {
        const auto expert =
            load_expert(weights, prefix + ".experts." + std::to_string((rank * local) + i),
                        WeightFormat::mxfp4);
        if (ffn.mega != nullptr)
            continue;
        routed[i] = expert.gate;
        routed[local + i] = expert.up;
        routed[(2 * local) + i] = expert.down;
    }
    if (ffn.mega != nullptr)
        return ffn;
    const DeviceGuard guard(weights.device());
    const size_t bytes = routed.size() * sizeof(Matrix);
    ffn.routed.reserve(weights.device(), bytes);
    check_cuda(cudaMemcpy(ffn.routed.data(), routed.data(), bytes, cudaMemcpyHostToDevice),
               "Upload DeepSeek routed expert descriptors");
    return ffn;
}

}
