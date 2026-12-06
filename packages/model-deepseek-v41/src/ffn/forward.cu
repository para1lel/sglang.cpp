#include "sglang/model_deepseek_v41/core.h"
#include "sglang/ops/deepseek_v41.h"
#include <stdexcept>
#include <string>
namespace sglang::deepseek_v41 {
namespace {
constexpr int residual_width = hc_streams * hidden_width;
constexpr float mhc_epsilon = 1.0e-6F;
constexpr int mhc_iterations = 20;
constexpr int target_experts = 384;
constexpr int draft_experts = 128;
}
size_t FfnWorkspace::device_bytes() const noexcept {
    return logits.size() + routing.size();
}
void reserve_ffn_gate(const FfnRank& rank) {
    const int experts = rank.weights->router.rows;
    const auto scratch = experts == target_experts
                             ? target_mega_gate_scratch_bytes(rank.rows)
                             : static_cast<size_t>(rank.rows) * experts * 8U * sizeof(float);
    rank.workspace->logits.reserve(rank.device, scratch);
}
void launch_ffn_gate(const FfnRank& rank, FfnRoutes routes) {
    const auto& w = *rank.weights;
    launch_mega_gate(
        {
            rank.input,
            w.router.data,
            w.bias,
            w.image_bias,
            rank.image_mask,
            rank.rows,
            w.router.rows,
            rank.device,
            rank.stream,
        },
        {routes.ids, routes.weights}, rank.workspace->logits);
}
FfnWeights load_ffn(const RankWeights& weights, std::string_view layer_prefix, int rank) {
    if (rank < 0 || rank >= dep_ranks)
        throw std::invalid_argument("Invalid DeepSeek expert rank");
    const std::string p = std::string(layer_prefix) + ".ffn";
    const Matrix router = weights.at(p + ".gate.weight");
    const Matrix bias = weights.at(p + ".gate.bias");
    const Matrix image_bias = weights.at(p + ".gate.bias_vl");
    if ((router.rows != target_experts && router.rows != draft_experts) ||
        router.cols != hidden_width || router.format != WeightFormat::bf16 ||
        bias.rows != router.rows || bias.cols != 1 || bias.format != WeightFormat::fp32 ||
        image_bias.rows != router.rows || image_bias.cols != 1 ||
        image_bias.format != WeightFormat::fp32) {
        throw std::invalid_argument("Invalid DeepSeek routing tensors at " + p);
    }
    const auto* packed = weights.packed_ffn(layer_prefix);
    if (packed == nullptr)
        throw std::runtime_error("Missing packed MegaMoE weights at " + p);
    return {
        router,
        static_cast<const float*>(bias.data),
        static_cast<const float*>(image_bias.data),
        router.rows / dep_ranks,
        router.rows == target_experts ? 6 : 3,
        packed,
    };
}
MhcWeights load_mhc(const RankWeights& weights, std::string_view layer_prefix, MhcBranch branch) {
    const std::string p(layer_prefix);
    const bool attn = branch == MhcBranch::attention;
    const std::string mix = p + (attn ? ".hc_attn_fn" : ".hc_ffn_fn");
    const Matrix proj = weights.at(mix + ".linear_mix.weight");
    const Matrix scale = weights.at(mix + ".scale_factor");
    const Matrix base = weights.at(mix + ".base_mix");
    const Matrix norm = weights.at(p + (attn ? ".attn_norm.weight" : ".ffn_norm.weight"));
    if (proj.rows != hc_coefficients || proj.cols != residual_width ||
        proj.format != WeightFormat::fp32 || scale.rows != 3 || scale.cols != 1 ||
        scale.format != WeightFormat::fp32 || base.rows != hc_coefficients || base.cols != 1 ||
        base.format != WeightFormat::fp32 || norm.rows != hidden_width || norm.cols != 1 ||
        norm.format != WeightFormat::bf16) {
        throw std::invalid_argument("Invalid DeepSeek mHC tensors at " + mix);
    }
    return {
        static_cast<const float*>(proj.data),
        static_cast<const float*>(scale.data),
        static_cast<const float*>(base.data),
        norm.data,
    };
}
void begin_mhc(const MhcWeights& weights, const void* residual, const float* previous,
               float* current, void* input, int rows, cudaStream_t stream, MhcPrecision precision) {
    check_cuda(mhc_mix(residual, weights.projection, weights.scale, weights.base, current, rows,
                       hidden_width, rms_epsilon, mhc_epsilon, mhc_iterations, stream, precision));
    check_cuda(mhc_pre(residual, previous != nullptr ? previous : current, input, rows,
                       hidden_width, stream));
    check_cuda(rms_norm(input, weights.norm, input, rows, hidden_width, rms_epsilon, stream));
}
void finish_mhc(const void* output, void* residual, const float* current, int rows,
                cudaStream_t stream) {
    check_cuda(mhc_post(output, residual, current, residual, rows, hidden_width, stream));
}
}
