#include "sglang/model_deepseek_v41/attention.h"
#include "sglang/model_deepseek_v41/detail/ops_client.h"
#include <cuda_runtime.h>
#include <array>
#include <stdexcept>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
constexpr int kScW = 32, kScR = 128;
constexpr int pad_rows(int r) noexcept {
    return (r + kScR - 1) / kScR * kScR;
}
auto projs(WideAttentionWeights& w, int out_g) {
    return std::array{
        std::pair{&w.query_a, 1},      std::pair{&w.query_b, 1},  std::pair{&w.window_kv, 1},
        std::pair{&w.output_a, out_g}, std::pair{&w.output_b, 1}, std::pair{&w.index_query, 1},
    };
}
size_t sc_bytes(Matrix m, int g) {
    return static_cast<size_t>(pad_rows(m.rows / g)) * m.cols / kScW * g;
}
SglangOpsDeepSeekMatrixV1 to_abi(Matrix m) noexcept {
    return {m.data, m.scales, m.rows, m.cols, static_cast<uint8_t>(m.format)};
}
void run_wide_gemm(const SglangOpsDeepSeekWideProjV1& op, bool use_1sm, cudaStream_t s) {
    SglangErrorV1 err{};
    if (ops_deepseek_v41().linear.wide_gemm(&op, use_1sm ? 1 : 0, s, &err) != 0)
        throw std::runtime_error(err.message[0] != '\0' ? err.message
                                                        : "Wide projection GEMM failed");
}
}
WideAttentionProjection::WideAttentionProjection(WideProjectionConfig cfg)
    : device_(cfg.device), out_groups_(cfg.out_groups) {
    cudaDeviceProp p{};
    check_cuda(cudaGetDeviceProperties(&p, cfg.device));
    if (p.major == 10 && p.minor == 0 && p.multiProcessorCount == 148)
        sm_count_ = p.multiProcessorCount;
}
bool WideAttentionProjection::enabled(int32_t rows) const noexcept {
    return sm_count_ != 0 && rows >= wide_projection_threshold;
}
bool WideAttentionProjection::prepared() const noexcept {
    return weight_scales_.size() != 0;
}
void WideAttentionProjection::prepare(std::span<WideAttentionWeights> weights, cudaStream_t s) {
    if (prepared())
        return;
    size_t bytes = 0;
    for (auto& l : weights)
        for (const auto [m, g] : projs(l, out_groups_))
            if (m->data != nullptr && m->format == WeightFormat::mxfp8)
                bytes += sc_bytes(*m, g);
    weight_scales_.reserve(device_, bytes);
    auto* dst = static_cast<uint8_t*>(weight_scales_.data());
    for (auto& l : weights)
        for (const auto [m, g] : projs(l, out_groups_)) {
            if (m->data == nullptr || m->format != WeightFormat::mxfp8)
                continue;
            check_cuda(ops_deepseek_v41().linear.wide_swizzle_scales(m->scales, dst, m->rows / g,
                                                                     m->cols / kScW, g, 1, s));
            m->scales = dst;
            dst += sc_bytes(*m, g);
        }
}
void WideAttentionProjection::reserve() {
    const auto r = static_cast<size_t>(wide_projection_tile);
    const auto pr = static_cast<size_t>(wide_projection_preq_rows);
    const size_t inter_w = static_cast<size_t>(out_groups_) * output_rank;
    const size_t in_w = std::max(static_cast<size_t>(hidden_width), inter_w);
    const size_t sc_w = std::max(static_cast<size_t>(4096) * out_groups_, in_w) / kScW;
    input_.reserve(device_, r * in_w), scales_.reserve(device_, r * sc_w),
        intermediate_.reserve(device_, r * inter_w * bf16_bytes),
        preq_input_.reserve(device_, pr * hidden_width),
        preq_scales_.reserve(device_, pr * (hidden_width / kScW));
}
MhcFp8Out WideAttentionProjection::fp8_stage() const noexcept {
    if (!prepared() || preq_input_.data() == nullptr || preq_scales_.data() == nullptr)
        return {};
    return MhcFp8Out(static_cast<uint8_t*>(preq_input_.data()), nullptr,
                     static_cast<uint8_t*>(preq_scales_.data()), nullptr);
}
void WideAttentionProjection::project(Matrix w, const WideProjectionBatch& b) const {
    auto* in = static_cast<uint8_t*>(input_.data());
    auto* sc = static_cast<uint8_t*>(scales_.data());
    check_cuda(ops_deepseek_v41().linear.wide_pack_bf16(b.input, in, sc, b.rows, w.cols, b.stream));
    run_wide_gemm({in, sc, to_abi(w), b.output, b.rows, 1, sm_count_, device_}, false, b.stream);
}
void WideAttentionProjection::project_prequant(Matrix w, const WideProjectionBatch& b) const {
    const auto* in = static_cast<const uint8_t*>(input_.data());
    const auto* sc = static_cast<const uint8_t*>(scales_.data());
    run_wide_gemm({in, sc, to_abi(w), b.output, b.rows, 1, sm_count_, device_}, false, b.stream);
}
void WideAttentionProjection::project_prequant_1sm(Matrix w, const WideProjectionBatch& b) const {
    const auto* in = static_cast<const uint8_t*>(input_.data());
    const auto* sc = static_cast<const uint8_t*>(scales_.data());
    run_wide_gemm({in, sc, to_abi(w), b.output, b.rows, 1, sm_count_, device_}, true, b.stream);
}
void WideAttentionProjection::project_prequant_input(Matrix w, const WideProjectionBatch& b,
                                                     int32_t row_offset, bool use_1sm) const {
    const auto* in = static_cast<const uint8_t*>(preq_input_.data()) +
                     (static_cast<size_t>(row_offset) * hidden_width);
    const auto* sc = static_cast<const uint8_t*>(preq_scales_.data()) +
                     (static_cast<size_t>(row_offset) * (hidden_width / kScW));
    run_wide_gemm({in, sc, to_abi(w), b.output, b.rows, 1, sm_count_, device_}, use_1sm, b.stream);
}
bool WideAttentionProjection::try_project_1sm(Matrix w, const WideProjectionBatch& b) const {
    int32_t min_rows = 1;
    if (w.rows >= 32768)
        min_rows = 128;
    else if (w.rows >= 8192)
        min_rows = 24;
    if (b.rows < min_rows || b.rows >= wide_projection_min_rows || !prepared())
        return false;
    auto* in = static_cast<uint8_t*>(input_.data());
    auto* sc = static_cast<uint8_t*>(scales_.data());
    check_cuda(ops_deepseek_v41().linear.wide_pack_bf16(b.input, in, sc, b.rows, w.cols, b.stream));
    run_wide_gemm({in, sc, to_abi(w), b.output, b.rows, 1, sm_count_, device_}, true, b.stream);
    return true;
}
bool WideAttentionProjection::try_project_output_1sm(const WideAttentionWeights& w,
                                                     const uint8_t* in_sc,
                                                     const WideProjectionBatch& b) const {
    if (b.rows <= 0 || b.rows >= wide_projection_min_rows || !prepared())
        return false;
    auto* in = static_cast<uint8_t*>(input_.data());
    auto* sc = static_cast<uint8_t*>(scales_.data());
    check_cuda(ops_deepseek_v41().linear.wide_swizzle_scales(
        in_sc, sc, b.rows, w.output_a.cols / kScW, out_groups_, 0, b.stream));
    run_wide_gemm(
        {
            static_cast<const uint8_t*>(b.input),
            sc,
            to_abi(w.output_a),
            intermediate_.data(),
            b.rows,
            out_groups_,
            sm_count_,
            device_,
        },
        true, b.stream);
    check_cuda(ops_deepseek_v41().linear.wide_pack_bf16(intermediate_.data(), in, sc, b.rows,
                                                        w.output_b.cols, b.stream));
    run_wide_gemm({in, sc, to_abi(w.output_b), b.output, b.rows, 1, sm_count_, device_}, true,
                  b.stream);
    return true;
}
void WideAttentionProjection::project_output(const WideAttentionWeights& w, const uint8_t* in_sc,
                                             const WideProjectionBatch& b) const {
    auto* in = static_cast<uint8_t*>(input_.data());
    auto* sc = static_cast<uint8_t*>(scales_.data());
    check_cuda(ops_deepseek_v41().linear.wide_swizzle_scales(
        in_sc, sc, b.rows, w.output_a.cols / kScW, out_groups_, 0, b.stream));
    run_wide_gemm(
        {
            static_cast<const uint8_t*>(b.input),
            sc,
            to_abi(w.output_a),
            intermediate_.data(),
            b.rows,
            out_groups_,
            sm_count_,
            device_,
        },
        false, b.stream);
    check_cuda(ops_deepseek_v41().linear.wide_pack_bf16(intermediate_.data(), in, sc, b.rows,
                                                        w.output_b.cols, b.stream));
    run_wide_gemm({in, sc, to_abi(w.output_b), b.output, b.rows, 1, sm_count_, device_}, false,
                  b.stream);
}
size_t WideAttentionProjection::device_bytes() const noexcept {
    return input_.size() + scales_.size() + intermediate_.size() + weight_scales_.size() +
           preq_input_.size() + preq_scales_.size();
}
}
