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
bool has_fused_wkv_qa(const WideAttentionWeights& w) noexcept {
    return w.wkv_qa.data != nullptr && w.wkv_qa.format == WeightFormat::mxfp8 &&
           w.wkv_qa.rows == head_width + query_rank && w.wkv_qa.cols == hidden_width;
}
auto non_fused_projs(WideAttentionWeights& w, int out_g) {
    return std::array{
        std::pair{&w.query_b, 1},
        std::pair{&w.output_a, out_g},
        std::pair{&w.output_b, 1},
        std::pair{&w.index_query, 1},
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
bool WideAttentionProjection::supported() const noexcept {
    return sm_count_ != 0;
}
void WideAttentionProjection::prepare(std::span<WideAttentionWeights> weights, cudaStream_t s,
                                      Matrix* extra) {
    if (prepared() || sm_count_ == 0)
        return;
    const auto add_sz = [](size_t& b, Matrix m, int g) {
        if (m.data != nullptr && m.format == WeightFormat::mxfp8)
            b += sc_bytes(m, g);
    };
    size_t bytes = 0;
    for (auto& l : weights) {
        if (has_fused_wkv_qa(l)) {
            add_sz(bytes, l.wkv_qa, 1);
        } else {
            add_sz(bytes, l.window_kv, 1);
            add_sz(bytes, l.query_a, 1);
        }
        for (const auto [m, g] : non_fused_projs(l, out_groups_))
            add_sz(bytes, *m, g);
    }
    if (extra != nullptr)
        add_sz(bytes, *extra, 1);
    if (bytes == 0)
        return;
    weight_scales_.reserve(device_, bytes);
    auto* dst = static_cast<uint8_t*>(weight_scales_.data());
    const auto swizzle_one = [&](Matrix& m, int g) {
        if (m.data == nullptr || m.format != WeightFormat::mxfp8)
            return;
        check_cuda(ops_deepseek_v41().linear.wide_swizzle_scales(m.scales, dst, m.rows / g,
                                                                 m.cols / kScW, g, 1, s));
        m.scales = dst;
        dst += sc_bytes(m, g);
    };
    for (auto& l : weights) {
        if (has_fused_wkv_qa(l)) {
            const auto* const base = dst;
            swizzle_one(l.wkv_qa, 1);
            l.window_kv.scales = base;
            l.query_a.scales = base + (static_cast<size_t>(head_width) * (hidden_width / kScW));
        } else {
            swizzle_one(l.window_kv, 1);
            swizzle_one(l.query_a, 1);
        }
        for (const auto [m, g] : non_fused_projs(l, out_groups_))
            swizzle_one(*m, g);
    }
    if (extra != nullptr)
        swizzle_one(*extra, 1);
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
void WideAttentionProjection::reserve_compact(CompactProjectionSpec spec) {
    const auto r = static_cast<size_t>(pad_rows(spec.max_rows));
    const size_t in_w =
        std::max(static_cast<size_t>(spec.max_cols), static_cast<size_t>(spec.max_grouped_cols));
    input_.reserve(device_, static_cast<size_t>(spec.max_rows) * in_w);
    scales_.reserve(device_, r * (in_w / kScW));
    if (spec.max_grouped_cols > 0)
        intermediate_.reserve(device_, static_cast<size_t>(spec.max_rows) *
                                           (static_cast<size_t>(spec.max_grouped_cols) / kScW));
}
void WideAttentionProjection::pack_bf16(const void* in, int32_t rows, int32_t cols,
                                        cudaStream_t s) const {
    check_cuda(ops_deepseek_v41().linear.wide_pack_bf16(in, static_cast<uint8_t*>(input_.data()),
                                                        static_cast<uint8_t*>(scales_.data()), rows,
                                                        cols, s));
}
void WideAttentionProjection::split_wkv_qa(WkvQaSplit op) {
    constexpr int32_t kKvB = head_width * static_cast<int32_t>(bf16_bytes);
    constexpr int32_t kQaB = query_rank * static_cast<int32_t>(bf16_bytes);
    constexpr auto kRowB = int64_t{kKvB + kQaB};
    const auto* src = static_cast<const uint8_t*>(op.src);
    check_cuda(copy_cache_rows_layers(src, nullptr, nullptr, op.kv, 1, kKvB, op.rows, kRowB, kKvB,
                                      op.stream));
    check_cuda(copy_cache_rows_layers(src + kKvB, nullptr, nullptr, op.qa, 1, kQaB, op.rows, kRowB,
                                      kQaB, op.stream));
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
    const int32_t min_rows = w.rows >= 8192 ? prefill_projection_min_rows : 1;
    if (b.rows < min_rows || b.rows >= wide_projection_min_rows || !prepared() ||
        w.data == nullptr || w.format != WeightFormat::mxfp8)
        return false;
    auto* in = static_cast<uint8_t*>(input_.data());
    auto* sc = static_cast<uint8_t*>(scales_.data());
    check_cuda(ops_deepseek_v41().linear.wide_pack_bf16(b.input, in, sc, b.rows, w.cols, b.stream));
    run_wide_gemm({in, sc, to_abi(w), b.output, b.rows, 1, sm_count_, device_}, true, b.stream);
    return true;
}
bool WideAttentionProjection::try_project_grouped_bf16_1sm(Matrix w,
                                                           const WideProjectionBatch& b) const {
    if (b.rows < prefill_projection_min_rows || b.rows >= wide_projection_min_rows || !prepared() ||
        w.data == nullptr || w.format != WeightFormat::mxfp8 || intermediate_.data() == nullptr)
        return false;
    auto* in = static_cast<uint8_t*>(input_.data());
    auto* raw_sc = static_cast<uint8_t*>(intermediate_.data());
    auto* sc = static_cast<uint8_t*>(scales_.data());
    const auto vals = static_cast<int64_t>(b.rows) * out_groups_ * w.cols;
    check_cuda(
        ops_deepseek_v41().linear.quantize_prefill_mxfp8(b.input, in, raw_sc, vals, b.stream));
    check_cuda(ops_deepseek_v41().linear.wide_swizzle_scales(raw_sc, sc, b.rows, w.cols / kScW,
                                                             out_groups_, 0, b.stream));
    run_wide_gemm({in, sc, to_abi(w), b.output, b.rows, out_groups_, sm_count_, device_}, true,
                  b.stream);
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
