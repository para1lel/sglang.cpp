#include "sglang/model_deepseek_v41/core.h"
#include "sglang/model_deepseek_v41/detail/ops_client.h"
#include <stdexcept>
#include <string>
namespace sglang::deepseek_v41 {
namespace {
constexpr int kSink = 20, kResW = hc_streams * hidden_width;
constexpr float kMixEps = 1e-6F;
}
size_t mhc_tf32_scratch_bytes(int rows) noexcept {
    return ops_deepseek_v41().mhc.mhc_tf32_scratch_bytes(rows);
}
void mhc_mix_tf32(const MhcWeights& w, const void* res, float* cur, float* dots, int rows,
                  cudaStream_t s) {
    check_cuda(ops_deepseek_v41().mhc.mhc_mix_tf32(w.projection, w.scale, w.base, res, cur, dots,
                                                   rows, s));
}
bool mhc_shifted_post(const MhcWeights& w, const MhcPrenormBatch& b, const void* br, void* post) {
    if (ops_deepseek_v41().mhc.mhc_shifted_supported(b.rows) == 0 || w.packed == nullptr)
        return false;
    const SglangOpsDeepSeekMhcShiftedV1 req{
        w.scale,   w.base,  w.norm, w.packed, b.residual, b.previous,
        b.current, b.input, br,     post,     b.rows,
    };
    check_cuda(ops_deepseek_v41().mhc.mhc_launch_shifted(&req, 1, b.stream));
    return true;
}
bool mhc_shifted_post_fp8(const MhcWeights& w, const MhcPrenormBatch& b, const void* br, void* post,
                          MhcFp8Out fp8) {
    if (fp8.values == nullptr)
        return mhc_shifted_post(w, b, br, post), false;
    if (ops_deepseek_v41().mhc.mhc_shifted_supported(b.rows) == 0 || w.packed == nullptr)
        return false;
    const SglangOpsDeepSeekMhcShiftedV1 req{
        w.scale,   w.base,  w.norm, w.packed, b.residual, b.previous,
        b.current, b.input, br,     post,     b.rows,
    };
    const SglangOpsDeepSeekMhcFp8OutV1 out{
        fp8.values,
        fp8.row_scales,
        fp8.swizzled_scales,
        fp8.req_rows,
    };
    check_cuda(ops_deepseek_v41().mhc.mhc_launch_shifted_fp8(&req, &out, 1, b.stream));
    return true;
}
bool mhc_ar_shifted_supported(int rows) noexcept {
    return ops_deepseek_v41().mhc.mhc_ar_shifted_supported(rows) != 0;
}
bool mhc_ar_shifted_post(const MhcWeights& w, const MhcPrenormBatch& b, const void* br, void* post,
                         const SglangGpuMnnvlHandlesV2& ar, int rank) {
    if ((ar.num_ranks != 2 && ar.num_ranks != 4) || rank < 0 || rank >= ar.num_ranks ||
        w.packed == nullptr || ops_deepseek_v41().mhc.mhc_ar_shifted_supported(b.rows) == 0)
        return false;
    const SglangOpsDeepSeekMhcShiftedV1 req{
        w.scale,   w.base,  w.norm, w.packed, b.residual, b.previous,
        b.current, b.input, br,     post,     b.rows,
    };
    SglangOpsDeepSeekArPeersV1 peers{};
    for (int r = 0; r < ar.num_ranks; ++r)
        peers.uc_ptrs[r] = ar.uc_ptrs[r], peers.flags[r] = ar.flags[r];
    peers.num_ranks = ar.num_ranks, peers.rank = rank,
    peers.buffer_size_bytes = ar.buffer_size_bytes;
    check_cuda(ops_deepseek_v41().mhc.mhc_launch_ar_shifted(&req, &peers, b.stream));
    return true;
}
void mhc_shifted(const MhcWeights& w, const MhcPrenormBatch& b) {
    if (ops_deepseek_v41().mhc.mhc_shifted_supported(b.rows) != 0 && w.packed != nullptr) {
        const SglangOpsDeepSeekMhcShiftedV1 req{
            w.scale,   w.base,  w.norm,  w.packed, b.residual, b.previous,
            b.current, b.input, nullptr, nullptr,  b.rows,
        };
        check_cuda(ops_deepseek_v41().mhc.mhc_launch_shifted(&req, 0, b.stream));
        return;
    }
    begin_mhc(w, b.residual, b.previous, b.current, b.input, b.rows, b.stream, MhcPrecision::tf32,
              b.scratch);
}
bool mhc_shifted_fp8(const MhcWeights& w, const MhcPrenormBatch& b, MhcFp8Out fp8) {
    if (fp8.values != nullptr && ops_deepseek_v41().mhc.mhc_shifted_supported(b.rows) != 0 &&
        w.packed != nullptr) {
        const SglangOpsDeepSeekMhcShiftedV1 req{
            w.scale,   w.base,  w.norm,  w.packed, b.residual, b.previous,
            b.current, b.input, nullptr, nullptr,  b.rows,
        };
        const SglangOpsDeepSeekMhcFp8OutV1 out{
            fp8.values,
            fp8.row_scales,
            fp8.swizzled_scales,
            fp8.req_rows,
        };
        check_cuda(ops_deepseek_v41().mhc.mhc_launch_shifted_fp8(&req, &out, 0, b.stream));
        return true;
    }
    mhc_shifted(w, b);
    return false;
}
MhcWeights load_mhc(const RankWeights& w, std::string_view pfx, MhcBranch branch) {
    const int dev = w.device();
    const DeviceGuard guard(dev);
    check_cuda(ops_deepseek_v41().mhc.mhc_prepare_shifted(dev));
    const bool attn = branch == MhcBranch::attention;
    const std::string p(pfx);
    const std::string hc = p + (attn ? ".hc_attn" : ".hc_ffn");
    const Matrix proj = w.at(hc + "_fn");
    const Matrix sc = w.at(hc + "_scale");
    const Matrix base = w.at(hc + "_base");
    const Matrix norm = w.at(p + (attn ? ".attn_norm.weight" : ".ffn_norm.weight"));
    if (proj.rows != hc_coefficients || proj.cols != kResW || proj.format != WeightFormat::fp32 ||
        sc.rows != 3 || sc.cols != 1 || sc.format != WeightFormat::fp32 ||
        base.rows != hc_coefficients || base.cols != 1 || base.format != WeightFormat::fp32 ||
        norm.rows != hidden_width || norm.cols != 1 || norm.format != WeightFormat::bf16)
        throw std::invalid_argument("Invalid DeepSeek mHC tensors at " + hc);
    auto packed =
        std::make_shared<DeviceBuffer>(dev, ops_deepseek_v41().mhc.mhc_packed_proj_bytes());
    check_cuda(ops_deepseek_v41().mhc.mhc_pack_proj(static_cast<const float*>(proj.data),
                                                    packed->data(), nullptr));
    check_cuda(cudaStreamSynchronize(nullptr));
    const void* packed_ptr = packed->data();
    return {
        static_cast<const float*>(proj.data),
        static_cast<const float*>(sc.data),
        static_cast<const float*>(base.data),
        norm.data,
        packed_ptr,
        std::move(packed),
    };
}
void begin_mhc(const MhcWeights& w, const void* res, const float* prev, float* cur, void* in,
               int rows, cudaStream_t s, MhcPrecision prec, float* scratch) {
    if (prec == MhcPrecision::tf32 && scratch != nullptr)
        mhc_mix_tf32(w, res, cur, scratch, rows, s);
    else
        check_cuda(mhc_mix(res, w.projection, w.scale, w.base, cur, rows, hidden_width, rms_epsilon,
                           kMixEps, kSink, s, prec));
    check_cuda(mhc_pre_rms_norm(res, prev != nullptr ? prev : cur, w.norm, in, rows, hidden_width,
                                rms_epsilon, s));
}
void finish_mhc(const void* out, void* res, const float* cur, int rows, cudaStream_t s) {
    check_cuda(mhc_post(out, res, cur, res, rows, hidden_width, s));
}
}
