#include "sglang/model_deepseek_v41/attention.h"
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <array>
#include <stdexcept>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
using Input = cutlass::float_e4m3_t;
using Scale = cutlass::float_ue8m0_t;
using Output = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
constexpr int kScW = 32, kScR = 128, kScTc = 4, kOutG = 8, kInterW = 8192;
constexpr unsigned kThr = 256;
struct PackedProj {
    const uint8_t *in, *sc;
    Matrix w;
    void* out;
    int rows, groups, sms;
};
template <typename Cols = cute::_256> void launch(const PackedProj& op, cudaStream_t s) {
    using Tile = cute::Shape<cute::_256, Cols, cute::_128>;
    using Cl = cute::Shape<cute::_2, cute::_1, cute::_1>;
    using Epi = cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Tile, Cl,
        cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, Row, 8, Output, Row, 8,
        cutlass::epilogue::TmaWarpSpecialized2Sm>::CollectiveOp;
    using Main = cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, cute::tuple<Input, Scale>,
        Row, 16, cute::tuple<Input, Scale>, Column, 16, float, Tile, Cl,
        cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epi::SharedStorage)>,
        cutlass::gemm::KernelTmaWarpSpecialized2SmMxf8f6f4Sm100>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Main, Epi,
                                                        cutlass::gemm::PersistentScheduler>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    using Sfg = Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
    const int n = op.w.rows / op.groups;
    const int k = op.w.cols;
    typename Gemm::Arguments args{};
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm,
    args.problem_shape = cute::make_shape(op.rows, n, k, op.groups),
    args.mainloop.ptr_A = reinterpret_cast<const Input*>(op.in),
    args.mainloop.ptr_B = static_cast<const Input*>(op.w.data),
    args.mainloop.ptr_SFA = reinterpret_cast<const Scale*>(op.sc),
    args.mainloop.ptr_SFB = reinterpret_cast<const Scale*>(op.w.scales),
    args.mainloop.dA = cute::make_int_tuple_from<typename Kernel::StrideA>(k * op.groups, k),
    args.mainloop.dB = cute::make_int_tuple_from<typename Kernel::StrideB>(k, n * k),
    args.mainloop.layout_SFA = Sfg::tile_atom_to_shape_SFA(args.problem_shape),
    args.mainloop.layout_SFB = Sfg::tile_atom_to_shape_SFB(args.problem_shape),
    args.epilogue.ptr_D = static_cast<Output*>(op.out),
    args.epilogue.dC = args.epilogue.dD =
        cute::make_int_tuple_from<typename Kernel::StrideC>(n * op.groups, n),
    args.epilogue.thread.alpha = 1.0F, args.epilogue.thread.beta = 0.0F,
    args.hw_info.sm_count = op.sms,
    args.hw_info.cluster_shape = args.hw_info.cluster_shape_fallback = dim3(2, 1, 1),
    args.scheduler.max_swizzle_size = 1;
    if (const auto st = Gemm{}.run(args, nullptr, s); st != cutlass::Status::kSuccess)
        throw std::runtime_error(cutlassGetStatusString(st));
}
__host__ __device__ int pad_rows(int r) {
    return (r + kScR - 1) / kScR * kScR;
}
__device__ int sc_off(int r, int c, int cols) {
    return ((((r / kScR) * (cols / kScTc)) + (c / kScTc)) * 512) + (r % 32 * 16) +
           (r % kScR / 32 * 4) + (c % 4);
}
struct ScalePack {
    const uint8_t* in;
    uint8_t* out;
    int rows, cols, groups;
    bool weight;
};
__global__ void pack_scales(ScalePack p) {
    const auto idx = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int gs = pad_rows(p.rows) * p.cols;
    if (idx >= gs * p.groups)
        return;
    const int g = idx / gs;
    const int r = idx % gs / p.cols;
    const int c = idx % p.cols;
    const int src = p.weight ? (((g * p.rows) + r) / kScW) : ((r * p.groups) + g);
    p.out[(g * gs) + sc_off(r, c, p.cols)] = r < p.rows ? p.in[(src * p.cols) + c] : 0;
}
void swizzle(const ScalePack& p, cudaStream_t s) {
    const auto n = static_cast<unsigned>(pad_rows(p.rows) * p.cols * p.groups);
    pack_scales<<<(n + kThr - 1) / kThr, kThr, 0, s>>>(p);
    check_cuda(cudaGetLastError());
}
__global__ void quantize(const uint2* in, uint32_t* out, uint8_t* sc, int2 sh) {
    const auto idx = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int blk = idx / 8;
    const int row = blk / sh.y;
    if (row >= pad_rows(sh.x))
        return;
    const int off = sc_off(row, blk % sh.y, sh.y);
    if (row >= sh.x) {
        if (idx % 8 == 0)
            sc[off] = 0;
        return;
    }
    const uint2 v = in[idx];
    const float a = __uint_as_float(v.x << 16U);
    const float b = __uint_as_float(v.x & 0xffff0000U);
    const float c = __uint_as_float(v.y << 16U);
    const float d = __uint_as_float(v.y & 0xffff0000U);
    auto m = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    const unsigned mask = 0xffU << (threadIdx.x & 24U);
    for (int dl = 4; dl > 0; dl /= 2)
        m = fmaxf(m, __shfl_xor_sync(mask, m, dl));
    const auto exp =
        ((__float_as_uint(fmaxf(m, 1.e-4F) * (1.0F / 448.0F)) + 0x007fffffU) & 0x7f800000U) >> 23U;
    const float inv = exp == 255 ? 0.0F : __uint_as_float((254U - exp) << 23U);
    out[idx] = __nv_cvt_float2_to_fp8x2({a * inv, b * inv}, __NV_SATFINITE, __NV_E4M3) |
               (static_cast<unsigned>(
                    __nv_cvt_float2_to_fp8x2({c * inv, d * inv}, __NV_SATFINITE, __NV_E4M3))
                << 16U);
    if (idx % 8 == 0)
        sc[off] = static_cast<uint8_t>(exp);
}
void pack_bf16(const void* in, uint8_t* out, uint8_t* sc, int2 sh, cudaStream_t s) {
    const auto n = static_cast<unsigned>(pad_rows(sh.x) * sh.y / 4);
    quantize<<<(n + kThr - 1) / kThr, kThr, 0, s>>>(
        static_cast<const uint2*>(in), reinterpret_cast<uint32_t*>(out), sc, {sh.x, sh.y / kScW});
    check_cuda(cudaGetLastError());
}
auto projs(WideAttentionWeights& w) {
    return std::array{
        std::pair{&w.query_a, 1},      std::pair{&w.query_b, 1},  std::pair{&w.window_kv, 1},
        std::pair{&w.output_a, kOutG}, std::pair{&w.output_b, 1},
    };
}
size_t sc_bytes(Matrix m, int g) {
    return static_cast<size_t>(pad_rows(m.rows / g)) * m.cols / kScW * g;
}
}
WideAttentionProjection::WideAttentionProjection(int dev) : device_(dev) {
    cudaDeviceProp p{};
    check_cuda(cudaGetDeviceProperties(&p, dev));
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
        for (const auto [m, g] : projs(l))
            bytes += sc_bytes(*m, g);
    weight_scales_.reserve(device_, bytes);
    auto* dst = static_cast<uint8_t*>(weight_scales_.data());
    for (auto& l : weights)
        for (const auto [m, g] : projs(l))
            swizzle({m->scales, dst, m->rows / g, m->cols / kScW, g, true}, s),
                m->scales = dst, dst += sc_bytes(*m, g);
}
void WideAttentionProjection::reserve() {
    const auto r = static_cast<size_t>(wide_projection_tile);
    input_.reserve(device_, r * kInterW), scales_.reserve(device_, r * (4096 * kOutG / kScW)),
        intermediate_.reserve(device_, r * kInterW * sizeof(Output));
}
void WideAttentionProjection::project(Matrix w, const WideProjectionBatch& b) const {
    auto* in = static_cast<uint8_t*>(input_.data());
    auto* sc = static_cast<uint8_t*>(scales_.data());
    pack_bf16(b.input, in, sc, {b.rows, w.cols}, b.stream),
        launch({in, sc, w, b.output, b.rows, 1, sm_count_}, b.stream);
}
bool WideAttentionProjection::try_project_packed_output(Matrix w, const uint8_t* in_sc,
                                                        const WideProjectionBatch& b) const {
    if (b.rows <= 32 || b.rows > kScR || !prepared())
        return false;
    auto* sc = static_cast<uint8_t*>(scales_.data());
    swizzle({in_sc, sc, b.rows, w.cols / kScW, 1, false}, b.stream);
    launch<cute::_128>(
        {static_cast<const uint8_t*>(b.input), sc, w, b.output, b.rows, 1, sm_count_}, b.stream);
    return true;
}
void WideAttentionProjection::project_output(const WideAttentionWeights& w, const uint8_t* in_sc,
                                             const WideProjectionBatch& b) const {
    auto* in = static_cast<uint8_t*>(input_.data());
    auto* sc = static_cast<uint8_t*>(scales_.data());
    swizzle({in_sc, sc, b.rows, w.output_a.cols / kScW, kOutG, false}, b.stream);
    launch(
        {
            static_cast<const uint8_t*>(b.input),
            sc,
            w.output_a,
            intermediate_.data(),
            b.rows,
            kOutG,
            sm_count_,
        },
        b.stream);
    pack_bf16(intermediate_.data(), in, sc, {b.rows, w.output_b.cols}, b.stream),
        launch({in, sc, w.output_b, b.output, b.rows, 1, sm_count_}, b.stream);
}
size_t WideAttentionProjection::device_bytes() const noexcept {
    return input_.size() + scales_.size() + intermediate_.size() + weight_scales_.size();
}
}
