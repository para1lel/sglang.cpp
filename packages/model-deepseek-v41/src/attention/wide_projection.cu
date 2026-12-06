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
namespace wide_projection {
namespace {
using Input = cutlass::float_e4m3_t;
using Scale = cutlass::float_ue8m0_t;
using Output = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
constexpr int scale_width = 32, scale_rows = 128, scale_tile_cols = 4;
constexpr int out_groups = 8, inter_width = 8192;
constexpr unsigned threads = 256;
struct PackedProjection {
    const uint8_t *input, *scales;
    Matrix weight;
    void* output;
    int rows, groups, sm_count;
};
template <typename Columns = cute::_256>
void launch(const PackedProjection& op, cudaStream_t stream) {
    using Tile = cute::Shape<cute::_256, Columns, cute::_128>;
    using Cluster = cute::Shape<cute::_2, cute::_1, cute::_1>;
    using Epi = cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Tile, Cluster,
        cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, Row, 8, Output, Row, 8,
        cutlass::epilogue::TmaWarpSpecialized2Sm>::CollectiveOp;
    using Main = cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, cute::tuple<Input, Scale>,
        Row, 16, cute::tuple<Input, Scale>, Column, 16, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epi::SharedStorage)>,
        cutlass::gemm::KernelTmaWarpSpecialized2SmMxf8f6f4Sm100>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Main, Epi,
                                                        cutlass::gemm::PersistentScheduler>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    using Sfg = Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
    const int n = op.weight.rows / op.groups;
    const int k = op.weight.cols;
    typename Gemm::Arguments args{};
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = cute::make_shape(op.rows, n, k, op.groups);
    args.mainloop.ptr_A = reinterpret_cast<const Input*>(op.input);
    args.mainloop.ptr_B = static_cast<const Input*>(op.weight.data);
    args.mainloop.ptr_SFA = reinterpret_cast<const Scale*>(op.scales);
    args.mainloop.ptr_SFB = reinterpret_cast<const Scale*>(op.weight.scales);
    args.mainloop.dA = cute::make_int_tuple_from<typename Kernel::StrideA>(k * op.groups, k);
    args.mainloop.dB = cute::make_int_tuple_from<typename Kernel::StrideB>(k, n * k);
    args.mainloop.layout_SFA = Sfg::tile_atom_to_shape_SFA(args.problem_shape);
    args.mainloop.layout_SFB = Sfg::tile_atom_to_shape_SFB(args.problem_shape);
    args.epilogue.ptr_D = static_cast<Output*>(op.output);
    args.epilogue.dC = cute::make_int_tuple_from<typename Kernel::StrideC>(n * op.groups, n);
    args.epilogue.dD = args.epilogue.dC;
    args.epilogue.thread.alpha = 1.0F;
    args.epilogue.thread.beta = 0.0F;
    args.hw_info.sm_count = op.sm_count;
    args.hw_info.cluster_shape = dim3(2, 1, 1);
    args.hw_info.cluster_shape_fallback = args.hw_info.cluster_shape;
    args.scheduler.max_swizzle_size = 1;
    Gemm gemm;
    const auto status = gemm.run(args, nullptr, stream);
    if (status != cutlass::Status::kSuccess)
        throw std::runtime_error(cutlassGetStatusString(status));
}
__host__ __device__ int padded_rows(int rows) {
    return (rows + scale_rows - 1) / scale_rows * scale_rows;
}
__device__ int scale_offset(int r, int c, int cols) {
    const int tile = (r / scale_rows * (cols / scale_tile_cols)) + (c / scale_tile_cols);
    return (tile * 512) + (r % 32 * 16) + (r % scale_rows / 32 * 4) + (c % 4);
}
struct ScalePack {
    const uint8_t* input;
    uint8_t* output;
    int rows, cols, groups;
    bool weight;
};
__global__ void pack_scales(ScalePack p) {
    const auto idx = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int gs = padded_rows(p.rows) * p.cols;
    if (idx >= gs * p.groups)
        return;
    const int g = idx / gs;
    const int r = idx % gs / p.cols;
    const int c = idx % p.cols;
    const int src = p.weight ? (((g * p.rows) + r) / scale_width) : ((r * p.groups) + g);
    p.output[(g * gs) + scale_offset(r, c, p.cols)] = r < p.rows ? p.input[(src * p.cols) + c] : 0;
}
void swizzle(const ScalePack& p, cudaStream_t stream) {
    const auto n = static_cast<unsigned>(padded_rows(p.rows) * p.cols * p.groups);
    pack_scales<<<(n + threads - 1) / threads, threads, 0, stream>>>(p);
    check_cuda(cudaGetLastError());
}
struct QuantShape {
    int rows;
    int cols;
};
__global__ void quantize(const uint2* in, uint32_t* out, uint8_t* scales, QuantShape shape) {
    const auto idx = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int blk = idx / 8;
    const int row = blk / shape.cols;
    if (row >= padded_rows(shape.rows))
        return;
    const int off = scale_offset(row, blk % shape.cols, shape.cols);
    if (row >= shape.rows) {
        if (idx % 8 == 0)
            scales[off] = 0;
        return;
    }
    const uint2 v = in[idx];
    const float a = __uint_as_float(v.x << 16U);
    const float b = __uint_as_float(v.x & 0xffff0000U);
    const float c = __uint_as_float(v.y << 16U);
    const float d = __uint_as_float(v.y & 0xffff0000U);
    auto m = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    const unsigned mask = 0xffU << (threadIdx.x & 24U);
    for (int delta = 4; delta > 0; delta /= 2)
        m = fmaxf(m, __shfl_xor_sync(mask, m, delta));
    const auto exp =
        ((__float_as_uint(fmaxf(m, 1.e-4F) * (1.0F / 448.0F)) + 0x007fffffU) & 0x7f800000U) >> 23U;
    const float inv = exp == 255 ? 0.0F : __uint_as_float((254U - exp) << 23U);
    out[idx] = __nv_cvt_float2_to_fp8x2({a * inv, b * inv}, __NV_SATFINITE, __NV_E4M3) |
               (static_cast<unsigned>(
                    __nv_cvt_float2_to_fp8x2({c * inv, d * inv}, __NV_SATFINITE, __NV_E4M3))
                << 16U);
    if (idx % 8 == 0)
        scales[off] = static_cast<uint8_t>(exp);
}
void pack_bf16(const void* in, uint8_t* out, uint8_t* scales, int rows, int width,
               cudaStream_t stream) {
    const auto n = static_cast<unsigned>(padded_rows(rows) * width / 4);
    quantize<<<(n + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<const uint2*>(in), reinterpret_cast<uint32_t*>(out), scales,
        {rows, width / scale_width});
    check_cuda(cudaGetLastError());
}
auto projections(WideAttentionWeights& w) {
    return std::array{
        std::pair{&w.query_a, 1},           std::pair{&w.query_b, 1},  std::pair{&w.window_kv, 1},
        std::pair{&w.output_a, out_groups}, std::pair{&w.output_b, 1},
    };
}
size_t scale_bytes(Matrix m, int groups) {
    return static_cast<size_t>(padded_rows(m.rows / groups)) * m.cols / scale_width * groups;
}
}
}
WideAttentionProjection::WideAttentionProjection(int device) : device_(device) {
    cudaDeviceProp p{};
    check_cuda(cudaGetDeviceProperties(&p, device));
    if (p.major == 10 && p.minor == 0 && p.multiProcessorCount == 148)
        sm_count_ = p.multiProcessorCount;
}
bool WideAttentionProjection::enabled(int32_t rows) const noexcept {
    return sm_count_ != 0 && rows >= wide_projection_threshold;
}
bool WideAttentionProjection::prepared() const noexcept {
    return weight_scales_.size() != 0;
}
void WideAttentionProjection::prepare(std::span<WideAttentionWeights> weights,
                                      cudaStream_t stream) {
    using namespace wide_projection;
    if (prepared())
        return;
    size_t bytes = 0;
    for (auto& layer : weights)
        for (const auto [m, g] : projections(layer))
            bytes += scale_bytes(*m, g);
    weight_scales_.reserve(device_, bytes);
    auto* dst = static_cast<uint8_t*>(weight_scales_.data());
    for (auto& layer : weights) {
        for (const auto [m, g] : projections(layer)) {
            swizzle({m->scales, dst, m->rows / g, m->cols / scale_width, g, true}, stream);
            m->scales = dst;
            dst += scale_bytes(*m, g);
        }
    }
}
void WideAttentionProjection::reserve() {
    using namespace wide_projection;
    const auto rows = static_cast<size_t>(wide_projection_tile);
    input_.reserve(device_, rows * inter_width);
    scales_.reserve(device_, rows * (4096 * out_groups / scale_width));
    intermediate_.reserve(device_, rows * inter_width * sizeof(Output));
}
void WideAttentionProjection::project(Matrix weight, const WideProjectionBatch& b) const {
    using namespace wide_projection;
    auto* in = static_cast<uint8_t*>(input_.data());
    auto* sc = static_cast<uint8_t*>(scales_.data());
    pack_bf16(b.input, in, sc, b.rows, weight.cols, b.stream);
    launch({in, sc, weight, b.output, b.rows, 1, sm_count_}, b.stream);
}
bool WideAttentionProjection::try_project_packed_output(Matrix weight, const uint8_t* in_scales,
                                                        const WideProjectionBatch& b) const {
    using namespace wide_projection;
    if (b.rows <= 32 || b.rows > scale_rows || !prepared())
        return false;
    auto* sc = static_cast<uint8_t*>(scales_.data());
    swizzle({in_scales, sc, b.rows, weight.cols / scale_width, 1, false}, b.stream);
    launch<cute::_128>(
        {static_cast<const uint8_t*>(b.input), sc, weight, b.output, b.rows, 1, sm_count_},
        b.stream);
    return true;
}
void WideAttentionProjection::project_output(const WideAttentionWeights& w,
                                             const uint8_t* in_scales,
                                             const WideProjectionBatch& b) const {
    using namespace wide_projection;
    auto* in = static_cast<uint8_t*>(input_.data());
    auto* sc = static_cast<uint8_t*>(scales_.data());
    swizzle({in_scales, sc, b.rows, w.output_a.cols / scale_width, out_groups, false}, b.stream);
    launch(
        {
            static_cast<const uint8_t*>(b.input),
            sc,
            w.output_a,
            intermediate_.data(),
            b.rows,
            out_groups,
            sm_count_,
        },
        b.stream);
    pack_bf16(intermediate_.data(), in, sc, b.rows, w.output_b.cols, b.stream);
    launch({in, sc, w.output_b, b.output, b.rows, 1, sm_count_}, b.stream);
}
size_t WideAttentionProjection::device_bytes() const noexcept {
    return input_.size() + scales_.size() + intermediate_.size() + weight_scales_.size();
}
}
