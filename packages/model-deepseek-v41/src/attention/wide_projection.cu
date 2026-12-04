#include "sglang/model_deepseek_v41/detail/attention/wide_projection.h"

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
using Arch = cutlass::arch::Sm100;

constexpr int scale_width = 32;
constexpr int scale_rows = 128;
constexpr int scale_tile_columns = 4;
constexpr int output_groups = 8;
constexpr int intermediate_width = 8192;
constexpr unsigned threads = 256;

struct PackedProjection {
    const uint8_t* input;
    const uint8_t* scales;
    Matrix weight;
    void* output;
    int rows;
    int groups;
    int sm_count;
};

template <typename Columns = cute::_256>
void launch(const PackedProjection& op, cudaStream_t stream) {
    using Tile = cute::Shape<cute::_256, Columns, cute::_128>;
    using Cluster = cute::Shape<cute::_2, cute::_1, cute::_1>;
    using Epilogue = cutlass::epilogue::collective::CollectiveBuilder<
        Arch, cutlass::arch::OpClassTensorOp, Tile, Cluster,
        cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, Row, 8, Output, Row, 8,
        cutlass::epilogue::TmaWarpSpecialized2Sm>::CollectiveOp;
    using Mainloop = cutlass::gemm::collective::CollectiveBuilder<
        Arch, cutlass::arch::OpClassBlockScaledTensorOp, cute::tuple<Input, Scale>, Row, 16,
        cute::tuple<Input, Scale>, Column, 16, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
        cutlass::gemm::KernelTmaWarpSpecialized2SmMxf8f6f4Sm100>::CollectiveOp;
    using Kernel =
        cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Mainloop, Epilogue,
                                             cutlass::gemm::PersistentScheduler>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    using ScaleLayout = Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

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
    args.mainloop.layout_SFA = ScaleLayout::tile_atom_to_shape_SFA(args.problem_shape);
    args.mainloop.layout_SFB = ScaleLayout::tile_atom_to_shape_SFB(args.problem_shape);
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

__device__ int scale_offset(int row, int column, int columns) {
    const int tile =
        (row / scale_rows * (columns / scale_tile_columns)) + (column / scale_tile_columns);
    return (tile * 512) + (row % 32 * 16) + (row % scale_rows / 32 * 4) + (column % 4);
}

struct ScalePack {
    const uint8_t* input;
    uint8_t* output;
    int rows;
    int columns;
    int groups;
    bool weight;
};

__global__ void pack_scales(ScalePack pack) {
    const auto index = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int group_size = padded_rows(pack.rows) * pack.columns;
    if (index >= group_size * pack.groups)
        return;
    const int group = index / group_size;
    const int row = index % group_size / pack.columns;
    const int col = index % pack.columns;
    const int source =
        pack.weight ? (((group * pack.rows) + row) / scale_width) : ((row * pack.groups) + group);
    pack.output[(group * group_size) + scale_offset(row, col, pack.columns)] =
        row < pack.rows ? pack.input[(source * pack.columns) + col] : 0;
}

void swizzle(const ScalePack& pack, cudaStream_t stream) {
    const auto count = static_cast<unsigned>(padded_rows(pack.rows) * pack.columns * pack.groups);
    pack_scales<<<(count + threads - 1) / threads, threads, 0, stream>>>(pack);
    check_cuda(cudaGetLastError(), "Swizzle persistent projection scales");
}

struct Quantization {
    const uint2* input;
    uint32_t* output;
    uint8_t* scales;
    int rows;
    int columns;
};

__global__ void quantize(Quantization pack) {
    constexpr int lanes = 8;
    const auto index = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int block = index / lanes;
    const int row = block / pack.columns;
    if (row >= padded_rows(pack.rows))
        return;
    const int offset = scale_offset(row, block % pack.columns, pack.columns);
    if (row >= pack.rows) {
        if (index % lanes == 0)
            pack.scales[offset] = 0;
        return;
    }
    const uint2 value = pack.input[index];
    const float a = __uint_as_float(value.x << 16U);
    const float b = __uint_as_float(value.x & 0xffff0000U);
    const float c = __uint_as_float(value.y << 16U);
    const float d = __uint_as_float(value.y & 0xffff0000U);
    auto maximum = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    const unsigned mask = 0xffU << (threadIdx.x & 24U);
    for (int delta = 4; delta > 0; delta /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, delta));
    const auto bits = __float_as_uint(fmaxf(maximum, 1.e-4F) * (1.0F / 448.0F));
    const auto exponent = ((bits + 0x007fffffU) & 0x7f800000U) >> 23U;
    const float inverse = exponent == 255 ? 0.0F : __uint_as_float((254U - exponent) << 23U);
    const unsigned low =
        __nv_cvt_float2_to_fp8x2({a * inverse, b * inverse}, __NV_SATFINITE, __NV_E4M3);
    const unsigned high =
        __nv_cvt_float2_to_fp8x2({c * inverse, d * inverse}, __NV_SATFINITE, __NV_E4M3);
    pack.output[index] = low | (high << 16U);
    if (index % lanes == 0)
        pack.scales[offset] = static_cast<uint8_t>(exponent);
}

void pack_bf16(const void* input, uint8_t* output, uint8_t* scales, int rows, int width,
               cudaStream_t stream) {
    const auto count = static_cast<unsigned>(padded_rows(rows) * width / 4);
    const Quantization pack{
        static_cast<const uint2*>(input),
        reinterpret_cast<uint32_t*>(output),
        scales,
        rows,
        width / scale_width,
    };
    quantize<<<(count + threads - 1) / threads, threads, 0, stream>>>(pack);
    check_cuda(cudaGetLastError(), "Quantize persistent projection activations");
}

auto projections(WideAttentionWeights& weights) {
    return std::array{
        std::pair{&weights.query_a, 1},   std::pair{&weights.query_b, 1},
        std::pair{&weights.window_kv, 1}, std::pair{&weights.output_a, output_groups},
        std::pair{&weights.output_b, 1},
    };
}

size_t scale_bytes(Matrix matrix, int groups) {
    return static_cast<size_t>(padded_rows(matrix.rows / groups)) * matrix.cols / scale_width *
           groups;
}

}
}

WideAttentionProjection::WideAttentionProjection(int device) : device_(device) {
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device), "Read projection device properties");
    if (properties.major == 10 && properties.minor == 0 && properties.multiProcessorCount == 148)
        sm_count_ = properties.multiProcessorCount;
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
    for (auto& layer : weights) {
        for (const auto [matrix, groups] : projections(layer))
            bytes += scale_bytes(*matrix, groups);
    }
    weight_scales_.reserve(device_, bytes);
    auto* destination = static_cast<uint8_t*>(weight_scales_.data());
    for (auto& layer : weights) {
        for (const auto [matrix, groups] : projections(layer)) {
            const ScalePack pack{
                matrix->scales, destination, matrix->rows / groups, matrix->cols / scale_width,
                groups,         true,
            };
            swizzle(pack, stream);
            matrix->scales = destination;
            destination += scale_bytes(*matrix, groups);
        }
    }
}

void WideAttentionProjection::reserve() {
    using namespace wide_projection;
    const auto rows = static_cast<size_t>(wide_projection_tile);
    input_.reserve(device_, rows * intermediate_width);
    scales_.reserve(device_, rows * (4096 * output_groups / scale_width));
    intermediate_.reserve(device_, rows * intermediate_width * sizeof(Output));
}

void WideAttentionProjection::project(Matrix weight, const WideProjectionBatch& batch) const {
    using namespace wide_projection;
    auto* input = static_cast<uint8_t*>(input_.data());
    auto* scales = static_cast<uint8_t*>(scales_.data());
    pack_bf16(batch.input, input, scales, batch.rows, weight.cols, batch.stream);
    launch({input, scales, weight, batch.output, batch.rows, 1, sm_count_}, batch.stream);
}

bool WideAttentionProjection::try_project_packed_output(Matrix weight, const uint8_t* input_scales,
                                                        const WideProjectionBatch& batch) const {
    constexpr int split_rows = 32;
    if (batch.rows <= split_rows || batch.rows > wide_projection::scale_rows || !prepared())
        return false;

    using namespace wide_projection;
    auto* scales = static_cast<uint8_t*>(scales_.data());
    swizzle({input_scales, scales, batch.rows, weight.cols / scale_width, 1, false}, batch.stream);
    launch<cute::_128>(
        {
            static_cast<const uint8_t*>(batch.input),
            scales,
            weight,
            batch.output,
            batch.rows,
            1,
            sm_count_,
        },
        batch.stream);
    return true;
}

void WideAttentionProjection::project_output(const WideAttentionWeights& weights,
                                             const uint8_t* input_scales,
                                             const WideProjectionBatch& batch) const {
    using namespace wide_projection;
    auto* input = static_cast<uint8_t*>(input_.data());
    auto* scales = static_cast<uint8_t*>(scales_.data());
    auto* intermediate = intermediate_.data();
    const ScalePack pack{
        input_scales, scales, batch.rows, weights.output_a.cols / scale_width, output_groups, false,
    };
    swizzle(pack, batch.stream);
    const PackedProjection output_a{
        static_cast<const uint8_t*>(batch.input),
        scales,
        weights.output_a,
        intermediate,
        batch.rows,
        output_groups,
        sm_count_,
    };
    launch(output_a, batch.stream);
    pack_bf16(intermediate, input, scales, batch.rows, weights.output_b.cols, batch.stream);
    launch({input, scales, weights.output_b, batch.output, batch.rows, 1, sm_count_}, batch.stream);
}

size_t WideAttentionProjection::device_bytes() const noexcept {
    return input_.size() + scales_.size() + intermediate_.size() + weight_scales_.size();
}

}
