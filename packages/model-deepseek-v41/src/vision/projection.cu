#include "sglang/model_deepseek_v41/detail/vision/kernels.h"

#include <cutlass/gemm/device/gemm.h>

#include <stdexcept>
#include <string>

namespace sglang::deepseek_v41::vision {
namespace {

using Element = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Output = cutlass::epilogue::thread::LinearCombination<Element, 8, float, float>;
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

template <int alignment, int tile_m, int tile_n>
using Gemm = cutlass::gemm::device::Gemm<
    Element, Row, Element, Column, Element, Row, float, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, cutlass::gemm::GemmShape<tile_m, tile_n, 32>,
    cutlass::gemm::GemmShape<32, 32, 32>, cutlass::gemm::GemmShape<16, 8, 16>, Output, Swizzle, 3,
    alignment, alignment>;

template <typename Kernel>
void run(const Bf16* input, const Projection& projection, Bf16* out, int rows,
         cudaStream_t stream) {
    const auto& weight = projection.weight;
    const auto* bias = reinterpret_cast<const Element*>(projection.bias);
    auto* output = reinterpret_cast<Element*>(out);
    const typename Kernel::Arguments args{
        {rows, weight.rows, weight.cols},
        {reinterpret_cast<const Element*>(input), weight.cols},
        {static_cast<const Element*>(weight.data), weight.cols},
        {bias != nullptr ? bias : output, bias != nullptr ? 0 : weight.rows},
        {output, weight.rows},
        {1.0F, bias != nullptr ? 1.0F : 0.0F},
    };
    const auto status = Kernel{}(args, nullptr, stream);
    if (status != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("Project DeepSeek vision rows: ") +
                                 cutlassGetStatusString(status));
}

}

void project(const Bf16* input, const Projection& projection, Bf16* out, int rows,
             cudaStream_t stream) {
    if (projection.weight.cols == patch_width)
        run<Gemm<4, 64, 64>>(input, projection, out, rows, stream);
    else if (rows <= 32)
        run<Gemm<8, 32, 128>>(input, projection, out, rows, stream);
    else
        run<Gemm<8, 64, 64>>(input, projection, out, rows, stream);
}

}
