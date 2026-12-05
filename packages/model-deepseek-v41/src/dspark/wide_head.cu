#include "sglang/model_deepseek_v41/detail/dspark/kernels.h"

#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>

#include <stdexcept>

namespace sglang::deepseek_v41 {
namespace {
using Bf16 = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm100;
using Tile = cute::Shape<cute::_128, cute::_80, cute::_64>;
using Cluster = cute::Shape<cute::_2, cute::_1, cute::_1>;
using Epilogue = cutlass::epilogue::collective::CollectiveBuilder<
    Arch, cutlass::arch::OpClassTensorOp, Tile, Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, Column, 4, float, Column,
    4, cutlass::epilogue::TmaWarpSpecialized2Sm>::CollectiveOp;
using Mainloop = cutlass::gemm::collective::CollectiveBuilder<
    Arch, cutlass::arch::OpClassTensorOp, Bf16, Row, 8, Bf16, Column, 8, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<sizeof(Epilogue::SharedStorage)>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Mainloop,
                                                    Epilogue, cutlass::gemm::PersistentScheduler>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
}

void draft_project_wide_head(const DraftHeadProjection& batch, cudaStream_t stream) {
    constexpr int vocab = 129280;
    constexpr int hidden = 5120;
    Gemm::Arguments args{};
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = cute::make_shape(vocab, batch.rows, hidden, 1);
    args.mainloop.ptr_A = static_cast<const Bf16*>(batch.weight);
    args.mainloop.ptr_B = static_cast<const Bf16*>(batch.input);
    args.mainloop.dA = cute::make_int_tuple_from<Kernel::StrideA>(hidden, 0);
    args.mainloop.dB = cute::make_int_tuple_from<Kernel::StrideB>(hidden, 0);
    args.epilogue.ptr_D = batch.logits;
    args.epilogue.dC = cute::make_int_tuple_from<Kernel::StrideC>(vocab, 0);
    args.epilogue.dD = cute::make_int_tuple_from<Kernel::StrideD>(vocab, 0);
    args.epilogue.thread.alpha = 1.0F;
    args.epilogue.thread.beta = 0.0F;
    args.hw_info.sm_count = batch.sm_count;
    args.hw_info.cluster_shape = dim3(2, 1, 1);
    args.hw_info.cluster_shape_fallback = args.hw_info.cluster_shape;
    args.scheduler.max_swizzle_size = 1;
    Gemm gemm;
    const auto status = gemm.run(args, nullptr, stream);
    if (status != cutlass::Status::kSuccess)
        throw std::runtime_error(cutlassGetStatusString(status));
}
}
