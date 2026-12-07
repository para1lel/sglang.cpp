#include "sglang/model_deepseek_v41/megamoe_gemm.h"
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <algorithm>
#include <stdexcept>
#include <string>
namespace sglang::deepseek_v41::megamoe_detail {
namespace {
using Fp4 = cutlass::float_e2m1_t;
using Fp8 = cutlass::float_e4m3_t;
using Scale = cutlass::float_ue8m0_t;
using Output = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using MoeProblemShape = cutlass::gemm::MoEProblemShape<cute::Shape<int, int, int>>;
template <typename TileShape, typename ClusterShape, typename MainSchedule, typename EpiSchedule>
struct RoutedGemmConfig {
    using Epi = cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, Column*, 8, Output,
        Column*, 8, EpiSchedule>::CollectiveOp;
    using Main = cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, cutlass::mx_float4_t<Fp4>,
        Row, 128, cutlass::mx_float8_t<Fp8>, Column*, 16, float, TileShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
            sizeof(typename Epi::SharedStorage))>,
        MainSchedule>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<MoeProblemShape, Main, Epi>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};
using Routed1Sm = RoutedGemmConfig<cute::Shape<cute::_128, cute::_64, cute::_128>,
                                   cute::Shape<cute::_1, cute::_1, cute::_1>,
                                   cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmMxf8f6f4Sm100,
                                   cutlass::epilogue::PtrArrayTmaWarpSpecialized1Sm>;
using Routed2Sm = RoutedGemmConfig<cute::Shape<cute::_256, cute::_128, cute::_128>,
                                   cute::Shape<cute::_2, cute::_1, cute::_1>,
                                   cutlass::gemm::KernelPtrArrayTmaWarpSpecialized2SmMxf8f6f4Sm100,
                                   cutlass::epilogue::PtrArrayTmaWarpSpecialized2Sm>;
template <typename Config, unsigned ClusterX>
Config::Gemm::Arguments make_routed_args(const RoutedGemmOp& op) {
    using Gemm = Config::Gemm;
    typename Gemm::Arguments args{};
    args.mode = cutlass::gemm::GemmUniversalMode::kGrouped;
    args.problem_shape = {
        op.m, op.max_n, op.k, op.experts, op.tokens_per_expert,
    };
    args.mainloop.ptr_A = reinterpret_cast<const Fp4*>(op.weight);
    args.mainloop.ptr_B = reinterpret_cast<const Fp8**>(op.act_ptrs);
    args.mainloop.ptr_SFA = reinterpret_cast<const Scale*>(op.weight_scales);
    args.mainloop.ptr_SFB = reinterpret_cast<const Scale**>(op.act_scale_ptrs);
    args.epilogue.thread.alpha = 1.0F;
    args.epilogue.thread.beta = 0.0F;
    args.epilogue.ptr_C = nullptr;
    args.epilogue.dC = nullptr;
    args.epilogue.ptr_D = reinterpret_cast<Output**>(op.out_ptrs);
    args.epilogue.dD = nullptr;
    args.hw_info.device_id = op.device;
    args.hw_info.sm_count = op.sm_count;
    args.hw_info.cluster_shape = dim3(ClusterX, 1, 1);
    args.hw_info.cluster_shape_fallback = args.hw_info.cluster_shape;
    return args;
}
template <typename Config, unsigned ClusterX>
void run_routed(const RoutedGemmOp& op, cudaStream_t stream) {
    using Gemm = Config::Gemm;
    const auto args = make_routed_args<Config, ClusterX>(op);
    const size_t required = Gemm::get_workspace_size(args);
    if (required > op.workspace_bytes)
        throw std::runtime_error("MegaMoE CUTLASS workspace overflow");
#ifdef __NVCC__
    Gemm gemm;
    const auto status = gemm.run(args, op.workspace, stream);
    if (status != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("MegaMoE routed GEMM: ") +
                                 cutlassGetStatusString(status));
#else
    static_cast<void>(stream);
#endif
}
template <typename TileShape, typename ClusterShape, typename MainSchedule, typename EpiSchedule,
          unsigned ClusterX>
void run_shared(const SharedGemmOp& op, cudaStream_t stream) {
    using Epi = cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, Row, 8, Output, Row, 8,
        EpiSchedule>::CollectiveOp;
    using Main = cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, cute::tuple<Fp8, Scale>,
        Row, 16, cute::tuple<Fp8, Scale>, Column, 16, float, TileShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
            sizeof(typename Epi::SharedStorage))>,
        MainSchedule>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Main, Epi,
                                                        cutlass::gemm::PersistentScheduler>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    using Sfg = Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
    typename Gemm::Arguments args{};
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = cute::make_shape(op.rows, op.n, op.k, 1);
    args.mainloop.ptr_A = reinterpret_cast<const Fp8*>(op.act);
    args.mainloop.ptr_B = reinterpret_cast<const Fp8*>(op.weight);
    args.mainloop.ptr_SFA = reinterpret_cast<const Scale*>(op.act_scales);
    args.mainloop.ptr_SFB = reinterpret_cast<const Scale*>(op.weight_scales);
    args.mainloop.dA = cute::make_int_tuple_from<typename Kernel::StrideA>(op.k, op.rows * op.k);
    args.mainloop.dB = cute::make_int_tuple_from<typename Kernel::StrideB>(op.k, op.n * op.k);
    args.mainloop.layout_SFA = Sfg::tile_atom_to_shape_SFA(args.problem_shape);
    args.mainloop.layout_SFB = Sfg::tile_atom_to_shape_SFB(args.problem_shape);
    args.epilogue.ptr_D = reinterpret_cast<Output*>(op.output);
    args.epilogue.dC = cute::make_int_tuple_from<typename Kernel::StrideC>(op.n, op.rows * op.n);
    args.epilogue.dD = args.epilogue.dC;
    args.epilogue.thread.alpha = 1.0F;
    args.epilogue.thread.beta = 0.0F;
    args.hw_info.device_id = op.device;
    args.hw_info.sm_count = op.sm_count;
    args.hw_info.cluster_shape = dim3(ClusterX, 1, 1);
    args.hw_info.cluster_shape_fallback = args.hw_info.cluster_shape;
    args.scheduler.max_swizzle_size = 1;
    Gemm gemm;
    const auto status = gemm.run(args, nullptr, stream);
    if (status != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("MegaMoE shared GEMM: ") +
                                 cutlassGetStatusString(status));
}
}
size_t routed_gemm_workspace_bytes(const RoutedWorkspaceSpec& spec) {
    RoutedGemmOp op{};
    op.m = 5120;
    op.max_n = 1920;
    op.k = 5120;
    op.experts = spec.max_experts;
    op.device = spec.device;
    op.sm_count = spec.sm_count;
    const size_t ws1 = Routed1Sm::Gemm::get_workspace_size(make_routed_args<Routed1Sm, 1>(op));
    const size_t ws2 = Routed2Sm::Gemm::get_workspace_size(make_routed_args<Routed2Sm, 2>(op));
    return std::max(ws1, ws2);
}
void launch_routed_grouped_gemm(const RoutedGemmOp& op, cudaStream_t stream) {
    if (op.use_2sm)
        run_routed<Routed2Sm, 2>(op, stream);
    else
        run_routed<Routed1Sm, 1>(op, stream);
}
void launch_shared_dense_gemm(const SharedGemmOp& op, cudaStream_t stream) {
    if (op.rows <= 0)
        return;
    if (op.rows <= 128)
        run_shared<cute::Shape<cute::_128, cute::_128, cute::_128>,
                   cute::Shape<cute::_1, cute::_1, cute::_1>,
                   cutlass::gemm::KernelTmaWarpSpecialized1SmMxf8f6f4Sm100,
                   cutlass::epilogue::TmaWarpSpecialized1Sm, 1>(op, stream);
    else
        run_shared<cute::Shape<cute::_256, cute::_256, cute::_128>,
                   cute::Shape<cute::_2, cute::_1, cute::_1>,
                   cutlass::gemm::KernelTmaWarpSpecialized2SmMxf8f6f4Sm100,
                   cutlass::epilogue::TmaWarpSpecialized2Sm, 2>(op, stream);
}
}
