#include "sglang/model_deepseek_v41/megamoe_gemm.h"
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <algorithm>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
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
template <typename TileShape, typename ClusterShape, typename MainSchedule, typename EpiSchedule>
struct SharedGemmConfig {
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
    using Kernel = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Main, Epi>;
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
using Shared1Sm = SharedGemmConfig<cute::Shape<cute::_128, cute::_128, cute::_128>,
                                   cute::Shape<cute::_1, cute::_1, cute::_1>,
                                   cutlass::gemm::KernelTmaWarpSpecialized1SmMxf8f6f4Sm100,
                                   cutlass::epilogue::TmaWarpSpecialized1Sm>;
using Shared2Sm = SharedGemmConfig<cute::Shape<cute::_256, cute::_256, cute::_128>,
                                   cute::Shape<cute::_2, cute::_1, cute::_1>,
                                   cutlass::gemm::KernelTmaWarpSpecialized2SmMxf8f6f4Sm100,
                                   cutlass::epilogue::TmaWarpSpecialized2Sm>;
void hash_mix(size_t& h, size_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
}
struct RoutedKey {
    const void* weight;
    const void* weight_scales;
    const void* act_ptrs;
    const void* out_ptrs;
    const void* ws;
    int m;
    int k;
    int experts;
    int device;
    bool operator==(const RoutedKey&) const = default;
};
struct RoutedKeyHash {
    size_t operator()(const RoutedKey& k) const noexcept {
        size_t h = 0;
        hash_mix(h, std::hash<const void*>{}(k.weight));
        hash_mix(h, std::hash<const void*>{}(k.weight_scales));
        hash_mix(h, std::hash<const void*>{}(k.act_ptrs));
        hash_mix(h, std::hash<const void*>{}(k.out_ptrs));
        hash_mix(h, std::hash<const void*>{}(k.ws));
        hash_mix(h, static_cast<size_t>(k.m));
        hash_mix(h, static_cast<size_t>(k.k));
        hash_mix(h, static_cast<size_t>(k.experts));
        hash_mix(h, static_cast<size_t>(k.device));
        return h;
    }
};
struct SharedKey {
    const void* weight;
    const void* weight_scales;
    const void* act;
    const void* act_scales;
    const void* output;
    int rows;
    int n;
    int k;
    int device;
    bool operator==(const SharedKey&) const = default;
};
struct SharedKeyHash {
    size_t operator()(const SharedKey& k) const noexcept {
        size_t h = 0;
        hash_mix(h, std::hash<const void*>{}(k.weight));
        hash_mix(h, std::hash<const void*>{}(k.weight_scales));
        hash_mix(h, std::hash<const void*>{}(k.act));
        hash_mix(h, std::hash<const void*>{}(k.act_scales));
        hash_mix(h, std::hash<const void*>{}(k.output));
        hash_mix(h, static_cast<size_t>(k.rows));
        hash_mix(h, static_cast<size_t>(k.n));
        hash_mix(h, static_cast<size_t>(k.k));
        hash_mix(h, static_cast<size_t>(k.device));
        return h;
    }
};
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
Config::Gemm::Arguments make_shared_args(const SharedGemmOp& op) {
    using Gemm = Config::Gemm;
    using Kernel = Config::Kernel;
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
    return args;
}
template <typename Config, unsigned ClusterX>
Config::Gemm& get_routed(
    std::unordered_map<RoutedKey, std::unique_ptr<typename Config::Gemm>, RoutedKeyHash>& map,
    const RoutedGemmOp& op) {
    const RoutedKey key{
        op.weight,
        op.weight_scales,
        static_cast<const void*>(op.act_ptrs),
        static_cast<const void*>(op.out_ptrs),
        op.workspace,
        op.m,
        op.k,
        op.experts,
        op.device,
    };
    if (const auto it = map.find(key); it != map.end())
        return *it->second;
    const auto args = make_routed_args<Config, ClusterX>(op);
    if (Config::Gemm::get_workspace_size(args) > op.workspace_bytes)
        throw std::runtime_error("MegaMoE CUTLASS workspace overflow");
    auto gemm = std::make_unique<typename Config::Gemm>();
    const auto st = gemm->initialize(args, op.workspace, nullptr);
    if (st != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("MegaMoE routed GEMM init: ") +
                                 cutlassGetStatusString(st));
    auto* ptr = gemm.get();
    map.emplace(key, std::move(gemm));
    return *ptr;
}
template <typename Config, unsigned ClusterX>
Config::Gemm& get_shared(
    std::unordered_map<SharedKey, std::unique_ptr<typename Config::Gemm>, SharedKeyHash>& map,
    const SharedGemmOp& op) {
    const SharedKey key{
        op.weight, op.weight_scales, op.act, op.act_scales, op.output, op.rows, op.n,
        op.k,      op.device,
    };
    if (const auto it = map.find(key); it != map.end())
        return *it->second;
    if (map.size() >= 16384)
        map.clear();
    const auto args = make_shared_args<Config, ClusterX>(op);
    auto gemm = std::make_unique<typename Config::Gemm>();
    const auto st = gemm->initialize(args, nullptr, nullptr);
    if (st != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("MegaMoE shared GEMM init: ") +
                                 cutlassGetStatusString(st));
    auto* ptr = gemm.get();
    map.emplace(key, std::move(gemm));
    return *ptr;
}
}
struct GemmCache {
    std::unordered_map<RoutedKey, std::unique_ptr<Routed1Sm::Gemm>, RoutedKeyHash> routed1;
    std::unordered_map<RoutedKey, std::unique_ptr<Routed2Sm::Gemm>, RoutedKeyHash> routed2;
    std::unordered_map<SharedKey, std::unique_ptr<Shared1Sm::Gemm>, SharedKeyHash> shared1;
    std::unordered_map<SharedKey, std::unique_ptr<Shared2Sm::Gemm>, SharedKeyHash> shared2;
};
GemmCache* create_gemm_cache() {
    return new GemmCache();
}
void destroy_gemm_cache(GemmCache* cache) noexcept {
    delete cache;
}
size_t routed_gemm_workspace_bytes(const RoutedWorkspaceSpec& spec) {
    RoutedGemmOp op{};
    op.m = 5120;
    op.max_n = spec.max_n;
    op.k = 5120;
    op.experts = spec.max_experts;
    op.device = spec.device;
    op.sm_count = spec.sm_count;
    const size_t ws1 = Routed1Sm::Gemm::get_workspace_size(make_routed_args<Routed1Sm, 1>(op));
    const size_t ws2 = Routed2Sm::Gemm::get_workspace_size(make_routed_args<Routed2Sm, 2>(op));
    return std::max(ws1, ws2);
}
void prepare_routed_grouped_gemm(GemmCache& cache, const RoutedGemmOp& op) {
#ifdef __NVCC__
    if (op.use_2sm)
        static_cast<void>(get_routed<Routed2Sm, 2>(cache.routed2, op));
    else
        static_cast<void>(get_routed<Routed1Sm, 1>(cache.routed1, op));
#else
    static_cast<void>(cache), static_cast<void>(op);
#endif
}
void launch_routed_grouped_gemm(GemmCache& cache, const RoutedGemmOp& op, cudaStream_t stream) {
#ifdef __NVCC__
    const auto st = op.use_2sm ? get_routed<Routed2Sm, 2>(cache.routed2, op).run(stream)
                               : get_routed<Routed1Sm, 1>(cache.routed1, op).run(stream);
    if (st != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("MegaMoE routed GEMM: ") + cutlassGetStatusString(st));
#else
    static_cast<void>(cache), static_cast<void>(op), static_cast<void>(stream);
#endif
}
void prepare_shared_dense_gemm(GemmCache& cache, const SharedGemmOp& op) {
    if (op.rows <= 0)
        return;
    if (op.rows <= 256)
        static_cast<void>(get_shared<Shared1Sm, 1>(cache.shared1, op));
    else
        static_cast<void>(get_shared<Shared2Sm, 2>(cache.shared2, op));
}
void launch_shared_dense_gemm(GemmCache& cache, const SharedGemmOp& op, cudaStream_t stream) {
    if (op.rows <= 0)
        return;
    const auto st = op.rows <= 256 ? get_shared<Shared1Sm, 1>(cache.shared1, op).run(stream)
                                   : get_shared<Shared2Sm, 2>(cache.shared2, op).run(stream);
    if (st != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("MegaMoE shared GEMM: ") + cutlassGetStatusString(st));
}
}
