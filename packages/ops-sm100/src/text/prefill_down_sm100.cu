#include "sglang/ops/cuda_status.h"
#include "sglang/ops/sm100_host.h"
#include "sglang/prefill_fp8.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cutlass/cuda_host_adapter.hpp>
namespace {
struct TensorMapError {
    CUresult status;
};
template <class Fn, class... Args> CUresult checked_tensor_map(Fn encode, Args... args) {
    const auto s = encode(args...);
    if (s != CUDA_SUCCESS)
        throw TensorMapError{s};
    return s;
}
}
#undef CUTLASS_CUDA_DRIVER_WRAPPER_CALL
#define CUTLASS_CUDA_DRIVER_WRAPPER_CALL(func)                                                     \
    [](auto... args) {                                                                             \
        return checked_tensor_map(cutlass::call_##func<decltype(args)...>, args...);               \
    }
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/numeric_types.h>
#include <cutlass/util/packed_stride.hpp>
#undef CUTLASS_CUDA_DRIVER_WRAPPER_CALL
namespace sglang {
namespace {
using namespace cute;
namespace sh = sm100_host;
constexpr int OW = 5120, SG = 128, ST = 16;
using Fp8 = cutlass::float_e4m3_t;
using Bf16 = cutlass::bfloat16_t;
using Arch = cutlass::arch::Sm100;
using TensorOp = cutlass::arch::OpClassTensorOp;
using cutlass::layout::ColumnMajor;
using cutlass::layout::RowMajor;
using Tile = Shape<_256, _128, _128>;
using Cluster = Shape<_2, _1, _1>;
using Scale =
    cutlass::detail::Sm100BlockwiseScaleConfig<1, SG, SG, UMMA::Major::MN, UMMA::Major::K>;
using Epilogue = cutlass::epilogue::collective::CollectiveBuilder<
    Arch, TensorOp, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto, float, float,
    void, RowMajor, 8, Bf16, RowMajor, 8, cutlass::epilogue::TmaWarpSpecialized2Sm>::CollectiveOp;
using Mainloop = cutlass::gemm::collective::CollectiveBuilder<
    Arch, TensorOp, Fp8, tuple<RowMajor, decltype(Scale::deduce_layoutSFA())>, 16, Fp8,
    tuple<ColumnMajor, decltype(Scale::deduce_layoutSFB())>, 16, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<sizeof(Epilogue::SharedStorage)>,
    cutlass::gemm::KernelTmaWarpSpecializedBlockwise2SmSm100>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
struct ScaleBufs {
    float *transposed, *converted;
};
template <int R, int G>
__global__ void prepare_scales(const float* act, const __nv_bfloat16* wt, ScaleBufs b) {
    __shared__ float tile[ST][ST + 1];
    const auto gi = (blockIdx.x * ST) + threadIdx.x;
    const auto ri = (blockIdx.y * ST) + threadIdx.y;
    if (gi < G)
        tile[threadIdx.y][threadIdx.x] = act[(ri * G) + gi];
    const auto idx =
        (((blockIdx.y * gridDim.x) + blockIdx.x) * ST * ST) + (threadIdx.y * ST) + threadIdx.x;
    if (idx < (OW / SG) * G)
        b.converted[idx] = __bfloat162float(wt[idx]);
    __syncthreads();
    const auto ro = (blockIdx.y * ST) + threadIdx.x;
    const auto go = (blockIdx.x * ST) + threadIdx.y;
    if (go < G)
        b.transposed[(go * R) + ro] = tile[threadIdx.x][threadIdx.y];
}
Gemm::Arguments make_args(TextFp8ActivationView in, const std::uint8_t* wt, __nv_bfloat16* out,
                          const ScaleBufs& b, PrefillScaledShape s, int dev) {
    const auto sh = make_shape(s.rows, OW, s.in_width, 1);
    const auto a =
        cutlass::make_cute_packed_stride(Kernel::StrideA{}, make_shape(s.rows, s.in_width, 1));
    const auto bv =
        cutlass::make_cute_packed_stride(Kernel::StrideB{}, make_shape(OW, s.in_width, 1));
    const auto d = cutlass::make_cute_packed_stride(Kernel::StrideD{}, make_shape(s.rows, OW, 1));
    const Kernel::MainloopArguments ml{
        reinterpret_cast<const Fp8*>(in.values),
        a,
        reinterpret_cast<const Fp8*>(wt),
        bv,
        b.transposed,
        Scale::tile_atom_to_shape_SFA(sh),
        b.converted,
        Scale::tile_atom_to_shape_SFB(sh),
    };
    const Kernel::EpilogueArguments epi{.dC = d, .ptr_D = reinterpret_cast<Bf16*>(out), .dD = d};
    return {cutlass::gemm::GemmUniversalMode::kGemm, sh, ml, epi, {dev, 0}, {}};
}
bool aligned(const void* p, std::uintptr_t a) {
    return (p != nullptr) && reinterpret_cast<std::uintptr_t>(p) % a == 0;
}
std::optional<cudaError_t> prep_kernel(cudaStream_t st, int& dev) {
    sh::DeviceInfo info{};
    if (const auto s = sh::stream_info(st, info); s != cudaSuccess)
        return s;
    dev = info.device;
    if (info.max_smem_optin < Kernel::SharedStorageSize)
        return std::nullopt;
    return sh::configure_dynamic_smem(reinterpret_cast<const void*>(cutlass::device_kernel<Kernel>),
                                      Kernel::SharedStorageSize, info.max_smem_optin);
}
}
std::optional<cudaError_t> try_prefill_scaled_sm100(TextFp8ActivationView in,
                                                    const std::uint8_t* wt, const __nv_bfloat16* ws,
                                                    PrefillScaledShape shape, __nv_bfloat16* out,
                                                    __nv_bfloat16* gs, __nv_bfloat16* us,
                                                    cudaStream_t st) {
    const auto [rows, ow, iw] = shape;
    if (const auto p = cudaGetLastError(); p != cudaSuccess)
        return p;
    const bool ao = rows == grouped_prefill_max_rows && iw == 6144;
    const bool dn =
        (rows == grouped_prefill_max_rows || rows == 1024) && (iw == 17408 || iw == 8704);
    if (ow != OW || !(ao || dn))
        return std::nullopt;
    if (!aligned(in.values, 16) || !aligned(in.scales, alignof(float)) || !aligned(wt, 16) ||
        !aligned(ws, alignof(__nv_bfloat16)) || !aligned(out, 16) || !aligned(gs, 16) ||
        !aligned(us, 16) || gs == us)
        return cudaErrorInvalidValue;
    int dev = 0;
    const auto setup = prep_kernel(st, dev);
    if (const auto s = sh::take_launch_status(setup.value_or(cudaSuccess)); s != cudaSuccess)
        return s;
    if (!setup)
        return std::nullopt;
    ScaleBufs b{reinterpret_cast<float*>(gs), reinterpret_cast<float*>(us)};
    const auto args = make_args(in, wt, out, b, shape, dev);
    if (Gemm::can_implement(args) != cutlass::Status::kSuccess ||
        Gemm::get_workspace_size(args) != 0U)
        return std::nullopt;
    Kernel::Params params;
    try {
        params = Kernel::to_underlying_arguments(args, nullptr);
    } catch (const TensorMapError& err) {
        return sh::take_launch_status(ops_sm100::cuda_driver_status(err.status));
    }
    const dim3 sg(((iw / SG) + ST - 1) / ST, rows / ST);
    const dim3 sb(ST, ST);
    if (iw == 8704)
        rows == 1024 ? prepare_scales<1024, 8704 / SG><<<sg, sb, 0, st>>>(in.scales, ws, b)
                     : prepare_scales<4096, 8704 / SG><<<sg, sb, 0, st>>>(in.scales, ws, b);
    else if (!ao)
        rows == 1024 ? prepare_scales<1024, 17408 / SG><<<sg, sb, 0, st>>>(in.scales, ws, b)
                     : prepare_scales<4096, 17408 / SG><<<sg, sb, 0, st>>>(in.scales, ws, b);
    else
        prepare_scales<4096, 6144 / SG><<<sg, sb, 0, st>>>(in.scales, ws, b);
    if (const auto s = sh::take_launch_status(cudaGetLastError()); s != cudaSuccess)
        return s;
    cudaLaunchAttribute cluster{};
    cluster.id = cudaLaunchAttributeClusterDimension;
    cluster.val.clusterDim = {2, 1, 1};
    cudaLaunchConfig_t cfg{
        Kernel::get_grid_shape(params),
        Kernel::get_block_shape(),
        Kernel::SharedStorageSize,
        st,
        &cluster,
        1,
    };
    return sh::take_launch_status(cudaLaunchKernelEx(&cfg, cutlass::device_kernel<Kernel>, params));
}
}
