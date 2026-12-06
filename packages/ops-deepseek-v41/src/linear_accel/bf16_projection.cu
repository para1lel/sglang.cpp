#include "sglang/ops/deepseek_v41.h"
#include <cuda.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
namespace sglang::deepseek_v41 {
namespace {
using Bf16 = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm100;
using Tile = cute::Shape<cute::_128, cute::Int<96>, cute::_64>;
using Cluster = cute::Shape<cute::_2, cute::_1, cute::_1>;
int sm100_count() {
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr)
        return 0;
    thread_local CUcontext cached = nullptr;
    thread_local int sms = 0;
    if (ctx != cached) {
        CUdevice dev = 0;
        int major = 0;
        int minor = 0;
        int count = 0;
        sms = (cuCtxGetDevice(&dev) == CUDA_SUCCESS &&
               cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) ==
                   CUDA_SUCCESS &&
               cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) ==
                   CUDA_SUCCESS &&
               cuDeviceGetAttribute(&count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) ==
                   CUDA_SUCCESS &&
               major == 10 && minor == 0)
                  ? count
                  : 0;
        cached = ctx;
    }
    return sms;
}
template <typename Out, int Align>
cudaError_t run_gemm(const void* input, Matrix weight, int sms, void* output, int32_t rows,
                     cudaStream_t stream) {
    using Epilogue = cutlass::epilogue::collective::CollectiveBuilder<
        Arch, cutlass::arch::OpClassTensorOp, Tile, Cluster,
        cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, Column, Align, Out,
        Column, Align, cutlass::epilogue::TmaWarpSpecialized2Sm>::CollectiveOp;
    using Mainloop = cutlass::gemm::collective::CollectiveBuilder<
        Arch, cutlass::arch::OpClassTensorOp, Bf16, Row, 8, Bf16, Column, 8, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
        cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
    using Kernel =
        cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Mainloop, Epilogue,
                                             cutlass::gemm::PersistentScheduler>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    typename Gemm::Arguments args{};
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = cute::make_shape(weight.rows, rows, weight.cols, 1);
    args.mainloop.ptr_A = static_cast<const Bf16*>(weight.data);
    args.mainloop.ptr_B = static_cast<const Bf16*>(input);
    args.mainloop.dA = cute::make_int_tuple_from<typename Kernel::StrideA>(weight.cols, 0);
    args.mainloop.dB = cute::make_int_tuple_from<typename Kernel::StrideB>(weight.cols, 0);
    args.epilogue.ptr_D = static_cast<Out*>(output);
    args.epilogue.dC = cute::make_int_tuple_from<typename Kernel::StrideC>(weight.rows, 0);
    args.epilogue.dD = cute::make_int_tuple_from<typename Kernel::StrideD>(weight.rows, 0);
    args.epilogue.thread.alpha = 1.0F;
    args.epilogue.thread.beta = 0.0F;
    args.hw_info.sm_count = sms;
    args.hw_info.cluster_shape = dim3(2, 1, 1);
    args.hw_info.cluster_shape_fallback = args.hw_info.cluster_shape;
    args.scheduler.max_swizzle_size = 1;
    Gemm gemm;
    return gemm.run(args, nullptr, stream) == cutlass::Status::kSuccess ? cudaSuccess
                                                                        : cudaErrorLaunchFailure;
}
}
cudaError_t linear_bf16(const void* input, Matrix weight, void* output, int32_t rows,
                        Scalar output_type, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || input == nullptr || weight.data == nullptr || output == nullptr ||
        weight.format != WeightFormat::bf16 || weight.rows <= 0 || weight.cols <= 0)
        return cudaErrorInvalidValue;
    const auto ptrs = reinterpret_cast<uintptr_t>(input) |
                      reinterpret_cast<uintptr_t>(weight.data) |
                      reinterpret_cast<uintptr_t>(output);
    if (const int sms = weight.rows >= 512 ? sm100_count() : 0;
        sms != 0 && weight.rows % 8 == 0 && weight.cols >= 64 && weight.cols % 8 == 0 &&
        (ptrs & 15U) == 0)
        return output_type == Scalar::fp32
                   ? run_gemm<float, 4>(input, weight, sms, output, rows, stream)
                   : run_gemm<Bf16, 8>(input, weight, sms, output, rows, stream);
    return linear(input, weight, output, rows, Scalar::bf16, output_type, stream);
}
}
