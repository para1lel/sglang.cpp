#include "sglang/ops/cuda_status.h"
#include "sglang/text/gdn_local.h"
#include "sglang/text/text_cuda_primitives.cuh"
#include "sglang/text_ops.h"
#include <algorithm>
#include <cstdint>
namespace sglang {
namespace {
constexpr int ceil_div(int count, int tile) {
    return (count / tile) + static_cast<int>(count % tile != 0);
}
static_assert(ceil_div(text_argmax_tile, text_argmax_tile) == 1 &&
              ceil_div(text_argmax_tile + 1, text_argmax_tile) == 2);
template <typename Shape> std::size_t gdn_workspace_bytes(int rows) {
    return rows > 0 && rows <= text_attention_max_tokens
               ? sizeof(__nv_bfloat16) * static_cast<std::size_t>(rows) *
                     (Shape::qkv_width + Shape::value_width)
               : 0;
}
}
namespace ops_sm100 {
cudaError_t cuda_driver_status(CUresult status) noexcept {
    struct Entry {
        CUresult driver;
        cudaError_t runtime;
    };
    static constexpr Entry table[] = {
        {CUDA_SUCCESS, cudaSuccess},
        {CUDA_ERROR_INVALID_VALUE, cudaErrorInvalidValue},
        {CUDA_ERROR_OUT_OF_MEMORY, cudaErrorMemoryAllocation},
        {CUDA_ERROR_NOT_INITIALIZED, cudaErrorInitializationError},
        {CUDA_ERROR_DEINITIALIZED, cudaErrorCudartUnloading},
        {CUDA_ERROR_INVALID_CONTEXT, cudaErrorIncompatibleDriverContext},
        {CUDA_ERROR_ECC_UNCORRECTABLE, cudaErrorECCUncorrectable},
        {CUDA_ERROR_INVALID_HANDLE, cudaErrorInvalidResourceHandle},
        {CUDA_ERROR_ILLEGAL_ADDRESS, cudaErrorIllegalAddress},
        {CUDA_ERROR_LAUNCH_TIMEOUT, cudaErrorLaunchTimeout},
        {CUDA_ERROR_CONTEXT_IS_DESTROYED, cudaErrorContextIsDestroyed},
        {CUDA_ERROR_ASSERT, cudaErrorAssert},
        {CUDA_ERROR_HARDWARE_STACK_ERROR, cudaErrorHardwareStackError},
        {CUDA_ERROR_ILLEGAL_INSTRUCTION, cudaErrorIllegalInstruction},
        {CUDA_ERROR_MISALIGNED_ADDRESS, cudaErrorMisalignedAddress},
        {CUDA_ERROR_INVALID_ADDRESS_SPACE, cudaErrorInvalidAddressSpace},
        {CUDA_ERROR_INVALID_PC, cudaErrorInvalidPc},
        {CUDA_ERROR_LAUNCH_FAILED, cudaErrorLaunchFailure},
        {CUDA_ERROR_NOT_SUPPORTED, cudaErrorNotSupported},
    };
    for (const auto entry : table)
        if (entry.driver == status)
            return entry.runtime;
    return cudaErrorUnknown;
}
bool terminal_cuda_error(cudaError_t error) {
    static constexpr cudaError_t fatal[] = {
        cudaErrorCudartUnloading,     cudaErrorECCUncorrectable,   cudaErrorIllegalAddress,
        cudaErrorLaunchTimeout,       cudaErrorContextIsDestroyed, cudaErrorAssert,
        cudaErrorHardwareStackError,  cudaErrorIllegalInstruction, cudaErrorMisalignedAddress,
        cudaErrorInvalidAddressSpace, cudaErrorInvalidPc,          cudaErrorLaunchFailure,
    };
    return std::ranges::any_of(fatal, [error](cudaError_t c) { return c == error; });
}
}
namespace text_kernel {
bool aligned(const void* pointer, std::size_t alignment) {
    return reinterpret_cast<std::uintptr_t>(pointer) % alignment == 0;
}
int divide_up(int count, int tile) {
    return ceil_div(count, tile);
}
}
int text_fp8_group_count(int width) {
    return ceil_div(width, text_fp8_group_size);
}
int text_argmax_scratch_count(int vocab_size) {
    return ceil_div(vocab_size, text_argmax_tile);
}
std::size_t text_gdn_workspace_bytes(int rows) {
    return gdn_workspace_bytes<GdnFull>(rows);
}
std::size_t text_gdn_local_workspace_bytes(int rows) {
    return gdn_workspace_bytes<GdnLocal>(rows);
}
}
