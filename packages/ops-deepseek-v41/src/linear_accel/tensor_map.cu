#include "sglang/ops/detail/tensor_map.h"

#include <atomic>

namespace sglang::deepseek_v41::packed_pipeline {
namespace {

constexpr unsigned encoder_version = 12000;

bool encoder_unavailable(cudaError_t status) {
    if (status == cudaErrorNotSupported || status == cudaErrorSymbolNotFound ||
        status == cudaErrorCallRequiresNewerDriver) {
        return true;
    }
    if (status != cudaErrorInvalidValue) {
        return false;
    }
    int version = 0;
    return cudaDriverGetVersion(&version) == cudaSuccess && version > 0 &&
           static_cast<unsigned>(version) < encoder_version;
}

}

TensorMapEncoder tensor_map_encoder() {
    static std::atomic<TensorMapEncode> cached{nullptr};
    if (const auto encode = cached.load(std::memory_order_relaxed)) {
        return {encode, cudaSuccess};
    }

    void* symbol = nullptr;
    cudaDriverEntryPointQueryResult query{};
    const auto previous = cudaPeekAtLastError();
    const auto status = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &symbol, encoder_version, cudaEnableDefault, &query);
    if (status != cudaSuccess) {
        if (!encoder_unavailable(status)) {
            return {nullptr, status};
        }
        if (previous == cudaSuccess && cudaPeekAtLastError() == status) {
            (void)cudaGetLastError();
        }
        return {nullptr, cudaErrorNotSupported};
    }
    if (symbol == nullptr && (query == cudaDriverEntryPointSymbolNotFound ||
                              query == cudaDriverEntryPointVersionNotSufficent)) {
        return {nullptr, cudaErrorNotSupported};
    }
    if (symbol == nullptr || query != cudaDriverEntryPointSuccess) {
        return {nullptr, cudaErrorUnknown};
    }
    const auto encode = reinterpret_cast<TensorMapEncode>(symbol);
    cached.store(encode, std::memory_order_relaxed);
    return {encode, cudaSuccess};
}

cudaError_t tensor_map_status(CUresult status) {
    switch (status) {
    case CUDA_SUCCESS:
        return cudaSuccess;
    case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
    case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;
    case CUDA_ERROR_NOT_INITIALIZED:
        return cudaErrorInitializationError;
    case CUDA_ERROR_DEINITIALIZED:
        return cudaErrorCudartUnloading;
    case CUDA_ERROR_NO_DEVICE:
        return cudaErrorNoDevice;
    case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
    case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorIncompatibleDriverContext;
    case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
    case CUDA_ERROR_ECC_UNCORRECTABLE:
        return cudaErrorECCUncorrectable;
    case CUDA_ERROR_ILLEGAL_ADDRESS:
        return cudaErrorIllegalAddress;
    case CUDA_ERROR_LAUNCH_TIMEOUT:
        return cudaErrorLaunchTimeout;
    case CUDA_ERROR_CONTEXT_IS_DESTROYED:
        return cudaErrorContextIsDestroyed;
    case CUDA_ERROR_ASSERT:
        return cudaErrorAssert;
    case CUDA_ERROR_HARDWARE_STACK_ERROR:
        return cudaErrorHardwareStackError;
    case CUDA_ERROR_ILLEGAL_INSTRUCTION:
        return cudaErrorIllegalInstruction;
    case CUDA_ERROR_MISALIGNED_ADDRESS:
        return cudaErrorMisalignedAddress;
    case CUDA_ERROR_INVALID_ADDRESS_SPACE:
        return cudaErrorInvalidAddressSpace;
    case CUDA_ERROR_INVALID_PC:
        return cudaErrorInvalidPc;
    case CUDA_ERROR_LAUNCH_FAILED:
        return cudaErrorLaunchFailure;
    case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
    default:
        return cudaErrorUnknown;
    }
}

}
