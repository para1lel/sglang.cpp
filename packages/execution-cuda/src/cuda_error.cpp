#include "sglang/runtime/backend/cuda_resources.h"

#include <cstddef>
#include <string>

namespace sglang::decoder {

namespace {
SglangCapabilityV1& active_execution() noexcept {
    thread_local SglangCapabilityV1 binding{};
    return binding;
}
}

CudaExecutionScope::CudaExecutionScope(const SglangCapabilityV1& binding)
    : previous_(active_execution()) {
    static_cast<void>(cuda_execution_api(binding));
    active_execution() = binding;
}

CudaExecutionScope::~CudaExecutionScope() {
    active_execution() = previous_;
}

SglangCapabilityV1 current_cuda_execution() noexcept {
    return active_execution();
}

bool valid_cuda_execution(const SglangCapabilityV1& binding) noexcept {
    const auto* api = static_cast<const SglangCudaExecutionV1*>(binding.api);
    return api != nullptr && api->struct_size >= sizeof(SglangCudaExecutionV1) &&
           api->create_stream != nullptr && api->synchronize_stream != nullptr &&
           api->destroy_stream != nullptr && api->allocate_workspace != nullptr &&
           api->release_workspace != nullptr && api->begin_capture != nullptr &&
           api->end_capture != nullptr && api->instantiate_graph != nullptr &&
           api->launch_graph != nullptr && api->destroy_graph != nullptr &&
           api->destroy_graph_exec != nullptr && api->quiesce_device != nullptr &&
           api->arena != nullptr &&
           api->arena->struct_size >= offsetof(SglangCudaArenaApiV1, checkpoint_loan_memory) &&
           api->arena->start != nullptr && api->arena->current != nullptr &&
           api->arena->active != nullptr && api->arena->release_owner != nullptr &&
           api->arena->charge_startup != nullptr && api->arena->refund_startup != nullptr &&
           api->arena->startup_remaining != nullptr && api->arena->committed != nullptr &&
           api->arena->commit != nullptr && api->arena->enable_peer != nullptr &&
           api->arena->allows_peer != nullptr && api->arena->allocate != nullptr &&
           api->arena->release != nullptr && api->arena->release_after != nullptr &&
           api->arena->quarantine != nullptr && api->arena->reclaim != nullptr &&
           api->arena->capacity != nullptr && api->arena->budget != nullptr &&
           api->arena->available != nullptr && api->arena->cache_capacity != nullptr &&
           api->arena->cache_available != nullptr && api->arena->export_address != nullptr &&
           api->arena->cache_memory != nullptr && api->rows != nullptr &&
           api->rows->struct_size >= sizeof(SglangCudaRowsV1) && api->rows->gather != nullptr &&
           api->rows->gather_device != nullptr && api->rows->scatter != nullptr &&
           api->rows->copy_paired_device != nullptr;
}

const SglangCudaExecutionV1& cuda_execution_api(const SglangCapabilityV1& binding) {
    if (!valid_cuda_execution(binding))
        throw std::invalid_argument("CUDA execution provider is unavailable or incompatible");
    return *static_cast<const SglangCudaExecutionV1*>(binding.api);
}

void quiesce_cuda_device(int device) {
    const auto binding = current_cuda_execution();
    const auto& api = cuda_execution_api(binding);
    check(static_cast<cudaError_t>(api.quiesce_device(binding.context, device)),
          "Quiesce decoder CUDA device");
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw CudaError(status, operation);
    }
}

CudaError::CudaError(cudaError_t status, const char* operation)
    : std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status)),
      status(status) {
}

cudaError_t CudaError::from_driver(CUresult status) noexcept {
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
    case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorIncompatibleDriverContext;
    case CUDA_ERROR_ECC_UNCORRECTABLE:
        return cudaErrorECCUncorrectable;
    case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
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

bool CudaError::terminal(cudaError_t error) {
    switch (error) {
    case cudaErrorCudartUnloading:
    case cudaErrorECCUncorrectable:
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchTimeout:
    case cudaErrorContextIsDestroyed:
    case cudaErrorAssert:
    case cudaErrorHardwareStackError:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorLaunchFailure:
        return true;
    default:
        return false;
    }
}

}
