#include "sglang/model_qwen_decoder/testing/faults/kv_admission_fault_state.h"

#include <cuda_runtime_api.h>

extern "C" cudaError_t
real_stream_synchronize(cudaStream_t stream) asm("__real_cudaStreamSynchronize");
extern "C" cudaError_t
wrap_stream_synchronize(cudaStream_t stream) asm("__wrap_cudaStreamSynchronize");

cudaError_t wrap_stream_synchronize(cudaStream_t stream) {
    const auto status = real_stream_synchronize(stream);
    if (status == cudaSuccess && sglang_test_kv_context_fault()) {
        return cudaErrorIllegalAddress;
    }
    return status;
}
