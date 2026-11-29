#include "sglang/sequence_cache/detail/client/prefix_cuda.h"

#include "sglang/runtime/backend/cuda_resources.h"

namespace sglang::decoder::prefix_cuda {

cudaError_t consume_prefix_error(cudaError_t direct) noexcept {
    if (direct == cudaSuccess)
        return direct;
    const auto recorded = cudaGetLastError();
    return !CudaError::terminal(direct) && CudaError::terminal(recorded) ? recorded : direct;
}

void check_prefix_cuda(cudaError_t status, const char* operation) {
    check(consume_prefix_error(status), operation);
}

int prefix_device(const char* operation) {
    int device = 0;
    check(cudaGetDevice(&device), operation);
    return device;
}

}
