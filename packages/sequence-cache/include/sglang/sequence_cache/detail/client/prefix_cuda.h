#pragma once

#include <cuda_runtime_api.h>

namespace sglang::decoder::prefix_cuda {

cudaError_t consume_prefix_error(cudaError_t direct) noexcept;
void check_prefix_cuda(cudaError_t status, const char* operation);
int prefix_device(const char* operation);

}
