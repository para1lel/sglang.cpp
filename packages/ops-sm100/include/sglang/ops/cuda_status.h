#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>

namespace sglang::ops_sm100 {

cudaError_t cuda_driver_status(CUresult status) noexcept;
bool terminal_cuda_error(cudaError_t error);

}
