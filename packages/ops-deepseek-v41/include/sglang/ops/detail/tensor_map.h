#ifndef SGLANG_OPS_DEEPSEEK_V41_DETAIL_TENSOR_MAP_H
#define SGLANG_OPS_DEEPSEEK_V41_DETAIL_TENSOR_MAP_H

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cudaTypedefs.h>

namespace sglang::deepseek_v41::packed_pipeline {

using TensorMapEncode = PFN_cuTensorMapEncodeTiled_v12000;

struct TensorMapEncoder {
    TensorMapEncode encode;
    cudaError_t status;
};

TensorMapEncoder tensor_map_encoder();
cudaError_t tensor_map_status(CUresult status);

}

#endif
