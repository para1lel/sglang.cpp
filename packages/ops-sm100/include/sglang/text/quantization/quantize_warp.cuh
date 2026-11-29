#pragma once

#include "sglang/text_ops.h"
#include "sglang/text/text_cuda_primitives.cuh"

#include <cuda_fp8.h>

namespace sglang::text_kernel {

__device__ __nv_bfloat16 swiglu(const __nv_bfloat162& gate_up);

struct QuantizeWarpPosition {
    int group;
    int offset;
    int lane;
};

__device__ void quantize_warp_pairs(const __nv_bfloat162 (&pairs)[2], QuantizeWarpPosition position,
                                    TextFp8Activation output);

struct QuantizeWarpInputs {
    const __nv_bfloat16* input;
    const __nv_bfloat16* up;
};

template <bool ApplySwiglu>
__device__ void quantize_warp(QuantizeWarpInputs inputs, int width, TextFp8Activation output);

}
