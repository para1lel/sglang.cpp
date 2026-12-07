#pragma once
#include "sglang/text_ops.h"
#include "sglang/text/text_cuda_primitives.cuh"
#include <cuda_fp8.h>
namespace sglang::text_kernel {
constexpr float rms_epsilon = 1.0e-6F;
constexpr int rms_hidden_width = 5120;
struct ResidualInputs {
    const CuBf16* branch;
    const CuBf16* residual;
};
__device__ float residual_sum(ResidualInputs inputs, std::size_t col);
__device__ void stage_rms_vector_async(const CuBf16* input, CuBf16* shared);
__device__ float rms_inverse(float squares, int width);
__device__ float4 rms_quant_values(uint2 bits);
__device__ float rms_quant_maximum(float4 values);
__device__ __nv_fp8x4_storage_t rms_quant_pack(float4 values, float reciprocal);
struct RmsQuantization {
    CuBf16* branch_values;
    const CuBf16* residual_values;
    const CuBf16* gains;
    CuBf16* residual;
    CuBf16* normalized;
};
template <bool HasResidual, bool PackedGroups>
__device__ void rms_quantize_staged(RmsQuantization values, TextFp8Activation activation);
}
