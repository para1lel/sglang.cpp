#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace sglang::deepseek_v41::small_target_gate {

struct Projection {
    const void* activation;
    const void* weight;
};

size_t scratch_bytes(int rows);
cudaError_t launch(Projection projection, const float* bias, const float* image_bias,
                   const uint16_t* image_mask, float* scratch, int32_t* ids, float* weights,
                   int rows, float scale, cudaStream_t stream);
}
