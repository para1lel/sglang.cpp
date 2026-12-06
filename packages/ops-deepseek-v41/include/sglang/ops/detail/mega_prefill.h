#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace sglang::deepseek_v41 {

enum class MegaPrefillLayout { prepared, direct };

struct MegaPrefill {
    const void* query;
    const void* kv;
    const int32_t* indices;
    const int32_t* lengths;
    const float* sink;
    const int64_t* positions;
    const float* rotary;
    uint8_t* output;
    uint32_t* scales;
    float* maximum;
    float* lse;
    int32_t rows;
    int32_t kv_rows;
    int32_t top_k;
    int32_t scale_stride;
    cudaStream_t stream;
    MegaPrefillLayout layout = MegaPrefillLayout::prepared;
};

cudaError_t launch_mega_prefill(const MegaPrefill& launch) noexcept;

}
