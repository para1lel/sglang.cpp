#ifndef SGLANG_MODEL_DEEPSEEK_V41_FFN_MEGA_GATE_H
#define SGLANG_MODEL_DEEPSEEK_V41_FFN_MEGA_GATE_H

#include "sglang/model_deepseek_v41/device.h"

#include <cstdint>

namespace sglang::deepseek_v41 {

struct MegaGateInput {
    const void* activations;
    const void* weight;
    const float* bias;
    const float* image_bias;
    const uint16_t* image_mask;
    int rows;
    int experts;
    int device;
    cudaStream_t stream;
};

struct MegaGateOutput {
    int32_t* ids;
    float* weights;
};

size_t target_mega_gate_scratch_bytes(int max_rows);
void launch_mega_gate(const MegaGateInput& input, MegaGateOutput output, DeviceBuffer& scores);
}

#endif
