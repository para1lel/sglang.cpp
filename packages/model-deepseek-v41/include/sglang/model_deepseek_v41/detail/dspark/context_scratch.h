#pragma once

#include "sglang/model_deepseek_v41/checkpoint.h"
#include "sglang/model_deepseek_v41/detail/dspark/kernels.h"
#include "sglang/model_deepseek_v41/device.h"

namespace sglang::deepseek_v41::detail {

inline constexpr int32_t draft_layers = 3;
inline constexpr size_t bf16_bytes = sizeof(uint16_t);

struct ContextScratch {
    static constexpr int packed_projection_min_rows = 8;
    static constexpr size_t tap_width = static_cast<size_t>(draft_layers) * hidden_width;
    static_assert(tap_width + (tap_width / 32) <= hidden_width * sizeof(float));

    void reserve(int32_t device, size_t rows, bool batch);
    size_t device_bytes() const noexcept;

    DeviceBuffer joined;
    DeviceBuffer projected;
    DeviceBuffer kv;
    DeviceBuffer positions;
    DeviceBuffer slots;
    DeviceBuffer quantized;
};

}
