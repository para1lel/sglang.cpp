#include "sglang/model_deepseek_v41/detail/dspark/context_scratch.h"

#include <algorithm>

namespace sglang::deepseek_v41::detail {

void ContextScratch::reserve(int32_t device, size_t rows, bool batch) {
    joined.reserve(device, rows * draft_layers * hidden_width * bf16_bytes);
    projected.reserve(device, rows * hidden_width * bf16_bytes);
    kv.reserve(device, rows * head_width * bf16_bytes);
    positions.reserve(device, rows * sizeof(int32_t));
    slots.reserve(device, rows * sizeof(int64_t));
    if (batch) {
        constexpr auto narrow_tap_rows =
            static_cast<size_t>(packed_projection_min_rows - 1) * draft_layers;
        quantized.reserve(device, std::max(rows, narrow_tap_rows) * hidden_width * sizeof(float));
    }
}

size_t ContextScratch::device_bytes() const noexcept {
    return joined.size() + projected.size() + kv.size() + positions.size() + slots.size() +
           quantized.size();
}

}
