#include "sglang/model_deepseek_v41/detail/dspark/wave_scratch.h"

#include "sglang/model_deepseek_v41/detail/dspark/attention_project.h"
#include "sglang/model_deepseek_v41/detail/dspark/context_scratch.h"
#include "sglang/model_deepseek_v41/dspark/model.h"

namespace sglang::deepseek_v41::detail {

void WaveScratch::reserve(int32_t device, size_t requests) {
    const size_t rows = requests * draft_block_size;
    const size_t hidden_bytes = rows * hidden_width * bf16_bytes;
    draws.reserve(device, requests * sizeof(DraftDraws));
    anchors.reserve(device, requests * sizeof(int32_t));
    input_ids.reserve(device, rows * sizeof(int32_t));
    positions.reserve(device, rows * sizeof(int32_t));
    spans.reserve(device, rows * sizeof(QuerySpan));
    head_order.reserve(device, rows * sizeof(int32_t));
    proposals.reserve(device, rows * sizeof(int32_t));
    input.reserve(device, hidden_bytes);
    output.reserve(device, hidden_bytes);
    residual.reserve(device, hidden_bytes * hc_streams);
    pre.reserve(device, rows * hc_coefficients * sizeof(float));
    mix.reserve(device, rows * hc_coefficients * sizeof(float));
    query_latent.reserve(device, rows * query_rank * bf16_bytes);
    query.reserve(device, rows * heads * head_width * bf16_bytes);
    attended.reserve(device, rows * heads * head_width * bf16_bytes);
    kv.reserve(device, rows * head_width * bf16_bytes);
    packed.reserve(device, rows * swa_row_bytes);
    grouped_output.reserve(device, rows * draft_output_width * bf16_bytes);
    probabilities.reserve(device, rows * vocabulary * sizeof(float));
    if (rows >= expert_tensor_min_rows) {
        const size_t elements = size_t{draft_output_width} * draft_output_reduction;
        grouped_weight.reserve(device, elements * bf16_bytes);
    }
}

size_t WaveScratch::device_bytes() const noexcept {
    return draws.size() + anchors.size() + input_ids.size() + positions.size() + spans.size() +
           head_order.size() + proposals.size() + input.size() + output.size() + residual.size() +
           pre.size() + mix.size() + query_latent.size() + query.size() + attended.size() +
           kv.size() + packed.size() + grouped_output.size() + probabilities.size() +
           grouped_weight.size();
}

}
