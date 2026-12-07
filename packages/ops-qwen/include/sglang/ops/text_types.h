#pragma once
#include "sglang/ops/mrope_position.h"
#include "sglang/ops/sm100/text_records.h"
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <optional>
namespace sglang {
using CuBf16 = __nv_bfloat16;
using CuErr = cudaError_t;
using CuSt = cudaStream_t;
using OptErr = std::optional<cudaError_t>;
namespace decoder {
using Bf16 = CuBf16;
inline constexpr int sm100_hidden_width = 5120, sm100_intermediate_width = 17408,
                     sm100_vocabulary_rows = 248320, sm100_draft_rows = 16,
                     sm100_draft_batch_lanes = 32, sm100_wide_draft_lanes = 8,
                     sm100_verify_packet_rows = 20, sm100_verify_max_rows = 160;
}
}
