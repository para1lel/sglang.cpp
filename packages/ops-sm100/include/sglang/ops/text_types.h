#pragma once

#include "sglang/ops/mrope_position.h"
#include "sglang/ops/sm100/text_records.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace sglang::decoder {

using Bf16 = __nv_bfloat16;

inline constexpr int sm100_hidden_width = 5120;
inline constexpr int sm100_intermediate_width = 17408;
inline constexpr int sm100_vocabulary_rows = 248320;
inline constexpr int sm100_draft_rows = 16;
inline constexpr int sm100_draft_batch_lanes = 32;
inline constexpr int sm100_wide_draft_lanes = 8;
inline constexpr int sm100_verify_packet_rows = 20;
inline constexpr int sm100_verify_max_rows = 160;

}
