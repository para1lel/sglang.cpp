#pragma once

#include <optional>

#include "sglang/ops/sm100/projection.h"
#include "sglang/text_ops.h"

namespace sglang {

inline constexpr int text_target_fp8_max_rows = 24;
inline constexpr int text_target_fp8_single_tile_rows = 8;
inline constexpr int text_target_fp8_m10_rows = SGLANG_OPS_SM100_TARGET_FP8_GATE_ROWS_V1;
inline constexpr int text_target_fp8_m40_rows = 40;
inline constexpr int text_target_fp8_m80_rows = 80;
inline constexpr int text_target_fp8_m160_rows = 160;

bool target_fp8_wide_rows(int count);

std::optional<cudaError_t> try_target_fp8_tc(const TextFp8DecodeTarget* targets, int target_count,
                                             int in_width, const TextFp8Projection* rows, int count,
                                             __nv_bfloat16* scratch, cudaStream_t stream);

using TargetFp8GateActivations = SglangOpsSm100TargetFp8GateActivationsV1;

std::optional<cudaError_t> try_target_fp8_gate_up(const TextFp8DecodeTarget (&targets)[2],
                                                  int in_width,
                                                  TargetFp8GateActivations activations,
                                                  cudaStream_t stream);

}
