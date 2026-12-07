#pragma once

#include "sglang/ops/sm100/text_records.h"

struct SglangOpsSm100TensorEncoderV1;

struct SglangOpsSm100LaunchTargetV1 {
    int32_t device;
    int32_t sm_count;
    const struct SglangOpsSm100TensorEncoderV1* encoder;
};

struct SglangOpsSm100Bf16HeadRowV1 {
    const SglangOpsSm100Bf16* input;
    SglangOpsSm100Bf16* output;
};

inline constexpr int32_t SGLANG_OPS_SM100_TARGET_FP8_GATE_ROWS_V1 = 10;

struct SglangOpsSm100TargetFp8GateActivationsV1 {
    const SglangOpsSm100TextFp8ActivationV1* input;
    const SglangOpsSm100TextFp8ActivationV1* quantized;
};
