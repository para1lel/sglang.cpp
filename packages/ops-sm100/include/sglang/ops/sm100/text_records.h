#pragma once

#include "sglang/ops/sm100/types.h"

struct SglangOpsSm100TextFp8ActivationV1 {
    uint8_t* values;
    float* scales;
};

struct SglangOpsSm100TextFp8ActivationViewV1 {
    const uint8_t* values;
    const float* scales;
};

struct SglangOpsSm100TextFp8QuantizeRowV1 {
    const SglangOpsSm100Bf16* input;
    SglangOpsSm100TextFp8ActivationV1 output;
};

struct SglangOpsSm100TextFp8ProjectionV1 {
    SglangOpsSm100TextFp8ActivationViewV1 input;
    SglangOpsSm100Bf16* output;
};

struct SglangOpsSm100TextFp8DecodeTargetV1 {
    const uint8_t* weight;
    const SglangOpsSm100Bf16* weight_scales;
    int32_t out_width;
    SglangOpsSm100Bf16* output;
};

struct SglangOpsSm100TextBf16ProjectionV1 {
    const SglangOpsSm100Bf16* input;
    SglangOpsSm100Bf16* output;
};

struct SglangOpsSm100TextModelStateRowV1 {
    SglangOpsSm100Bf16* hidden = nullptr;
    SglangOpsSm100Bf16* residual = nullptr;
};

struct SglangOpsSm100Fp8WeightV1 {
    const uint8_t* values = nullptr;
    const SglangOpsSm100Bf16* scales = nullptr;
    int32_t rows = 0;
    int32_t columns = 0;
};

namespace sglang {
using TextFp8Activation = SglangOpsSm100TextFp8ActivationV1;
using TextFp8ActivationView = SglangOpsSm100TextFp8ActivationViewV1;
using TextFp8QuantizeRow = SglangOpsSm100TextFp8QuantizeRowV1;
using TextFp8Projection = SglangOpsSm100TextFp8ProjectionV1;
using TextFp8DecodeTarget = SglangOpsSm100TextFp8DecodeTargetV1;
using TextBf16Projection = SglangOpsSm100TextBf16ProjectionV1;
using TextModelStateRow = SglangOpsSm100TextModelStateRowV1;
}

namespace sglang::decoder {
using Fp8Weight = SglangOpsSm100Fp8WeightV1;
}
