#pragma once

#include "sglang/ops/sm100/types.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100TextFp8ActivationV1 SglangOpsSm100TextFp8ActivationV1;
typedef struct SglangOpsSm100TextFp8ActivationViewV1 SglangOpsSm100TextFp8ActivationViewV1;
typedef struct SglangOpsSm100TextFp8QuantizeRowV1 SglangOpsSm100TextFp8QuantizeRowV1;
typedef struct SglangOpsSm100TextFp8ProjectionV1 SglangOpsSm100TextFp8ProjectionV1;
typedef struct SglangOpsSm100TextFp8DecodeTargetV1 SglangOpsSm100TextFp8DecodeTargetV1;
typedef struct SglangOpsSm100TextBf16ProjectionV1 SglangOpsSm100TextBf16ProjectionV1;
typedef struct SglangOpsSm100TextModelStateRowV1 SglangOpsSm100TextModelStateRowV1;
typedef struct SglangOpsSm100Fp8WeightV1 SglangOpsSm100Fp8WeightV1;
#endif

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
#ifdef __cplusplus
    SglangOpsSm100Bf16* hidden = nullptr;
    SglangOpsSm100Bf16* residual = nullptr;
#else
    SglangOpsSm100Bf16* hidden;
    SglangOpsSm100Bf16* residual;
#endif
};

struct SglangOpsSm100Fp8WeightV1 {
#ifdef __cplusplus
    const uint8_t* values = nullptr;
    const SglangOpsSm100Bf16* scales = nullptr;
    int32_t rows = 0;
    int32_t columns = 0;
#else
    const uint8_t* values;
    const SglangOpsSm100Bf16* scales;
    int32_t rows;
    int32_t columns;
#endif
};

#ifdef __cplusplus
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
#endif
