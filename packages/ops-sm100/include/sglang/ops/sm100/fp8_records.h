#pragma once

#include "sglang/ops/sm100/text_records.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100PrefillScaledShapeV1 SglangOpsSm100PrefillScaledShapeV1;
typedef struct SglangOpsSm100PrefillFp8ProjectionV1 SglangOpsSm100PrefillFp8ProjectionV1;
#endif

struct SglangOpsSm100PrefillScaledShapeV1 {
    int32_t rows;
    int32_t out_width;
    int32_t in_width;
};

struct SglangOpsSm100PrefillFp8ProjectionV1 {
    const uint8_t* weight;
    const SglangOpsSm100Bf16* scales;
    SglangOpsSm100Bf16* output;
    int32_t width;
};
