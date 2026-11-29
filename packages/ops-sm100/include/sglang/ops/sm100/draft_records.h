#pragma once

#include "sglang/ops/sm100/decode_records.h"
#include "sglang/ops/sm100/tensor_map.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100DraftDepthRowsV1 SglangOpsSm100DraftDepthRowsV1;
typedef struct SglangOpsSm100DraftDepthScratchV1 SglangOpsSm100DraftDepthScratchV1;
typedef struct SglangOpsSm100DraftDepthViewV1 SglangOpsSm100DraftDepthViewV1;
#endif

#ifdef __cplusplus
inline constexpr int32_t SGLANG_OPS_SM100_DRAFT_DEPTH_ROWS = 32;
#else
enum { SGLANG_OPS_SM100_DRAFT_DEPTH_ROWS = 32 };
#endif

struct SglangOpsSm100DraftDepthRowsV1 {
    SglangOpsSm100DraftInt8ProjectionV1 row[SGLANG_OPS_SM100_DRAFT_DEPTH_ROWS];
};

struct SglangOpsSm100DraftDepthScratchV1 {
    SglangOpsSm100TensorMap* weights;
    SglangOpsSm100TensorMap* activation16;
    SglangOpsSm100TensorMap* activation32;
    uint8_t* activation;
    float* maxima;
    int32_t fused_winner;
};

struct SglangOpsSm100DraftDepthViewV1 {
    const SglangOpsSm100TensorMap* weights;
    const SglangOpsSm100TensorMap* activation16;
    const SglangOpsSm100TensorMap* activation32;
    uint8_t* activation;
    float* maxima;
};
