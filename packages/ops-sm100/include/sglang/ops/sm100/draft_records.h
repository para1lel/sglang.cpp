#pragma once

#include "sglang/ops/sm100/decode_records.h"

inline constexpr int32_t SGLANG_OPS_SM100_DRAFT_DEPTH_ROWS = 32;

struct SglangOpsSm100DraftDepthRowsV1 {
    SglangOpsSm100DraftInt8ProjectionV1 row[SGLANG_OPS_SM100_DRAFT_DEPTH_ROWS];
};
