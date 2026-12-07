#pragma once

#include "sglang/ops/sm100/text_records.h"
#include "sglang/ops/sm100/types.h"

inline constexpr int32_t SGLANG_OPS_SM100_TEXT_GDN_PREFILL = 0;
inline constexpr int32_t SGLANG_OPS_SM100_TEXT_GDN_DECODE = 1;
using SglangOpsSm100TextGdnModeV1 = int32_t;

struct float2;
using SglangOpsSm100Float2 = float2;

struct SglangOpsSm100TextGdnWeightsV1 {
    const SglangOpsSm100Bf16* convolution;
    const SglangOpsSm100Bf16* a_log;
    const SglangOpsSm100Bf16* dt_bias;
    const SglangOpsSm100Bf16* norm;
};

struct SglangOpsSm100TextGdnStateV1 {
    SglangOpsSm100Bf16* history;
    float* recurrent;
};

struct SglangOpsSm100TextGdnPrefillCheckpointV1 {
    int32_t rows;
    SglangOpsSm100TextGdnStateV1 state;
};

struct SglangOpsSm100TextGdnPrefillCheckpointsV1 {
    const SglangOpsSm100TextGdnPrefillCheckpointV1* data = nullptr;
    int32_t size = 0;
};

struct SglangOpsSm100TextGdnReplayRowsV1 {
    SglangOpsSm100Bf16* qkv;
    SglangOpsSm100Bf16* convolved;
    SglangOpsSm100Bf16* b;
    SglangOpsSm100Bf16* a;
};

struct SglangOpsSm100VerifyGdnGateRowV1 {
    const SglangOpsSm100Bf16* input;
    SglangOpsSm100Bf16* output_b;
    SglangOpsSm100Bf16* output_a;
};

struct SglangOpsSm100GdnPrefillSegmentV1 {
    int32_t rows = 0;
    const SglangOpsSm100Bf16* qkv = nullptr;
    const SglangOpsSm100Bf16* z = nullptr;
    const SglangOpsSm100Bf16* b = nullptr;
    const SglangOpsSm100Bf16* a = nullptr;
    SglangOpsSm100TextGdnStateV1 state{};
    SglangOpsSm100Bf16* workspace = nullptr;
    SglangOpsSm100Float2* gates = nullptr;
    SglangOpsSm100TextFp8ActivationV1 output{};
    void* chunk_scratch = nullptr;
    uint64_t chunk_bytes = 0;
    SglangOpsSm100TextGdnPrefillCheckpointsV1 checkpoints{};
};

namespace sglang {
using TextGdnWeights = SglangOpsSm100TextGdnWeightsV1;
using TextGdnState = SglangOpsSm100TextGdnStateV1;
using TextGdnPrefillCheckpoint = SglangOpsSm100TextGdnPrefillCheckpointV1;
using TextGdnPrefillCheckpoints = SglangOpsSm100TextGdnPrefillCheckpointsV1;
using TextGdnReplayRows = SglangOpsSm100TextGdnReplayRowsV1;

namespace decoder {
using VerifyGdnGateRow = SglangOpsSm100VerifyGdnGateRowV1;
using GdnPrefillSegment = SglangOpsSm100GdnPrefillSegmentV1;
}
}
