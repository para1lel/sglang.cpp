#pragma once

#include "sglang/ops/sm100/text_records.h"
#include "sglang/ops/sm100/types.h"

#ifdef __cplusplus
inline constexpr int32_t SGLANG_OPS_SM100_TEXT_GDN_PREFILL = 0;
inline constexpr int32_t SGLANG_OPS_SM100_TEXT_GDN_DECODE = 1;
using SglangOpsSm100TextGdnModeV1 = int32_t;
#else
enum {
    SGLANG_OPS_SM100_TEXT_GDN_PREFILL = 0,
    SGLANG_OPS_SM100_TEXT_GDN_DECODE = 1,
};

typedef int32_t SglangOpsSm100TextGdnModeV1;
#endif

#ifdef __cplusplus
struct float2;
using SglangOpsSm100Float2 = float2;
#else
typedef struct SglangOpsSm100Float2 SglangOpsSm100Float2;
typedef struct SglangOpsSm100TextGdnWeightsV1 SglangOpsSm100TextGdnWeightsV1;
typedef struct SglangOpsSm100TextGdnStateV1 SglangOpsSm100TextGdnStateV1;
typedef struct SglangOpsSm100TextGdnPrefillCheckpointV1 SglangOpsSm100TextGdnPrefillCheckpointV1;
typedef struct SglangOpsSm100TextGdnPrefillCheckpointsV1 SglangOpsSm100TextGdnPrefillCheckpointsV1;
typedef struct SglangOpsSm100TextGdnReplayRowsV1 SglangOpsSm100TextGdnReplayRowsV1;
typedef struct SglangOpsSm100VerifyGdnGateRowV1 SglangOpsSm100VerifyGdnGateRowV1;
typedef struct SglangOpsSm100GdnPrefillSegmentV1 SglangOpsSm100GdnPrefillSegmentV1;
#endif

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
#ifdef __cplusplus
    const SglangOpsSm100TextGdnPrefillCheckpointV1* data = nullptr;
    int32_t size = 0;
#else
    const SglangOpsSm100TextGdnPrefillCheckpointV1* data;
    int32_t size;
#endif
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
#ifdef __cplusplus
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
#else
    int32_t rows;
    const SglangOpsSm100Bf16* qkv;
    const SglangOpsSm100Bf16* z;
    const SglangOpsSm100Bf16* b;
    const SglangOpsSm100Bf16* a;
    SglangOpsSm100TextGdnStateV1 state;
    SglangOpsSm100Bf16* workspace;
    SglangOpsSm100Float2* gates;
    SglangOpsSm100TextFp8ActivationV1 output;
    void* chunk_scratch;
    uint64_t chunk_bytes;
    SglangOpsSm100TextGdnPrefillCheckpointsV1 checkpoints;
#endif
};

#ifdef __cplusplus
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
#endif
