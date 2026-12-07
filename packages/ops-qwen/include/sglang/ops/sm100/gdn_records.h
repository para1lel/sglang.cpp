#pragma once
#include "sglang/ops/sm100/text_records.h"
struct float2;
namespace sglang {
struct TextGdnWeights {
    const SglangOpsSm100Bf16 *convolution, *a_log, *dt_bias, *norm;
};
struct TextGdnState {
    SglangOpsSm100Bf16* history;
    float* recurrent;
};
struct TextGdnPrefillCheckpoint {
    int32_t rows;
    TextGdnState state;
};
struct TextGdnPrefillCheckpoints {
    const TextGdnPrefillCheckpoint* data = nullptr;
    int32_t size = 0;
};
struct TextGdnReplayRows {
    SglangOpsSm100Bf16 *qkv, *convolved, *b, *a;
};
namespace decoder {
struct VerifyGdnGateRow {
    const SglangOpsSm100Bf16* input;
    SglangOpsSm100Bf16 *output_b, *output_a;
};
struct GdnPrefillSegment {
    int32_t rows = 0;
    const SglangOpsSm100Bf16 *qkv = nullptr, *z = nullptr, *b = nullptr, *a = nullptr;
    TextGdnState state{};
    SglangOpsSm100Bf16* workspace = nullptr;
    float2* gates = nullptr;
    TextFp8Activation output{};
    void* chunk_scratch = nullptr;
    uint64_t chunk_bytes = 0;
    TextGdnPrefillCheckpoints checkpoints{};
};
}
}
