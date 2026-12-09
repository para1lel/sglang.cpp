#pragma once

#include "sglang/qwen_logit_records.h"

#include <cstdint>

#include <cuda_bf16.h>

namespace sglang::decoder {

struct SamplingParameters {
    double temperature = 0.0;
    double top_p = 0.0;
    int top_k = 0;
    std::uint64_t seed = 0;
    double min_p = 0.0;
};

struct SamplingRow {
    const __nv_bfloat16* scores = nullptr;
    int* token = nullptr;
    SamplingParameters parameters{};
    int position = 0;
};

struct OutputPenalties {
    float* frequency_totals = nullptr;
    std::uint8_t* seen = nullptr;
    float frequency = 0.0F;
    float presence = 0.0F;
    double repetition = 1.0;
};

struct LogitMasks {
    const std::uint32_t* allowed = nullptr;
    const std::uint32_t* denied = nullptr;
};

struct GeneratedLogprobReadback {
    SglangQwenLogprobV1 selected;
    SglangQwenLogprobV1 alternatives[SGLANG_QWEN_MAX_TOP_LOGPROBS];
};

struct RepetitionSelection {
    const SamplingParameters* sampling = nullptr;
    int position = 0;
    int* token = nullptr;
    int top = -1;
    GeneratedLogprobReadback* logprobs = nullptr;
    SglangQwenLogitV1* debug = nullptr;
    int debug_count = 0;
};

using DecoderLogitBias = SglangQwenLogitBiasV1;

}
