#pragma once
#include "sglang/ops/sm100/types.h"
namespace sglang {
struct TextFp8Activation {
    uint8_t* values;
    float* scales;
};
struct TextFp8ActivationView {
    const uint8_t* values;
    const float* scales;
};
struct TextFp8QuantizeRow {
    const SglangOpsSm100Bf16* input;
    TextFp8Activation output;
};
struct TextFp8Projection {
    TextFp8ActivationView input;
    SglangOpsSm100Bf16* output;
};
struct TextFp8DecodeTarget {
    const uint8_t* weight;
    const SglangOpsSm100Bf16* weight_scales;
    int32_t out_width;
    SglangOpsSm100Bf16* output;
};
struct TextBf16Projection {
    const SglangOpsSm100Bf16* input;
    SglangOpsSm100Bf16* output;
};
struct TextModelStateRow {
    SglangOpsSm100Bf16 *hidden = nullptr, *residual = nullptr;
};
namespace decoder {
struct Fp8Weight {
    const uint8_t* values = nullptr;
    const SglangOpsSm100Bf16* scales = nullptr;
    int32_t rows = 0, columns = 0;
};
}
}
