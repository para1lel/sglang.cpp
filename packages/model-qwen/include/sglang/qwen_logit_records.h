#ifndef SGLANG_QWEN_LOGIT_RECORDS_H
#define SGLANG_QWEN_LOGIT_RECORDS_H

#ifdef __cplusplus
inline constexpr int SGLANG_QWEN_MAX_TOP_LOGPROBS = 20;
#else
typedef struct SglangQwenLogitBiasV1 SglangQwenLogitBiasV1;
typedef struct SglangQwenLogitV1 SglangQwenLogitV1;
typedef struct SglangQwenLogprobV1 SglangQwenLogprobV1;

enum { SGLANG_QWEN_MAX_TOP_LOGPROBS = 20 };
#endif

struct SglangQwenLogitBiasV1 {
    int token_id;
    float bias;
};

struct SglangQwenLogitV1 {
    int token_id;
    float logit;
};

struct SglangQwenLogprobV1 {
    int token_id;
    float value;
};

#ifdef __cplusplus
namespace sglang {
using DecoderLogitBias = SglangQwenLogitBiasV1;
using DecoderLogit = SglangQwenLogitV1;
using DecoderLogprob = SglangQwenLogprobV1;
}
#endif

#endif
