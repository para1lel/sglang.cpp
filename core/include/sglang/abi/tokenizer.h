#ifndef SGLANG_ABI_TOKENIZER_H
#define SGLANG_ABI_TOKENIZER_H
#include "sglang/core/plugin_api.h"
#define SGLANG_TOKENIZER_CAPABILITY "sglang.tokenizer"
#define SGLANG_TOKENIZER_VERSION "1.0.0"
#define SGLANG_TOKENIZER_OK INT32_C(0)
#define SGLANG_TOKENIZER_ERROR INT32_C(1)
#define SGLANG_TOKENIZER_INVALID INT32_C(2)
#define SGLANG_TOKENIZER_CANCELLED INT32_C(5)
#define SGLANG_TOKENIZER_LENGTH INT32_C(8)
#define SGLANG_TOKENIZER_PROFILE_DEFAULT INT32_C(0)
#define SGLANG_TOKENIZER_PROFILE_QWEN INT32_C(1)
#define SGLANG_TOKENIZER_PROFILE_DEEPSEEK_V41 INT32_C(2)
#define SGLANG_TOKENIZE_NONE UINT32_C(0)
#define SGLANG_TOKENIZE_ADD_SPECIAL UINT32_C(1)
#define SGLANG_TOKENIZE_MATCHING_PIECES UINT32_C(2)
#define SGLANG_TOKENIZE_SPLIT_SPECIAL UINT32_C(4)
#define SGLANG_CONSTRAINT_EBNF INT32_C(0)
#define SGLANG_CONSTRAINT_REGEX INT32_C(1)
#define SGLANG_CONSTRAINT_JSON_SCHEMA INT32_C(2)
#define SGLANG_CONSTRAINT_QWEN_TOOLS INT32_C(3)
#define SGLANG_MEDIA_KIND_IMAGE INT32_C(0)
#define SGLANG_MEDIA_KIND_VIDEO INT32_C(1)
struct SglangTokenizerHandleV2;
struct SglangConstraintHandleV2;
#ifndef __cplusplus
typedef struct SglangTokenizerHandleV2 SglangTokenizerHandleV2;
typedef struct SglangConstraintHandleV2 SglangConstraintHandleV2;
typedef struct SglangTokenSpanV2 SglangTokenSpanV2;
typedef struct SglangTokenLiteralV2 SglangTokenLiteralV2;
typedef struct SglangConstraintInfoV2 SglangConstraintInfoV2;
typedef struct SglangConstraintNodeV2 SglangConstraintNodeV2;
typedef struct SglangMediaRgbV2 SglangMediaRgbV2;
typedef struct SglangMediaPartV2 SglangMediaPartV2;
typedef struct SglangTokenizerV2 SglangTokenizerV2;
#endif
struct SglangTokenSpanV2 {
    const int32_t* data;
    size_t size;
};
struct SglangTokenLiteralV2 {
    size_t begin;
    size_t end;
};
struct SglangConstraintInfoV2 {
    int32_t minimum_tokens;
    int32_t is_triggered;
    int32_t uses_wide_mask;
    int32_t is_regex;
    SglangStringV1 budget_error;
};
struct SglangConstraintNodeV2 {
    const uint32_t* mask;
    size_t mask_words;
    const int32_t* allowed_tokens;
    size_t allowed_count;
    int32_t allow_eos;
};
struct SglangMediaRgbV2 {
    int32_t kind;
    int32_t height;
    int32_t width;
    const uint8_t* pixels;
    size_t pixel_bytes;
    int32_t source_frame_count;
    double source_fps;
    SglangTokenSpanV2 source_indices;
};
struct SglangMediaPartV2 {
    int32_t kind;
    int32_t temporal_pairs;
    int32_t patch_height;
    int32_t patch_width;
    const SglangTokenSpanV2* video_timestamps;
    size_t video_timestamp_count;
    const float* patches;
    size_t patch_count;
};
#ifdef __cplusplus
extern "C" {
using SglangTokenSinkV2 = int (*)(void* ctx, SglangTokenSpanV2 tokens);
using SglangConstraintMaskSinkV2 = int (*)(void* ctx, const SglangConstraintNodeV2* node);
using SglangPreparedMediaSinkV2 = int (*)(void* ctx, const SglangMediaPartV2* part);
}
#else
typedef int (*SglangTokenSinkV2)(void* ctx, SglangTokenSpanV2 tokens);
typedef int (*SglangConstraintMaskSinkV2)(void* ctx, const SglangConstraintNodeV2* node);
typedef int (*SglangPreparedMediaSinkV2)(void* ctx, const SglangMediaPartV2* part);
#endif
struct SglangTokenizerV2 {
    uint32_t struct_size;
    int32_t (*open)(void* ctx, SglangStringV1 path, int32_t profile, SglangTokenizerHandleV2** out,
                    SglangErrorV1* error);
    void (*close)(SglangTokenizerHandleV2* handle);
    int32_t (*encode)(SglangTokenizerHandleV2* handle, uint32_t flags, SglangStringV1 text,
                      size_t max_tokens, const SglangTokenLiteralV2* literals, size_t literal_count,
                      SglangTokenSinkV2 sink, void* sink_ctx, SglangErrorV1* error);
    int32_t (*decode_piece)(const SglangTokenizerHandleV2* handle, int32_t token_id,
                            int32_t skip_special, SglangStringV1* out, SglangErrorV1* error);
    int32_t (*vocab_size)(const SglangTokenizerHandleV2* handle);
    int32_t (*constraint_compile)(SglangTokenizerHandleV2* handle, int32_t kind,
                                  SglangStringV1 spec, SglangConstraintHandleV2** out,
                                  SglangConstraintInfoV2* info, SglangErrorV1* error);
    int32_t (*constraint_mask)(const SglangConstraintHandleV2* constraint, int32_t state,
                               int32_t remaining, int32_t force_mask,
                               SglangConstraintMaskSinkV2 sink, void* sink_ctx,
                               SglangErrorV1* error);
    int32_t (*constraint_advance)(const SglangConstraintHandleV2* constraint, int32_t state,
                                  int32_t token_id, int32_t remaining, int32_t* next_state,
                                  int32_t* finished, SglangErrorV1* error);
    void (*constraint_release)(SglangConstraintHandleV2* constraint);
    int32_t (*preprocess_media)(SglangTokenizerHandleV2* handle, const SglangMediaRgbV2* input,
                                SglangPreparedMediaSinkV2 sink, void* sink_ctx,
                                SglangErrorV1* error);
};
#endif
