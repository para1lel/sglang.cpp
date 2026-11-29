#ifndef SGLANG_OPS_SM100_H
#define SGLANG_OPS_SM100_H

#include "sglang/ops/sm100/decode.h"
#include "sglang/ops/sm100/gqa.h"
#include "sglang/ops/sm100/fp8.h"
#include "sglang/ops/sm100/attention.h"
#include "sglang/ops/sm100/text.h"
#include "sglang/ops/sm100/projection.h"
#include "sglang/ops/sm100/replay.h"
#include "sglang/ops/sm100/gdn.h"
#include "sglang/ops/sm100/prefill.h"
#include "sglang/ops/sm100/draft.h"
#include "sglang/ops/sm100/vocabulary.h"
#include "sglang/ops/sm100/verify.h"

#define SGLANG_OPS_SM100_CAPABILITY "sglang.ops.cuda.sm100"
#define SGLANG_OPS_SM100_VERSION "1.0.0"

#ifndef __cplusplus
typedef struct SglangOpsSm100VisionGridV1 SglangOpsSm100VisionGridV1;
#endif

struct SglangOpsSm100VisionGridV1 {
    int32_t rows;
    int32_t height;
    int32_t width;
    int32_t frame;
};

#ifndef __cplusplus
typedef struct SglangOpsSm100VisionV1 SglangOpsSm100VisionV1;
#endif

struct SglangOpsSm100VisionV1 {
    uint32_t struct_size;
    int32_t (*cast_patches)(const float* input, void* output, int32_t count, void* stream);
    int32_t (*linear)(const void* input, const void* weight, const void* bias, void* output,
                      int32_t rows, int32_t input_width, int32_t output_width, void* stream);
    int32_t (*positions)(const void* table, void* output, SglangOpsSm100VisionGridV1 grid,
                         void* stream);
    int32_t (*add)(void* destination, const void* value, int32_t count, void* stream);
    int32_t (*normalize)(const void* input, const void* weight, const void* bias, void* output,
                         int32_t rows, void* stream);
    int32_t (*gelu)(void* data, int32_t count, int32_t approximate, void* stream);
    int32_t (*make_rotary)(void* table, SglangOpsSm100VisionGridV1 grid, void* stream);
    int32_t (*rotate)(const void* qkv, const void* table, void* qk, SglangOpsSm100VisionGridV1 grid,
                      void* stream);
    int32_t (*attend)(const void* qk, const void* qkv, void* context,
                      SglangOpsSm100VisionGridV1 grid, void* stream);
};

#ifndef __cplusplus
typedef struct SglangOpsSm100V1 SglangOpsSm100V1;
#endif

struct SglangOpsSm100V1 {
    uint32_t struct_size;
    const char* implementation;
    const char* numerical_semantics;
    int32_t (*embedding)(const SglangOpsSm100ContextV1* context, const void* weight,
                         int32_t vocabulary, int32_t width, int32_t token, void* output,
                         void* stream);
    int32_t (*embedding_rows)(const SglangOpsSm100ContextV1* context, const void* weight,
                              int32_t vocabulary, int32_t width, const int32_t* tokens,
                              int32_t count, void* output, void* stream);
    int32_t (*decode_embedding)(const SglangOpsSm100ContextV1* context, const void* weight,
                                int32_t vocabulary, int32_t width,
                                const SglangOpsSm100LogitCandidateV1* previous, void* output,
                                void* stream);
    const SglangOpsSm100VisionV1* vision;
    const SglangOpsSm100DecodeV1* decode;
    const SglangOpsSm100GqaV1* gqa;
    const SglangOpsSm100Fp8V1* fp8;
    const SglangOpsSm100AttentionV1* attention;
    const SglangOpsSm100TextV1* text;
    const SglangOpsSm100ProjectionV1* projection;
    const SglangOpsSm100ReplayV1* replay;
    const SglangOpsSm100GdnV1* gdn;
    const SglangOpsSm100PrefillV1* prefill;
    const SglangOpsSm100DraftV1* draft;
    const SglangOpsSm100VocabularyV1* vocabulary;
    const SglangOpsSm100VerifyV1* verify;
};

#endif
