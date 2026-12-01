#ifndef SGLANG_MODEL_API_H
#define SGLANG_MODEL_API_H

#include "sglang/core/plugin_api.h"

#define SGLANG_MODEL_CAPABILITY "sglang.model"
#define SGLANG_MODEL_VERSION "1.0.0"

#ifdef __cplusplus
using SglangModelStatusV1 = int32_t;
using SglangModelToolChoiceV1 = int32_t;
using SglangModelChatInputV1 = int32_t;
using SglangModelEventKindV1 = int32_t;
using SglangModelParserEndV1 = int32_t;
using SglangModelConstraintKindV1 = int32_t;
using SglangModelMediaKindV1 = int32_t;
using SglangModelPromptSinkV1 = int (*)(void*, SglangStringV1, const struct SglangModelLiteralV1*,
                                        size_t);
#else
typedef struct SglangModelConstraintV1 SglangModelConstraintV1;
typedef struct SglangModelParserV1 SglangModelParserV1;
typedef struct SglangModelMediaV1 SglangModelMediaV1;
typedef struct SglangModelTokensV1 SglangModelTokensV1;
typedef struct SglangModelReasoningSinksV1 SglangModelReasoningSinksV1;
typedef struct SglangModelProfileV1 SglangModelProfileV1;
typedef struct SglangModelToolsV1 SglangModelToolsV1;
typedef struct SglangModelOutputRequestV1 SglangModelOutputRequestV1;
typedef struct SglangModelOutputOptionsV1 SglangModelOutputOptionsV1;
typedef struct SglangModelEventV1 SglangModelEventV1;
typedef struct SglangModelRgbV1 SglangModelRgbV1;
typedef struct SglangModelMediaPartV1 SglangModelMediaPartV1;
typedef struct SglangModelMediaInfoV1 SglangModelMediaInfoV1;
typedef struct SglangModelToolParseV1 SglangModelToolParseV1;
typedef struct SglangModelLiteralV1 SglangModelLiteralV1;
typedef int (*SglangModelPromptSinkV1)(void*, SglangStringV1, const SglangModelLiteralV1*, size_t);
typedef struct SglangModelV1 SglangModelV1;
typedef int32_t SglangModelStatusV1;
typedef int32_t SglangModelToolChoiceV1;
typedef int32_t SglangModelChatInputV1;
typedef int32_t SglangModelEventKindV1;
typedef int32_t SglangModelParserEndV1;
typedef int32_t SglangModelConstraintKindV1;
typedef int32_t SglangModelMediaKindV1;
#endif

struct SglangModelConstraintV1;
struct SglangModelParserV1;
struct SglangModelMediaV1;

struct SglangModelTokensV1 {
    const int32_t* data;
    size_t size;
};

#ifdef __cplusplus
using SglangModelTokenSinkV1 = int (*)(void*, SglangModelTokensV1);
#else
typedef int (*SglangModelTokenSinkV1)(void*, SglangModelTokensV1);
#endif
#ifdef __cplusplus
using SglangModelByteSinkV1 = int (*)(void*, SglangStringV1);
#else
typedef int (*SglangModelByteSinkV1)(void*, SglangStringV1);
#endif

struct SglangModelReasoningSinksV1 {
    void* context;
    SglangModelByteSinkV1 reasoning;
    SglangModelByteSinkV1 content;
};

#define SGLANG_MODEL_OK INT32_C(0)
#define SGLANG_MODEL_ERROR INT32_C(1)
#define SGLANG_MODEL_INVALID INT32_C(2)
#define SGLANG_MODEL_CAPACITY INT32_C(3)
#define SGLANG_MODEL_RETRY INT32_C(4)
#define SGLANG_MODEL_CANCELLED INT32_C(5)
#define SGLANG_MODEL_CONSTRAINT_FAILED INT32_C(6)
#define SGLANG_MODEL_SAMPLING_FAILED INT32_C(7)
#define SGLANG_MODEL_LENGTH INT32_C(8)

struct SglangModelProfileV1 {
    SglangStringV1 checkpoint;
    SglangStringV1 served_name;
    SglangStringV1 model_type;
    SglangStringV1 architecture;
    SglangStringV1 reasoning_parser;
    SglangStringV1 tool_call_parser;
    SglangStringV1 load_format;
    SglangStringV1 weight_version;
    SglangStringV1 accelerator;
    int32_t vocab_size;
    int32_t base_vocab_size;
    int32_t context_limit;
    SglangModelTokensV1 eos_tokens;
    int32_t vision_start;
    int32_t vision_end;
    int32_t image_pad;
    int32_t video_pad;
    int32_t has_image_understanding;
    int32_t has_audio_understanding;
    int32_t supports_inline_system;
    int32_t use_model_sampling_defaults;
    int32_t reasoning_enabled;
    int32_t tool_calls_enabled;
};

#define SGLANG_MODEL_TOOLS_NONE INT32_C(0)
#define SGLANG_MODEL_TOOLS_AUTO INT32_C(1)
#define SGLANG_MODEL_TOOLS_REQUIRED INT32_C(2)
#define SGLANG_MODEL_TOOLS_NAMED INT32_C(3)

struct SglangModelToolsV1 {
    SglangStringV1 tools;
    int32_t choice;
    int32_t parallel;
    int32_t strict;
};

#ifdef __cplusplus
using SglangModelToolsSinkV1 = int (*)(void*, const SglangModelToolsV1*);
#else
typedef int (*SglangModelToolsSinkV1)(void*, const SglangModelToolsV1*);
#endif

#define SGLANG_MODEL_CHAT_TEMPLATE INT32_C(0)
#define SGLANG_MODEL_CHAT_HTTP INT32_C(1)
#define SGLANG_MODEL_CHAT_OPENAI INT32_C(2)
#define SGLANG_MODEL_CHAT_OPENAI_RAW INT32_C(3)

struct SglangModelOutputRequestV1 {
    SglangStringV1 chat;
    SglangStringV1 prompt;
    SglangModelToolsV1 tools;
    int32_t has_media;
    int32_t has_constraint;
    int32_t model_eos_stops;
    int32_t has_text_stops;
};

struct SglangModelOutputOptionsV1 {
    SglangModelToolsV1 tools;
    int32_t separate_reasoning;
    int32_t stream_reasoning;
    int32_t prompt_has_open_think;
    int32_t complete_truncated_calls;
};

#ifdef __cplusplus
using SglangModelOutputSinkV1 = int (*)(void*, const SglangModelOutputOptionsV1*);
#else
typedef int (*SglangModelOutputSinkV1)(void*, const SglangModelOutputOptionsV1*);
#endif

#define SGLANG_MODEL_CONTENT INT32_C(0)
#define SGLANG_MODEL_REASONING INT32_C(1)
#define SGLANG_MODEL_TOOL_CALL INT32_C(2)

#define SGLANG_MODEL_PARSER_STOP INT32_C(0)
#define SGLANG_MODEL_PARSER_LENGTH INT32_C(1)
#define SGLANG_MODEL_PARSER_CANCEL INT32_C(2)

struct SglangModelEventV1 {
    int32_t kind;
    SglangStringV1 text;
    size_t index;
    SglangStringV1 name;
};

#ifdef __cplusplus
using SglangModelEventSinkV1 = int (*)(void*, const SglangModelEventV1*);
#else
typedef int (*SglangModelEventSinkV1)(void*, const SglangModelEventV1*);
#endif

#define SGLANG_MODEL_EBNF INT32_C(0)
#define SGLANG_MODEL_REGEX INT32_C(1)
#define SGLANG_MODEL_JSON_SCHEMA INT32_C(2)

#define SGLANG_MODEL_IMAGE INT32_C(0)
#define SGLANG_MODEL_VIDEO INT32_C(1)

struct SglangModelRgbV1 {
    int32_t kind;
    int32_t height;
    int32_t width;
    const uint8_t* pixels;
    size_t pixel_bytes;
    int32_t source_frame_count;
    double source_fps;
    SglangModelTokensV1 source_indices;
};

struct SglangModelMediaPartV1 {
    int32_t kind;
    int32_t temporal_pairs;
    int32_t patch_height;
    int32_t patch_width;
    const SglangModelTokensV1* video_timestamps;
    size_t video_timestamp_count;
    const float* patches;
    size_t patch_count;
};

#ifdef __cplusplus
using SglangModelPreparedMediaSinkV1 = int (*)(void*, const SglangModelMediaPartV1*);
#else
typedef int (*SglangModelPreparedMediaSinkV1)(void*, const SglangModelMediaPartV1*);
#endif

struct SglangModelMediaInfoV1 {
    int32_t kind;
    int32_t temporal_pairs;
    int32_t patch_height;
    int32_t patch_width;
    const SglangModelTokensV1* video_timestamps;
    size_t video_timestamp_count;
    SglangStringV1 digest;
};

struct SglangModelToolParseV1 {
    SglangStringV1 text;
    SglangStringV1 tools;
    SglangStringV1 parser;
};

struct SglangModelLiteralV1 {
    size_t begin;
    size_t end;
};

struct SglangModelV1 {
    uint32_t struct_size;
    const SglangModelProfileV1* (*profile)(void*);
    int (*generation_config)(void*, SglangModelByteSinkV1, void*, SglangErrorV1*);
    int (*encode)(void*, SglangStringV1, size_t, int32_t, SglangModelTokenSinkV1, void*,
                  SglangErrorV1*);
    int (*piece)(void*, int32_t, int32_t, SglangStringV1*, SglangErrorV1*);
    int (*matching_pieces)(void*, SglangStringV1, SglangModelTokenSinkV1, void*, SglangErrorV1*);
    int (*normalize_chat)(const void*, SglangStringV1, SglangModelByteSinkV1, void*,
                          SglangErrorV1*);
    int (*is_chat_template_option)(const void*, SglangStringV1);
    int (*select_chat_tools)(const void*, SglangStringV1, SglangModelToolsSinkV1, void*,
                             SglangErrorV1*);
    int (*render_chat)(void*, SglangStringV1, int32_t, const SglangModelToolsV1*,
                       SglangModelByteSinkV1, void*, SglangErrorV1*);
    int (*prepare_output)(void*, const SglangModelOutputRequestV1*, SglangModelOutputSinkV1, void*,
                          SglangModelConstraintV1**, SglangErrorV1*);
    int (*parser_create)(const void*, const SglangModelOutputOptionsV1*, SglangModelParserV1**,
                         SglangErrorV1*);
    int (*parser_push)(SglangModelParserV1*, SglangStringV1, SglangModelEventSinkV1, void*,
                       SglangErrorV1*);
    int (*parser_finish)(SglangModelParserV1*, int32_t, SglangModelEventSinkV1, void*,
                         SglangErrorV1*);
    size_t (*parser_calls)(const SglangModelParserV1*);
    void (*parser_release)(SglangModelParserV1*);
    int (*separate_reasoning)(const void*, SglangStringV1, SglangStringV1,
                              const SglangModelReasoningSinksV1*, SglangErrorV1*);
    int (*parse_tool_calls)(const void*, const SglangModelToolParseV1*, SglangModelEventSinkV1,
                            void*, SglangErrorV1*);
    int (*compile_constraint)(void*, int32_t, SglangStringV1, SglangModelConstraintV1**,
                              SglangErrorV1*);
    int32_t (*constraint_minimum_tokens)(const SglangModelConstraintV1*);
    SglangStringV1 (*constraint_budget_error)(const SglangModelConstraintV1*);
    void (*constraint_release)(SglangModelConstraintV1*);
    int (*prepare_rgb)(void*, const SglangModelRgbV1*, SglangModelPreparedMediaSinkV1, void*,
                       SglangErrorV1*);
    int (*expand_media)(const void*, SglangModelTokensV1, const SglangModelMediaPartV1*, size_t,
                        SglangModelTokenSinkV1, void*, SglangErrorV1*);
    int (*encode_media)(void*, const SglangModelMediaPartV1*, size_t, int (*cancelled)(void*),
                        void*, SglangModelMediaV1**, SglangErrorV1*);
    size_t (*media_count)(const SglangModelMediaV1*);
    const SglangModelMediaInfoV1* (*media_info)(const SglangModelMediaV1*, size_t);
    void (*media_release)(SglangModelMediaV1*);
    int (*run_generate)(void*, const SglangPluginArgsV1*, SglangErrorV1*);
    const void* (*instance_identity)(const void*);
    int32_t (*text_chat_reasoning)(const void*);
    int (*render_chat_with_retention)(void*, SglangStringV1, int32_t, const SglangModelToolsV1*,
                                      SglangModelByteSinkV1, void*, size_t*, SglangErrorV1*);
    int (*render_chat_with_literals)(void*, SglangStringV1, int32_t, const SglangModelToolsV1*,
                                     SglangModelPromptSinkV1, void*, size_t*, SglangErrorV1*);
    int (*encode_excluding)(void*, SglangStringV1, size_t, const SglangModelLiteralV1*, size_t,
                            SglangModelTokenSinkV1, void*, SglangErrorV1*);
};

#endif
