#pragma once

#include "sglang/abi/model.h"

#include <cstddef>
#include <string_view>

namespace sglang::deepseek_v41 {

inline constexpr int image_token_id = 129264;
inline constexpr std::string_view image_placeholder = "<｜deepseek_image｜>";
inline constexpr int image_patch_edge = 14;
inline constexpr int image_downsample_ratio = 3;
inline constexpr int image_max_span_tokens = 1024;

std::size_t image_span_tokens(int patch_height, int patch_width);
int32_t expand_media(const void* model, SglangTokenSpanV2 input, const SglangMediaPartV2* parts,
                     std::size_t count, SglangModelMediaPrepSinkV2 sink, void* output,
                     SglangErrorV1* error);
int32_t normalize_chat(const void* model, SglangStringV1 text, SglangModelChatSinkV2 sink,
                       void* output, SglangErrorV1* error);
int32_t is_chat_template_option(const void* model, SglangStringV1 key);
int32_t select_chat_tools(const void* model, SglangStringV1 text, SglangModelChatSinkV2 sink,
                          void* output, SglangModelChatResultV2* result, SglangErrorV1* error);
int32_t render_chat(const void* model, const SglangModelChatOpV2* req, SglangModelChatSinkV2 sink,
                    void* output, SglangModelChatResultV2* result, SglangErrorV1* error);
int32_t prepare_output(const void* model, const SglangModelChatOpV2* req,
                       SglangModelChatSinkV2 sink, void* output, SglangModelChatResultV2* result,
                       SglangErrorV1* error);
int32_t parser_create(const void* model, const SglangModelOutputOptionsV2* options,
                      SglangModelParserV2** output, SglangErrorV1* error);
int32_t parser_push(SglangModelParserV2* opaque, SglangStringV1 chunk, int32_t finish_mode,
                    SglangModelEventSinkV2 sink, void* context, size_t* calls_out,
                    SglangErrorV1* error);
void parser_release(SglangModelParserV2* opaque);
int32_t separate_reasoning(const void* model, SglangStringV1 text, SglangStringV1 name,
                           SglangModelChatSinkV2 sink, void* context, SglangErrorV1* error);
int32_t parse_tool_calls(const void* model, const SglangModelChatOpV2* req,
                         SglangModelChatSinkV2 sink, void* context, SglangErrorV1* error);
}
