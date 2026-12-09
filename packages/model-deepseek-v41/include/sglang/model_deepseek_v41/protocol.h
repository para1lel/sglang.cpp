#pragma once

#include "sglang/model_api.h"

#include <cstddef>
#include <string_view>

namespace sglang::deepseek_v41 {

inline constexpr int image_token_id = 129264;
inline constexpr std::string_view image_placeholder = "<｜deepseek_image｜>";
inline constexpr int image_patch_edge = 14;
inline constexpr int image_downsample_ratio = 3;
inline constexpr int image_max_span_tokens = 1024;

std::size_t image_span_tokens(int patch_height, int patch_width);
int expand_media(const void* model, SglangModelTokensV1 input, const SglangModelMediaPartV1* parts,
                 std::size_t count, SglangModelTokenSinkV1 sink, void* output,
                 SglangErrorV1* error);
int normalize_chat(const void* model, SglangStringV1 text, SglangModelByteSinkV1 sink, void* output,
                   SglangErrorV1* error);
int is_chat_template_option(const void* model, SglangStringV1 key);
int select_chat_tools(const void* model, SglangStringV1 text, SglangModelToolsSinkV1 sink,
                      void* output, SglangErrorV1* error);
int render_chat(void* context, SglangStringV1 text, int32_t input, const SglangModelToolsV1* tools,
                SglangModelByteSinkV1 sink, void* output, SglangErrorV1* error);
extern const decltype(SglangModelV1::render_chat_with_retention) render_chat_with_retention;
extern const decltype(SglangModelV1::render_chat_with_literals) render_chat_with_literals;
extern const decltype(SglangModelV1::prepare_output) prepare_output;
int parser_create(const void* model, const SglangModelOutputOptionsV1* options,
                  SglangModelParserV1** output, SglangErrorV1* error);
int parser_push(SglangModelParserV1* opaque, SglangStringV1 text, SglangModelEventSinkV1 sink,
                void* context, SglangErrorV1* error);
int parser_finish(SglangModelParserV1* opaque, int32_t end, SglangModelEventSinkV1 sink,
                  void* context, SglangErrorV1* error);
size_t parser_calls(const SglangModelParserV1* opaque);
void parser_release(SglangModelParserV1* opaque);
int separate_reasoning(const void* model, SglangStringV1 text, SglangStringV1 name,
                       const SglangModelReasoningSinksV1* sinks, SglangErrorV1* error);
int parse_tool_calls(const void* model, const SglangModelToolParseV1* request,
                     SglangModelEventSinkV1 sink, void* context, SglangErrorV1* error);
int32_t text_chat_reasoning(const void* model);

}
