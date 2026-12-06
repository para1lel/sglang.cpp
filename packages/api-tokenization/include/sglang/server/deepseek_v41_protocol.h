#pragma once

#include "sglang/model_api.h"

namespace sglang::deepseek_v41 {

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
