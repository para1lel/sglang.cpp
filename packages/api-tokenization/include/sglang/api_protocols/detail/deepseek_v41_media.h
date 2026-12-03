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
inline constexpr int image_max_source_dimension = 16384;
inline constexpr std::size_t image_max_source_pixels = 16 * std::size_t{1024} * 1024;

std::size_t image_span_tokens(int patch_height, int patch_width);
extern const decltype(SglangModelV1::prepare_rgb) prepare_rgb;
int expand_media(const void* model, SglangModelTokensV1 input, const SglangModelMediaPartV1* parts,
                 std::size_t count, SglangModelTokenSinkV1 sink, void* output,
                 SglangErrorV1* error);

}
