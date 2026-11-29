#pragma once

#include "sglang/json.h"

#include <array>

namespace sglang::server {

inline constexpr std::array completion_ordered_members{
    json::OrderedMember{.key = "response_format", .root_only = true},
    json::OrderedMember{"logit_bias"},
};
inline constexpr std::array native_generate_ordered_members{
    json::OrderedMember{"logit_bias"},
};
inline constexpr json::ParseOptions completion_json{
    .wide_integers = true,
    .ordered_members = completion_ordered_members,
};
inline constexpr json::ParseOptions native_generate_json{
    .ordered_members = native_generate_ordered_members,
};
inline constexpr json::ParseOptions python_request_json{
    .ordered = true,
    .last_key_wins = true,
    .wide_integers = true,
    .float_range = json::FloatRange::allow_underflow_and_overflow,
};
inline constexpr json::ParseOptions tool_history_json{
    .ordered = true,
    .last_key_wins = true,
    .float_range = json::FloatRange::allow_underflow,
};
inline constexpr json::ParseOptions chat_tokenization_json{
    .ordered = true,
    .wide_integers = true,
    .float_range = json::FloatRange::allow_underflow,
};

}
