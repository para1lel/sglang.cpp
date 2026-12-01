#pragma once

#include "sglang/parallel/dep_api.h"

#include <array>
#include <cstdint>
#include <vector>

namespace sglang {

class Tokenizer;

namespace deepseek_v41 {

inline constexpr int engram_orders = 3;
inline constexpr int engram_lookbacks = engram_orders + 1;
inline constexpr int engram_heads = 8;
inline constexpr int engram_columns = engram_orders * engram_heads;
inline constexpr int engram_row_width = 256;
inline constexpr int engram_scale_width = engram_row_width / 32;
inline constexpr int engram_input_width = engram_columns * engram_row_width;
inline constexpr std::array engram_layers{1, 14};
inline constexpr int engram_pad_id = 2;

struct EngramHashColumn {
    uint64_t reciprocal;
    uint32_t prime;
    uint32_t offset;
};

struct EngramHashLayout {
    uint64_t multipliers[engram_lookbacks];
    EngramHashColumn columns[engram_columns];
    uint32_t shard_end[SGLANG_DEP_RANKS];
};

std::vector<uint32_t> engram_token_map(const Tokenizer& tokenizer);
std::array<EngramHashLayout, engram_layers.size()> engram_hash_layouts();

}
}
