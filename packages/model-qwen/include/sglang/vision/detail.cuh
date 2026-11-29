#pragma once

#include "sglang/vision.h"
#include "sglang/vision/device.h"

#include <array>
#include <string_view>

namespace sglang::vision_detail {

inline constexpr int feedforward = 4304;
inline constexpr int merge_width = 4 * hidden;
inline constexpr int depth = 27;
inline constexpr std::size_t weight_bytes = 921460192;

void check(cudaError_t status, std::string_view operation);
bool cleanup(cudaError_t status, const char* operation) noexcept;

struct Block {
    Affine norm1;
    Affine qkv;
    Affine attention;
    Affine norm2;
    Affine fc1;
    Affine fc2;
};

struct Weights {
    Affine patch;
    const Bf16* position;
    std::array<Block, depth> blocks;
    Affine merge_norm;
    Affine merge_fc1;
    Affine merge_fc2;
};

Weights load_weights(const Checkpoint& checkpoint, Bf16* destination);

}
