#pragma once
#include "sglang/ops/text_types.h"
#include <cuda_runtime.h>
namespace sglang::vision_detail {
using Bf16 = CuBf16;
inline constexpr int hidden = 1152, heads = 16, head_width = hidden / heads, table_side = 48,
                     threads = 128;
struct Grid {
    int rows, height, width, frame;
};
struct Affine {
    const Bf16 *weight, *bias;
};
struct LinearWidths {
    int input, output;
};
void cast_patches(const float* in, Bf16* o, int n, CuSt s);
void linear(const Bf16* in, Affine w, Bf16* o, int r, LinearWidths ws, CuSt s);
void positions(const Bf16* tbl, Bf16* o, Grid g, CuSt s);
void add(Bf16* dst, const Bf16* v, int n, CuSt s);
void normalize(const Bf16* in, Affine w, Bf16* o, int r, CuSt s);
void gelu(Bf16* d, int n, bool approx, CuSt s);
void make_rotary(float2* tbl, Grid g, CuSt s);
void rotate(const Bf16* qkv, const float2* tbl, Bf16* qk, Grid g, CuSt s);
void attend(const Bf16* qk, const Bf16* qkv, Bf16* ctx, Grid g, CuSt s);
}
