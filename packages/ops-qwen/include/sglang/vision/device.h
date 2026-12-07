#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace sglang::vision_detail {
using Bf16 = __nv_bfloat16;
inline constexpr int hidden = 1152;
inline constexpr int heads = 16;
inline constexpr int head_width = hidden / heads;
inline constexpr int table_side = 48;
inline constexpr int threads = 128;
struct Grid {
    int rows;
    int height;
    int width;
    int frame;
};
struct Affine {
    const Bf16* weight;
    const Bf16* bias;
};
struct LinearWidths {
    int input;
    int output;
};
void cast_patches(const float* input, Bf16* output, int n, cudaStream_t stream);
void linear(const Bf16* input, Affine weights, Bf16* output, int rows, LinearWidths ws,
            cudaStream_t stream);
void positions(const Bf16* tbl, Bf16* output, Grid grid, cudaStream_t stream);
void add(Bf16* dst, const Bf16* value, int n, cudaStream_t stream);
void normalize(const Bf16* input, Affine weights, Bf16* output, int rows, cudaStream_t stream);
void gelu(Bf16* data, int n, bool approximate, cudaStream_t stream);
void make_rotary(float2* tbl, Grid grid, cudaStream_t stream);
void rotate(const Bf16* qkv, const float2* tbl, Bf16* qk, Grid grid, cudaStream_t stream);
void attend(const Bf16* qk, const Bf16* qkv, Bf16* ctx, Grid grid, cudaStream_t stream);
}
