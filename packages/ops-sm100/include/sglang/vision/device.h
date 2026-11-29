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

cudaError_t submit_cast_patches(const float* input, Bf16* output, int count, cudaStream_t stream);
cudaError_t submit_linear(const Bf16* input, Affine weights, Bf16* output, int rows,
                          LinearWidths widths, cudaStream_t stream);
cudaError_t submit_positions(const Bf16* table, Bf16* output, Grid grid, cudaStream_t stream);
cudaError_t submit_add(Bf16* destination, const Bf16* value, int count, cudaStream_t stream);
cudaError_t submit_normalize(const Bf16* input, Affine weights, Bf16* output, int rows,
                             cudaStream_t stream);
cudaError_t submit_gelu(Bf16* data, int count, bool approximate, cudaStream_t stream);
cudaError_t submit_make_rotary(float2* table, Grid grid, cudaStream_t stream);
cudaError_t submit_rotate(const Bf16* qkv, const float2* table, Bf16* qk, Grid grid,
                          cudaStream_t stream);
cudaError_t submit_attend(const Bf16* qk, const Bf16* qkv, Bf16* context, Grid grid,
                          cudaStream_t stream);

void cast_patches(const float* input, Bf16* output, int count, cudaStream_t stream);
void linear(const Bf16* input, Affine weights, Bf16* output, int rows, LinearWidths widths,
            cudaStream_t stream);
void positions(const Bf16* table, Bf16* output, Grid grid, cudaStream_t stream);
void add(Bf16* destination, const Bf16* value, int count, cudaStream_t stream);
void normalize(const Bf16* input, Affine weights, Bf16* output, int rows, cudaStream_t stream);
void gelu(Bf16* data, int count, bool approximate, cudaStream_t stream);
void make_rotary(float2* table, Grid grid, cudaStream_t stream);
void rotate(const Bf16* qkv, const float2* table, Bf16* qk, Grid grid, cudaStream_t stream);
void attend(const Bf16* qk, const Bf16* qkv, Bf16* context, Grid grid, cudaStream_t stream);

}
