#pragma once

#include "sglang/model_deepseek_v41/detail/vision/encoder.h"
#include "sglang/ops/deepseek_v41.h"

#include <cuda_bf16.h>

namespace sglang::deepseek_v41::vision {

using Bf16 = __nv_bfloat16;

inline constexpr int patch_edge = 14;
inline constexpr int patch_width = 3 * patch_edge * patch_edge;
inline constexpr int model_width = 1024;
inline constexpr int head_width = 64;
inline constexpr int heads = model_width / head_width;
inline constexpr int layers = 32;
inline constexpr int mlp_width = 2816;
inline constexpr int merge_edge = 3;
inline constexpr int merge_width = model_width * merge_edge * merge_edge;
inline constexpr int max_image_rows = 1024;
inline constexpr int rope_theta = 10000;

struct Projection {
    Matrix weight{};
    const Bf16* bias = nullptr;
};

struct Boundaries {
    const Bf16* start;
    const Bf16* newline;
    const Bf16* end;
};

void project(const Bf16* input, const Projection& projection, Bf16* out, int rows,
             cudaStream_t stream);
void convert(const float* input, Bf16* out, int rows, cudaStream_t stream);
void rms(const Bf16* input, const Bf16* weight, Bf16* out, int rows, cudaStream_t stream);
void rope_coefficients(float2* coefficients, VisionGrid grid, cudaStream_t stream);
void rotate(Bf16* qkv, const float2* coefficients, int rows, cudaStream_t stream);
void attend(const Bf16* qkv, Bf16* out, int rows, cudaStream_t stream);
void add(Bf16* residual, const Bf16* branch, int rows, cudaStream_t stream);
void gate(const Bf16* gate_up, Bf16* out, int rows, cudaStream_t stream);
void merge(const Bf16* input, Bf16* out, VisionGrid grid, VisionGrid merged_grid,
           cudaStream_t stream);
void gelu(Bf16* input, int rows, cudaStream_t stream);
void pack(const Bf16* input, const Boundaries& boundaries, Bf16* out, VisionGrid merged_grid,
          cudaStream_t stream);

}
