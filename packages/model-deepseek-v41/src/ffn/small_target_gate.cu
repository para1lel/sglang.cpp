#include "sglang/model_deepseek_v41/detail/small_target_gate.h"

#include <cuda_bf16.h>
#include <math_constants.h>

namespace sglang::deepseek_v41::small_target_gate {

namespace {

constexpr int experts = 384;
constexpr int hidden = 5120;
constexpr int top_k = 6;
constexpr int split_k = 6;

template <int Rows>
__global__ void project_dot(const __nv_bfloat16* input, const uint16_t* packed_weight,
                            float* logits) {
    const auto* weight = reinterpret_cast<const __nv_bfloat16*>(packed_weight);
    constexpr int threads = 128;
    constexpr int items = 8;
    const int thread = static_cast<int>(threadIdx.x);
    const int expert = static_cast<int>(blockIdx.x);
    const int offset = thread * items;
    float sum[Rows]{};
    for (int k = offset; k < hidden; k += threads * items) {
        const auto b =
            *reinterpret_cast<const uint4*>(weight + static_cast<ptrdiff_t>((expert * hidden) + k));
        const auto* b_values = reinterpret_cast<const __nv_bfloat16*>(&b);
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const auto a =
                *reinterpret_cast<const uint4*>(input + static_cast<ptrdiff_t>((row * hidden) + k));
            const auto* a_values = reinterpret_cast<const __nv_bfloat16*>(&a);
#pragma unroll
            for (int i = 0; i < items; ++i) {
                sum[row] = __fmaf_rn(__bfloat162float(a_values[i]), __bfloat162float(b_values[i]),
                                     sum[row]);
            }
        }
    }
    __shared__ float partial[Rows][threads / 32];
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
        for (int delta = 16; delta != 0; delta /= 2) {
            sum[row] += __shfl_xor_sync(0xffffffff, sum[row], delta);
        }
        if (thread % 32 == 0) {
            partial[row][thread / 32] = sum[row];
        }
    }
    __syncthreads();
    if (thread < Rows) {
        const auto& p = partial[thread];
        logits[(thread * experts) + expert] = ((p[0] + p[1]) + p[2]) + p[3];
    }
}

__device__ inline unsigned pair(const __nv_bfloat16* address) {
    return *reinterpret_cast<const unsigned*>(address);
}

__global__ void project_split(const __nv_bfloat16* input, const uint16_t* packed_weight,
                              float* logits, int rows) {
    const auto* weight = reinterpret_cast<const __nv_bfloat16*>(packed_weight);
    constexpr int tile_n = 16;
    constexpr int tile_k = 256;
    constexpr int mma_warps = 4;
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % 32;
    const int warp = thread / 32;
    const int row_lo = lane / 4;
    const int row_hi = row_lo + 8;
    const int column = static_cast<int>(blockIdx.x) * tile_n;
    const int expert = column + (lane / 4);
    const int split = static_cast<int>(blockIdx.y);
    const int expert_col = 2 * (lane % 4);
    float acc[2][4]{};
    for (int tile = split; tile < hidden / tile_k; tile += split_k) {
#pragma unroll
        for (int k_block = 0; k_block < tile_k / (mma_warps * 16); ++k_block) {
            const int k = (tile * tile_k) + ((warp + (k_block * mma_warps)) * 16) + expert_col;
            const int lo = (row_lo * hidden) + k;
            const int hi = (row_hi * hidden) + k;
            const unsigned a0 = row_lo < rows ? pair(input + lo) : 0;
            const unsigned a1 = row_hi < rows ? pair(input + hi) : 0;
            const unsigned a2 = row_lo < rows ? pair(input + lo + 8) : 0;
            const unsigned a3 = row_hi < rows ? pair(input + hi + 8) : 0;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const auto* b = weight + static_cast<ptrdiff_t>(((expert + (n * 8)) * hidden) + k);
                const unsigned b0 = pair(b);
                const unsigned b1 = pair(b + 8);
                auto& c = acc[n];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
    }
    __shared__ float partial[mma_warps][16 * tile_n];
    const int local = (row_lo * tile_n) + expert_col;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        partial[warp][local + (n * 8)] = acc[n][0];
        partial[warp][local + (n * 8) + 1] = acc[n][1];
        partial[warp][local + (n * 8) + (8 * tile_n)] = acc[n][2];
        partial[warp][local + (n * 8) + (8 * tile_n) + 1] = acc[n][3];
    }
    __syncthreads();
    for (int index = thread; index < rows * tile_n; index += static_cast<int>(blockDim.x)) {
        const float p0 = partial[0][index];
        const float p1 = partial[1][index];
        const float p2 = partial[2][index];
        const float p3 = partial[3][index];
        logits[(((split * rows) + (index / tile_n)) * experts) + column + (index % tile_n)] =
            ((p0 + p1) + p2) + p3;
    }
}

struct Candidate {
    float score;
    int id;
};

__device__ inline Candidate better(Candidate a, Candidate b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}

enum class RowCount : int {};

template <bool Split>
__global__ void select(float* logits, const float* bias, const float* image_bias,
                       const uint16_t* image_mask, int32_t* ids, float* weights, RowCount row_count,
                       float scale) {
    const int rows = static_cast<int>(row_count);
    constexpr int lane_count = 32;
    constexpr int lane_experts = experts / lane_count;
    const int lane = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const auto* row_bias = image_mask != nullptr && image_mask[row] != 0 ? image_bias : bias;
    const int pitch = rows * experts;
    float raw[lane_experts];
    float scores[lane_experts];
#pragma unroll
    for (int i = 0; i < lane_experts; ++i) {
        const int expert = (i * lane_count) + lane;
        const int index = (row * experts) + expert;
        float x = logits[index];
        if constexpr (Split) {
            const float x1 = logits[index + pitch];
            const float x2 = logits[index + (2 * pitch)];
            const float x3 = logits[index + (3 * pitch)];
            const float x4 = logits[index + (4 * pitch)];
            const float x5 = logits[index + (5 * pitch)];
            x = ((((x + x1) + x2) + x3) + x4) + x5;
            logits[index] = x;
        }
        float exponent{};
        asm("ex2.approx.f32 %0, %1;" : "=f"(exponent) : "f"(x * 1.4426950408889634F));
        const float softplus = x > 20.F ? x : logf(1.F + exponent);
        asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(raw[i]) : "f"(softplus));
        const float biased = raw[i] + row_bias[expert];
        scores[i] = isnan(biased) ? -1.0e30F : biased;
    }
    float chosen = 0.F;
#pragma unroll
    for (int slot = 0; slot < top_k; ++slot) {
        Candidate candidate{-CUDART_INF_F, experts};
#pragma unroll
        for (int i = 0; i < lane_experts; ++i) {
            candidate = better(candidate, {scores[i], (i * lane_count) + lane});
        }
        for (int distance = 16; distance != 0; distance /= 2) {
            const Candidate peer{
                __shfl_xor_sync(0xffffffff, candidate.score, distance),
                __shfl_xor_sync(0xffffffff, candidate.id, distance),
            };
            candidate = better(candidate, peer);
        }
        const int owner = candidate.id % lane_count;
        const int offset = candidate.id / lane_count;
        const float weight = candidate.id < experts ? raw[offset] : 0.F;
        const float routed = __shfl_sync(0xffffffff, weight, owner);
        if (lane == slot) {
            ids[(row * top_k) + slot] = candidate.id;
            chosen = routed;
        }
        if (lane == owner && candidate.id < experts) {
            scores[offset] = -CUDART_INF_F;
        }
    }
    float sum = chosen;
    for (int distance = 4; distance != 0; distance /= 2) {
        sum += __shfl_xor_sync(0xffffffff, sum, distance);
    }
    if (lane < top_k) {
        float normalization{};
        asm("div.full.f32 %0, %1, %2;"
            : "=f"(normalization)
            : "f"(scale), "f"(sum > 0.F ? sum : 1.F));
        weights[(row * top_k) + lane] = normalization * chosen;
    }
}
}

size_t scratch_bytes(int rows) {
    return size_t{experts} * rows * (rows <= 4 ? 1 : split_k) * sizeof(float);
}

cudaError_t launch(Projection projection, const float* bias, const float* image_bias,
                   const uint16_t* image_mask, float* scratch, int32_t* ids, float* weights,
                   int rows, float scale, cudaStream_t stream) {
    const auto* x = static_cast<const __nv_bfloat16*>(projection.activation);
    const auto* w = static_cast<const uint16_t*>(projection.weight);
    switch (rows) {
    case 1:
        project_dot<1><<<experts, 128, 0, stream>>>(x, w, scratch);
        break;
    case 2:
        project_dot<2><<<experts, 128, 0, stream>>>(x, w, scratch);
        break;
    case 3:
        project_dot<3><<<experts, 128, 0, stream>>>(x, w, scratch);
        break;
    case 4:
        project_dot<4><<<experts, 128, 0, stream>>>(x, w, scratch);
        break;
    default:
        project_split<<<dim3(experts / 16, split_k), 128, 0, stream>>>(x, w, scratch, rows);
    }
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        return status;
    }
    if (rows <= 4) {
        select<false><<<rows, 32, 0, stream>>>(scratch, bias, image_bias, image_mask, ids, weights,
                                               RowCount{rows}, scale);
    } else {
        select<true><<<rows, 32, 0, stream>>>(scratch, bias, image_bias, image_mask, ids, weights,
                                              RowCount{rows}, scale);
    }
    return cudaGetLastError();
}
}
