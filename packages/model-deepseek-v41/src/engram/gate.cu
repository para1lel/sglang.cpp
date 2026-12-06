#include "sglang/model_deepseek_v41/engram/kernels.h"

#include "sglang/model_deepseek_v41/checkpoint.h"

#include <cuda_runtime.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int warp_size = 32;
constexpr int block_threads = 256;
constexpr int warps_per_block = block_threads / warp_size;
constexpr int fragment_width = 8;
constexpr int fragment_pairs = fragment_width / 2;
constexpr int fragment_rows = 4;
constexpr int row_width = block_threads * fragment_width;
constexpr int projection_width = (hc_streams + 1) * hidden_width;
constexpr float gate_clamp = 1e-6F;
constexpr float inverse_sqrt_width = 0x1.c9f25cp-7F;
constexpr float log2_e = 0x1.715476p+0F;
static_assert(hidden_width == 5120);

struct Pair {
    unsigned long long bits;

    __device__ Pair operator+(Pair right) const {
        Pair result{};
        asm("add.f32x2 %0, %1, %2;" : "=l"(result.bits) : "l"(bits), "l"(right.bits));
        return result;
    }

    __device__ Pair operator*(Pair right) const {
        Pair result{};
        asm("mul.f32x2 %0, %1, %2;" : "=l"(result.bits) : "l"(bits), "l"(right.bits));
        return result;
    }
};

struct PairProduct {
    Pair left;
    Pair right;
};

struct Quotient {
    float numerator;
    float denominator;
};

struct GateSums {
    float hidden_squared;
    float key_squared;
    float dot;
};

struct GateWeights {
    const uint4* query;
    const uint4* key;
};

__device__ Pair to_float_pair(uint32_t bits) {
    return {((static_cast<unsigned long long>(bits) & 0xffff0000ULL) << 32) | (bits << 16)};
}

__device__ Pair fma_pair(PairProduct product, Pair addend) {
    Pair result{};
    asm("fma.rn.f32x2 %0, %1, %2, %3;"
        : "=l"(result.bits)
        : "l"(product.left.bits), "l"(product.right.bits), "l"(addend.bits));
    return result;
}

__device__ float sum_pair(Pair pair) {
    return __uint_as_float(static_cast<uint32_t>(pair.bits)) +
           __uint_as_float(static_cast<uint32_t>(pair.bits >> 32));
}

__device__ uint32_t to_bf16_pair(Pair pair) {
    uint32_t result{};
    const float lo = __uint_as_float(static_cast<uint32_t>(pair.bits));
    const float hi = __uint_as_float(static_cast<uint32_t>(pair.bits >> 32));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(hi), "f"(lo));
    return result;
}

__device__ void to_float_fragment(Pair (&out)[fragment_pairs], uint4 fragment) {
    out[0] = to_float_pair(fragment.x);
    out[1] = to_float_pair(fragment.y);
    out[2] = to_float_pair(fragment.z);
    out[3] = to_float_pair(fragment.w);
}

__device__ float register_sum(const Pair (&left)[fragment_rows][fragment_pairs],
                              const Pair (&right)[fragment_rows][fragment_pairs]) {
    Pair sums[fragment_rows];
#pragma unroll
    for (int row = 0; row < fragment_rows; ++row) {
        const Pair first = fma_pair({left[row][0], right[row][0]}, left[row][1] * right[row][1]);
        const Pair second = fma_pair({left[row][2], right[row][2]}, left[row][3] * right[row][3]);
        sums[row] = first + second;
    }
    return sum_pair((sums[0] + sums[1]) + (sums[2] + sums[3]));
}

__device__ GateSums warp_sum(GateSums sums, int step) {
#pragma unroll
    for (; step > 0; step /= 2) {
        sums.hidden_squared += __shfl_xor_sync(0xffffffff, sums.hidden_squared, step);
        sums.key_squared += __shfl_xor_sync(0xffffffff, sums.key_squared, step);
        sums.dot += __shfl_xor_sync(0xffffffff, sums.dot, step);
    }
    return sums;
}

__device__ float divide(Quotient quotient) {
    float result{};
    asm("div.full.f32 %0, %1, %2;"
        : "=f"(result)
        : "f"(quotient.numerator), "f"(quotient.denominator));
    return result;
}

__device__ float reciprocal_sqrt(float value) {
    float result{};
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
    return result;
}

__device__ float similarity_gate(GateSums sums) {
    const float hidden_mean = divide({sums.hidden_squared, hidden_width}) + rms_epsilon;
    const float key_mean = divide({sums.key_squared, hidden_width}) + rms_epsilon;
    const float scale =
        (reciprocal_sqrt(hidden_mean) * reciprocal_sqrt(key_mean)) * inverse_sqrt_width;
    const float score = scale * sums.dot;
    float root{};
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(fmaxf(fabsf(score), gate_clamp)));
    float exponent{};
    const float signed_root = score < 0.0F ? root : -root;
    asm("ex2.approx.f32 %0, %1;" : "=f"(exponent) : "f"(signed_root * log2_e));
    return divide({1.0F, 1.0F + exponent});
}

__global__ void gate(uint4* residual, const uint4* projection, GateWeights weights,
                     const uint16_t* image_mask) {
    const auto row = static_cast<size_t>(blockIdx.x / hc_streams);
    if (image_mask != nullptr && image_mask[row] != 0)
        return;
    const auto stream = static_cast<size_t>(blockIdx.x % hc_streams);
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % warp_size;
    const int warp = thread / warp_size;
    const auto weight_offset = stream * (hidden_width / fragment_width);
    auto* hidden = residual + (row * hc_streams * hidden_width / fragment_width) + weight_offset;
    const auto* projected = projection + (row * projection_width / fragment_width);
    const auto* key = projected + weight_offset;
    const auto* value = projected + (hc_streams * hidden_width / fragment_width);
    const auto* query_weight = weights.query + weight_offset;
    const auto* key_weight = weights.key + weight_offset;
    Pair x[fragment_rows][fragment_pairs];
    Pair k[fragment_rows][fragment_pairs];
    Pair query[fragment_rows][fragment_pairs];
#pragma unroll
    for (int i = 0; i < fragment_rows; ++i) {
        const int fragment = thread + (i * block_threads);
        const bool valid = (i * row_width) + (thread * fragment_width) < hidden_width;
        const uint4 zero{};
        to_float_fragment(x[i], valid ? hidden[fragment] : zero);
        to_float_fragment(k[i], valid ? key[fragment] : zero);
        to_float_fragment(query[i], valid ? query_weight[fragment] : zero);
        Pair gains[fragment_pairs];
        to_float_fragment(gains, valid ? key_weight[fragment] : zero);
#pragma unroll
        for (int pair = 0; pair < fragment_pairs; ++pair) {
            query[i][pair] = (x[i][pair] * query[i][pair]) * gains[pair];
        }
    }
    GateSums sums{register_sum(x, x), register_sum(k, k), register_sum(query, k)};
    sums = warp_sum(sums, warp_size / 2);
    __shared__ GateSums warp_sums[warps_per_block];
    __shared__ float gate_value;
    if (lane == 0) {
        warp_sums[warp] = sums;
    }
    __syncthreads();
    if (warp == 0) {
        sums = warp_sum(warp_sums[lane % warps_per_block], warps_per_block / 2);
        if (lane == 0) {
            gate_value = similarity_gate(sums);
        }
    }
    __syncthreads();
    const auto bits = static_cast<unsigned long long>(__float_as_uint(gate_value));
    const Pair gate_pair{(bits << 32) | bits};
#pragma unroll
    for (int i = 0; i < fragment_rows - 1; ++i) {
        const int fragment = thread + (i * block_threads);
        if ((i * row_width) + (thread * fragment_width) < hidden_width) {
            Pair v[fragment_pairs];
            to_float_fragment(v, value[fragment]);
            uint32_t out[fragment_pairs];
#pragma unroll
            for (int pair = 0; pair < fragment_pairs; ++pair) {
                out[pair] = to_bf16_pair(fma_pair({gate_pair, v[pair]}, x[i][pair]));
            }
            hidden[fragment] = make_uint4(out[0], out[1], out[2], out[3]);
        }
    }
}
}

cudaError_t engram_gate(void* residual, const void* projection, const Matrix& q_weight,
                        const Matrix& k_weight, const uint16_t* image_mask, int rows,
                        cudaStream_t stream) {
    const GateWeights weights{
        static_cast<const uint4*>(q_weight.data),
        static_cast<const uint4*>(k_weight.data),
    };
    gate<<<rows * hc_streams, block_threads, 0, stream>>>(
        static_cast<uint4*>(residual), static_cast<const uint4*>(projection), weights, image_mask);
    return cudaGetLastError();
}
}
