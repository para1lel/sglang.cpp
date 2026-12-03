#include "sglang/model_deepseek_v41/detail/vision/kernels.h"

#include "sglang/model_deepseek_v41/device.h"

#include <cute/arch/copy_sm100.hpp>
#include <math_constants.h>
#include <utility>

namespace sglang::deepseek_v41::vision {
namespace {

constexpr int tile_rows = 128;
constexpr int key_tile = 128;
constexpr int mma_depth = 16;
constexpr int qkv_width = 3 * model_width;
constexpr int tmem_columns = 256;
constexpr int warp_size = 32;
constexpr float scale_log2 = 0.125F * 1.4426950408889634F;
using Word = uint32_t;

struct alignas(128) Tile {
    Bf16 query[tile_rows][head_width];
    Bf16 kv[key_tile][head_width];
    uint64_t barrier;
    Word address;
};

__device__ Word smem(const void* pointer) {
    return static_cast<Word>(__cvta_generic_to_shared(pointer));
}

__device__ uint64_t descriptor(const Bf16* pointer, bool mn_major = false) {
    const uint64_t leading = mn_major ? 512 : 1;
    return (2ULL << 61) | (1ULL << 46) | (64ULL << 32) | (leading << 16) | (smem(pointer) >> 4);
}

__device__ void stage(const Bf16* input, Bf16* destination, int valid) {
    constexpr Word items = sizeof(uint4) / sizeof(Bf16);
    constexpr Word packets = head_width / items;
    for (Word i = threadIdx.x; i < tile_rows * packets; i += tile_rows) {
        const Word row = i / packets;
        const Word col = (i % packets) * items;
        const Word swizzled = col ^ ((row % 8U) * items);
        const size_t source = (static_cast<size_t>(row) * qkv_width) + col;
        const size_t target = (static_cast<size_t>(row) * head_width) + swizzled;
        const uint4 vector = row < static_cast<Word>(valid)
                                 ? *reinterpret_cast<const uint4*>(input + source)
                                 : uint4{};
        *reinterpret_cast<uint4*>(destination + target) = vector;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ void issue_score(Tile& tile) {
    constexpr Word instruction = (8U << 24) | (16U << 17) | (1U << 10) | (1U << 7) | (1U << 4);
    for (int col = 0; col < head_width; col += mma_depth) {
        asm volatile(
            "{ .reg .pred use_d; setp.ne.u32 use_d, %4, 0; "
            "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, use_d; }" ::"r"(tile.address),
            "l"(descriptor(&tile.query[0][col])), "l"(descriptor(&tile.kv[0][col])),
            "r"(instruction), "r"(col)
            : "memory");
    }
}

__device__ void issue_value(Tile& tile, bool accumulate) {
    constexpr Word instruction =
        (8U << 24) | (8U << 17) | (1U << 16) | (1U << 10) | (1U << 7) | (1U << 4);
    for (int row = 0; row < key_tile; row += mma_depth) {
        asm volatile("{ .reg .pred use_d; setp.ne.u32 use_d, %4, 0; "
                     "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, use_d; }" ::"r"(
                         tile.address + key_tile),
                     "r"(tile.address + (row / 2)), "l"(descriptor(&tile.kv[row][0], true)),
                     "r"(instruction), "r"(static_cast<Word>(accumulate || row != 0))
                     : "memory");
    }
}

__device__ void commit(Tile& tile) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(smem(&tile.barrier))
        : "memory");
}

__device__ void wait(Tile& tile, int phase) {
    asm volatile(
        "{ .reg .pred done; L_WAIT: "
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%0], %1; "
        "@!done bra.uni L_WAIT; } tcgen05.fence::after_thread_sync;" ::"r"(smem(&tile.barrier)),
        "r"(phase)
        : "memory");
}

template <class Load, size_t N, size_t... I>
__device__ void load(Word address, Word (&data)[N],
                     [[maybe_unused]] std::index_sequence<I...> indices) {
    Load::copy(address, data[I]...);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

template <size_t... I>
__device__ void store(Word address, const Word* data,
                      [[maybe_unused]] std::index_sequence<I...> indices) {
    cute::SM100::TMEM::STORE::SM100_TMEM_STORE_32dp32b64x::copy(data[I]..., address);
    asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ float exp2_approx(float value) {
    float result = 0.0F;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
    return result;
}

struct Mass {
    float max;
    float sum;
};

__device__ float probabilities(Word address, Mass& mass, int valid) {
    Word scores[key_tile];
    load<cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b128x>(
        address, scores, std::make_index_sequence<key_tile>{});
    float scaled[key_tile];
    float maximum = mass.max;
#pragma unroll
    for (int i = 0; i < key_tile; ++i) {
        scaled[i] = i < valid ? __uint_as_float(scores[i]) * scale_log2 : -1.0e8F;
        maximum = fmaxf(maximum, scaled[i]);
    }
    Word packed[key_tile / 2];
#pragma unroll
    for (int i = 0; i < key_tile; i += 2) {
        scaled[i] = exp2_approx(scaled[i] - maximum);
        scaled[i + 1] = exp2_approx(scaled[i + 1] - maximum);
        packed[i / 2] =
            static_cast<Word>(__bfloat16_as_ushort(__float2bfloat16(scaled[i]))) |
            (static_cast<Word>(__bfloat16_as_ushort(__float2bfloat16(scaled[i + 1]))) << 16);
    }
    const float correction = exp2_approx(mass.max - maximum);
#pragma unroll
    for (int stride = 2; stride < key_tile; stride *= 2) {
#pragma unroll
        for (int i = 0; i < key_tile; i += stride * 2) {
            scaled[i] += scaled[i + stride];
            scaled[i + 1] += scaled[i + stride + 1];
        }
    }
    mass = {maximum, fmaf(mass.sum, correction, scaled[0] + scaled[1])};
    store(address, packed, std::make_index_sequence<key_tile / 2>{});
    return correction;
}

__device__ float exp2_polynomial(float value) {
    constexpr float bias = 12582912.0F;
    const float bounded = fmaxf(value, -127.0F);
    const float rounded = __fadd_rd(bounded, bias);
    const float fraction = __fsub_rn(bounded, __fsub_rn(rounded, bias));
    const float quadratic =
        __fmaf_rn(0.077119089663028717041015625F, fraction, 0.227564394474029541015625F);
    const float linear = __fmaf_rn(quadratic, fraction, 0.695146143436431884765625F);
    const float polynomial = __fmaf_rn(linear, fraction, 1.0F);
    return __uint_as_float((__float_as_uint(rounded) << 23U) + __float_as_uint(polynomial));
}

__device__ float reverse_probabilities(Word address, Mass& mass, int valid, bool first) {
    Word scores[key_tile];
    load<cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b128x>(
        address, scores, std::make_index_sequence<key_tile>{});
    float probabilities[key_tile];
    float maximum = mass.max;
#pragma unroll
    for (int i = 0; i < key_tile; ++i) {
        probabilities[i] = i < valid ? __uint_as_float(scores[i]) : -CUDART_INF_F;
        maximum = fmaxf(maximum, probabilities[i]);
    }
    float correction = 0.0F;
    if (!first) {
        const float delta = __fmul_rn(__fsub_rn(mass.max, maximum), scale_log2);
        if (delta >= -8.0F) {
            maximum = mass.max;
            correction = 1.0F;
        } else {
            correction = exp2_approx(delta);
        }
    }
    const float bias = -__fmul_rn(maximum, scale_log2);
    Word packed[key_tile / 2];
#pragma unroll
    for (int i = 0; i < key_tile; ++i) {
        const float value = __fmaf_rn(probabilities[i], scale_log2, bias);
        const bool polynomial = i >= 32 && i < 96 && i % 16 >= 12;
        probabilities[i] = polynomial ? exp2_polynomial(value) : exp2_approx(value);
    }
#pragma unroll
    for (int i = 0; i < key_tile; i += 2) {
        packed[i / 2] =
            static_cast<Word>(__bfloat16_as_ushort(__float2bfloat16(probabilities[i]))) |
            (static_cast<Word>(__bfloat16_as_ushort(__float2bfloat16(probabilities[i + 1]))) << 16);
    }
    probabilities[0] = __fadd_rn(__fmul_rn(mass.sum, correction), probabilities[0]);
#pragma unroll
    for (int i = 8; i < key_tile; i += 8) {
#pragma unroll
        for (int lane = 0; lane < 8; ++lane)
            probabilities[lane] = __fadd_rn(probabilities[lane], probabilities[i + lane]);
    }
    const float even = __fadd_rn(__fadd_rn(probabilities[0], probabilities[2]),
                                 __fadd_rn(probabilities[4], probabilities[6]));
    const float odd = __fadd_rn(__fadd_rn(probabilities[1], probabilities[3]),
                                __fadd_rn(probabilities[5], probabilities[7]));
    mass = {maximum, __fadd_rn(even, odd)};
    store(address, packed, std::make_index_sequence<key_tile / 2>{});
    return correction;
}

template <bool Reverse>
__global__ __launch_bounds__(tile_rows, 2) void attention_kernel(const Bf16* qkv, Bf16* out,
                                                                 int rows) {
    __shared__ Tile tile;
    const int thread = static_cast<int>(threadIdx.x);
    const int query = static_cast<int>(blockIdx.x) * tile_rows;
    const auto head = static_cast<size_t>(blockIdx.y) * head_width;
    if (thread < warp_size) {
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1; "
            "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(smem(&tile.address)),
            "n"(tmem_columns)
            : "memory");
    }
    if (thread == 0)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem(&tile.barrier))
                     : "memory");
    stage(qkv + (static_cast<size_t>(query) * qkv_width) + head, &tile.query[0][0], rows - query);
    __syncthreads();
    const Word score_address = tile.address + ((static_cast<Word>(thread) / warp_size) << 21);
    const Word output_address = score_address + key_tile;
    Mass mass{-CUDART_INF_F, 0.0F};
    const int last_key = ((rows - 1) / key_tile) * key_tile;
    for (int block = 0; block < rows; block += key_tile) {
        const int key = Reverse ? last_key - block : block;
        const int valid = min(key_tile, rows - key);
        const Bf16* k = qkv + (static_cast<size_t>(key) * qkv_width) + model_width + head;
        stage(k, &tile.kv[0][0], valid);
        __syncthreads();
        if (thread == 0) {
            issue_score(tile);
            commit(tile);
        }
        wait(tile, 0);
        stage(k + model_width, &tile.kv[0][0], valid);
        const bool first = block == 0;
        const float correction = Reverse ? reverse_probabilities(score_address, mass, valid, first)
                                         : probabilities(score_address, mass, valid);
        if (!first && __any_sync(0xffffffffU, static_cast<int>(correction != 1.0F)) != 0) {
            Word values[head_width];
            load<cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b64x>(
                output_address, values, std::make_index_sequence<head_width>{});
#pragma unroll
            for (Word& value : values)
                value = __float_as_uint(__uint_as_float(value) * correction);
            store(output_address, values, std::make_index_sequence<head_width>{});
        }
        __syncthreads();
        if (thread == 0) {
            issue_value(tile, !first);
            commit(tile);
        }
        wait(tile, 1);
    }
    Word values[head_width];
    load<cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b64x>(
        output_address, values, std::make_index_sequence<head_width>{});
    if (query + thread < rows) {
        auto* result = out + (static_cast<size_t>(query + thread) * model_width) + head;
        float reciprocal = 0.0F;
        if constexpr (Reverse) {
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(reciprocal) : "f"(mass.sum));
        }
#pragma unroll
        for (int col = 0; col < head_width; ++col) {
            const float score = __uint_as_float(values[col]);
            float normalized = 0.0F;
            if constexpr (Reverse) {
                normalized = __fmul_rn(score, reciprocal);
            } else {
                asm("div.full.f32 %0, %1, %2;" : "=f"(normalized) : "f"(score), "f"(mass.sum));
            }
            result[col] = __float2bfloat16(normalized);
        }
    }
    __syncthreads();
    if (thread < warp_size) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tile.address),
                     "n"(tmem_columns)
                     : "memory");
    }
}
}

void attend(const Bf16* qkv, Bf16* out, int rows, cudaStream_t stream) {
    const dim3 grid((rows + tile_rows - 1) / tile_rows, heads);
    if (rows > 8 * key_tile) {
        attention_kernel<true><<<grid, tile_rows, 0, stream>>>(qkv, out, rows);
    } else {
        attention_kernel<false><<<grid, tile_rows, 0, stream>>>(qkv, out, rows);
    }
    check_cuda(cudaGetLastError(), "Attend DeepSeek vision patches");
}

}
