#include "sglang/text_attention.h"

#include "sglang/decoder_cuda.cuh"
#include "sglang/ops/verify_launch.h"
#include "sglang/text/quantization/quantize_warp.cuh"

#include <cuda_runtime.h>

namespace sglang {
namespace {

constexpr int warp_size = 32;
constexpr int rotary_dim = 64;
constexpr int rotary_half = rotary_dim / 2;
constexpr float rope_theta = 1.0e7F;
constexpr float norm_epsilon = 1.0e-6F;

static_assert(mxfp8_head_dim % warp_size == 0 && rotary_dim <= mxfp8_head_dim);

__device__ float gemma_norm(float value, float inverse_rms, __nv_bfloat16 weight) {
    return __bfloat162float(
        __float2bfloat16(value * inverse_rms * (1.0F + __bfloat162float(weight))));
}

struct RotaryIndex {
    std::size_t row;
    int channel;
};

__device__ int rotary_position(int first_position, RotaryIndex index) {
    return first_position + static_cast<int>(index.row);
}

__device__ int rotary_position(const int* first_position, RotaryIndex index) {
    return *first_position + static_cast<int>(index.row);
}

__device__ int rotary_position(const MropePosition* positions, RotaryIndex index) {
    const auto& position = positions[index.row];
    const int channel = index.channel;
    if (channel % 3 == 1) {
        return position.height;
    }
    if (channel % 3 == 2 && channel < 30) {
        return position.width;
    }
    return position.temporal;
}

struct GqaHead {
    const __nv_bfloat16* input;
    const __nv_bfloat16* norm;
    __nv_bfloat16* output;
};

struct GqaHeadIndex {
    std::size_t row;
    unsigned head;
};

template <typename Position>
__device__ __forceinline__ void gqa_preprocess_head(Position first_position, std::size_t row,
                                                    GqaHead tensors) {
    const auto channel = static_cast<int>(threadIdx.x);
    const auto* input = tensors.input;
    const auto* norm = tensors.norm;
    auto* output = tensors.output;
    __shared__ float warp_squares[mxfp8_head_dim / warp_size];
    const float value = __bfloat162float(input[channel]);
    float squares = value * value;
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        squares += __shfl_xor_sync(0xffffffffU, squares, offset);
    }
    if (channel % warp_size == 0) {
        warp_squares[channel / warp_size] = squares;
    }
    __syncthreads();
    float sum = 0.0F;
#pragma unroll
    for (float warp_square : warp_squares) {
        sum += warp_square;
    }
    const float inverse_rms = rsqrtf((sum / mxfp8_head_dim) + norm_epsilon);
    const float normalized = gemma_norm(value, inverse_rms, norm[channel]);
    if (channel < rotary_half) {
        const int other = channel + rotary_half;
        const float paired = gemma_norm(__bfloat162float(input[other]), inverse_rms, norm[other]);
        const float power = static_cast<float>(channel) / rotary_half;
        const float inverse_frequency = 1.0F / powf(rope_theta, power);
        const auto position = static_cast<float>(rotary_position(first_position, {row, channel}));
        float sine = 0.0F;
        float cosine = 0.0F;
        sincosf(position * inverse_frequency, &sine, &cosine);
        sine = __bfloat162float(__float2bfloat16(sine));
        cosine = __bfloat162float(__float2bfloat16(cosine));
        output[channel] = __float2bfloat16(fmaf(normalized, cosine, -paired * sine));
        output[other] = __float2bfloat16(fmaf(paired, cosine, normalized * sine));
    } else if (channel >= rotary_dim) {
        output[channel] = __float2bfloat16(normalized);
    }
}

struct GqaPreprocessTensors {
    GqaHead query;
    GqaHead key;
};

__device__ __forceinline__ GqaHead query_head(GqaHeadIndex index, int query_heads, GqaHead query) {
    const auto head = (index.row * static_cast<std::size_t>(query_heads)) + index.head;
    const auto offset = head * mxfp8_head_dim;
    return {query.input + (2 * offset), query.norm, query.output + offset};
}

template <bool IncludeQueries = true, typename Position>
__device__ __forceinline__ void preprocess_row_head(Position position, GqaHeadIndex index,
                                                    GqaGeometry geometry,
                                                    GqaPreprocessTensors tensors) {
    const auto query_heads = static_cast<unsigned>(geometry.query_heads);
    if constexpr (IncludeQueries) {
        if (index.head < query_heads) {
            gqa_preprocess_head(position, index.row,
                                query_head(index, geometry.query_heads, tensors.query));
            return;
        }
        index.head -= query_heads;
    }
    const auto head = (index.row * static_cast<std::size_t>(geometry.kv_heads)) + index.head;
    const auto offset = head * mxfp8_head_dim;
    gqa_preprocess_head(
        position, index.row,
        {tensors.key.input + offset, tensors.key.norm, tensors.key.output + offset});
}

template <typename Position, bool IncludeQueries = true>
__global__ void gqa_preprocess(Position first_position, int query_heads, int kv_heads,
                               const __nv_bfloat16* q_gate, const __nv_bfloat16* keys,
                               const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                               __nv_bfloat16* rope_queries, __nv_bfloat16* rope_keys) {
    const auto head_count = static_cast<unsigned>((IncludeQueries ? query_heads : 0) + kv_heads);
    preprocess_row_head<IncludeQueries>(
        first_position, {blockIdx.x / head_count, blockIdx.x % head_count}, {query_heads, kv_heads},
        {{q_gate, q_norm, rope_queries}, {keys, k_norm, rope_keys}});
}

template <typename Position>
__global__ void gqa_preprocess_queries(Position position, int query_heads,
                                       const __nv_bfloat16* q_gate, const __nv_bfloat16* norm,
                                       __nv_bfloat16* queries) {
    const auto heads = static_cast<unsigned>(query_heads);
    const auto tensors =
        query_head({blockIdx.x / heads, blockIdx.x % heads}, query_heads, {q_gate, norm, queries});
    gqa_preprocess_head(position, blockIdx.x / heads, tensors);
}

template <int Capacity, bool IncludeQueries = true>
__global__ void gqa_verify_preprocess_kernel(
    const __grid_constant__ decoder::GqaVerifyRows<decoder::GqaVerifyPreprocessRow, Capacity> batch,
    int query_heads, int kv_heads, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm) {
    const auto& row = batch.rows[blockIdx.x];
    preprocess_row_head<IncludeQueries>(
        row.position, {0, blockIdx.y}, {query_heads, kv_heads},
        {{row.q_gate, q_norm, row.rope_queries}, {row.keys, k_norm, row.rope_keys}});
}

__global__ void
live_preprocess(const __grid_constant__ decoder::GqaVerifyRows<decoder::GqaVerifyPreprocessRow,
                                                               decoder::sm100_verify_max_rows>
                    batch,
                const int* rotary, int query_heads, int kv_heads, const __nv_bfloat16* q_norm,
                const __nv_bfloat16* k_norm) {
    const auto& row = batch.rows[blockIdx.x];
    preprocess_row_head(
        rotary[blockIdx.x], {0, blockIdx.y}, {query_heads, kv_heads},
        {{row.q_gate, q_norm, row.rope_queries}, {row.keys, k_norm, row.rope_keys}});
}

struct GatedAttentionValue {
    __nv_bfloat16 gate;
    __nv_bfloat16 attention;
};

__device__ __forceinline__ __nv_bfloat16 gated_attention(GatedAttentionValue input) {
    const float value = __bfloat162float(input.attention);
    const float sigmoid = 1.0F / (1.0F + expf(-__bfloat162float(input.gate)));
    return __float2bfloat16(value * sigmoid);
}

struct GatedAttentionInputs {
    const __nv_bfloat16* q_gate;
    const __nv_bfloat16* attention;
};

__device__ __forceinline__ void gqa_postgate_head(std::size_t row_head, GatedAttentionInputs input,
                                                  __nv_bfloat16* output) {
    const auto channel = threadIdx.x;
    const auto gate = input.q_gate[(((row_head * 2) + 1) * mxfp8_head_dim) + channel];
    const std::size_t output_index = (row_head * mxfp8_head_dim) + channel;
    output[output_index] = gated_attention({gate, input.attention[output_index]});
}

__global__ void gqa_postgate(const __nv_bfloat16* q_gate, const __nv_bfloat16* attention,
                             __nv_bfloat16* output) {
    gqa_postgate_head(blockIdx.x, {q_gate, attention}, output);
}

struct GatedAttentionPairs {
    __nv_bfloat162 first;
    __nv_bfloat162 second;
};

__device__ __forceinline__ GatedAttentionPairs gqa_postgate_pairs(GatedAttentionInputs input,
                                                                  std::size_t offset) {
    const auto head = offset / mxfp8_head_dim;
    const auto* gates = reinterpret_cast<const __nv_bfloat162*>(input.q_gate + offset +
                                                                ((head + 1) * mxfp8_head_dim));
    const auto* inputs = reinterpret_cast<const __nv_bfloat162*>(input.attention + offset);
    const auto& gate_first = gates[0];
    const auto& gate_second = gates[1];
    const auto& first = inputs[0];
    const auto& second = inputs[1];
    return {
        {gated_attention({gate_first.x, first.x}), gated_attention({gate_first.y, first.y})},
        {gated_attention({gate_second.x, second.x}), gated_attention({gate_second.y, second.y})},
    };
}

__global__ void gqa_postgate_quantize(const __nv_bfloat16* q_gate, const __nv_bfloat16* attention,
                                      int q_width, TextFp8Activation output) {
    using namespace text_kernel;
    static_assert(text_fp8_group_size == warp_width * 4);
    static_assert(mxfp8_head_dim % text_fp8_group_size == 0);
    const int groups_per_row = q_width / text_fp8_group_size;
    const int group =
        (static_cast<int>(blockIdx.x) * block_warps) + (static_cast<int>(threadIdx.x) / warp_width);
    const int lane = static_cast<int>(threadIdx.x) % warp_width;
    const int offset = (group * text_fp8_group_size) + (lane * 4);
    const auto row = static_cast<std::size_t>(blockIdx.y);
    const auto width = static_cast<std::size_t>(q_width);
    const auto [first, second] =
        gqa_postgate_pairs({q_gate + (row * 2 * width), attention + (row * width)}, offset);
    output.values += row * q_width;
    output.scales += row * groups_per_row;
    quantize_warp_pairs({first, second}, {group, offset, lane}, output);
}

template <int Capacity>
__global__ void gqa_verify_postgate_kernel(
    const __grid_constant__ decoder::GqaVerifyRows<decoder::GqaVerifyGateRow, Capacity> batch) {
    const auto& row = batch.rows[blockIdx.x];
    gqa_postgate_head(blockIdx.y, {row.q_gate, row.attention}, row.attention);
}

cudaError_t text_gqa_preprocess_impl(int first_position, int token_count,
                                     const __nv_bfloat16* q_gate, const __nv_bfloat16* keys,
                                     const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                                     __nv_bfloat16* rope_queries, __nv_bfloat16* rope_keys,
                                     cudaStream_t stream, GqaGeometry geometry) {
    if (token_count == 0) {
        return cudaSuccess;
    }
    if (token_count < 0 || token_count > text_attention_max_tokens || first_position < 0 ||
        first_position > text_attention_max_tokens - token_count || q_gate == nullptr ||
        keys == nullptr || q_norm == nullptr || k_norm == nullptr || rope_queries == nullptr ||
        rope_keys == nullptr || !gqa_geometry_valid(geometry)) {
        return cudaErrorInvalidValue;
    }
    const int blocks = token_count * (geometry.query_heads + geometry.kv_heads);
    void* arguments[] = {
        &first_position,
        &geometry.query_heads,
        &geometry.kv_heads,
        static_cast<void*>(&q_gate),
        static_cast<void*>(&keys),
        static_cast<void*>(&q_norm),
        static_cast<void*>(&k_norm),
        static_cast<void*>(&rope_queries),
        static_cast<void*>(&rope_keys),
    };
    return cudaLaunchKernel(gqa_preprocess<int>, dim3(blocks), dim3(mxfp8_head_dim), arguments, 0,
                            stream);
}

cudaError_t text_gqa_preprocess_keys_impl(int first_position, int token_count,
                                          const __nv_bfloat16* keys, const __nv_bfloat16* k_norm,
                                          __nv_bfloat16* rope_keys, cudaStream_t stream,
                                          GqaGeometry geometry) {
    if (token_count <= 0 || token_count > text_attention_max_tokens || first_position < 0 ||
        first_position > text_attention_max_tokens - token_count || keys == nullptr ||
        k_norm == nullptr || rope_keys == nullptr || !gqa_geometry_valid(geometry)) {
        return cudaErrorInvalidValue;
    }
    int query_heads = 0;
    const __nv_bfloat16* unused_input = nullptr;
    __nv_bfloat16* unused_output = nullptr;
    void* args[] = {
        &first_position,
        &query_heads,
        &geometry.kv_heads,
        static_cast<void*>(&unused_input),
        static_cast<void*>(&keys),
        static_cast<void*>(&unused_input),
        static_cast<void*>(&k_norm),
        static_cast<void*>(&unused_output),
        static_cast<void*>(&rope_keys),
    };
    return cudaLaunchKernel(gqa_preprocess<int, false>, token_count * geometry.kv_heads,
                            mxfp8_head_dim, args, 0, stream);
}

cudaError_t text_gqa_postgate_impl(int token_count, const __nv_bfloat16* q_gate,
                                   const __nv_bfloat16* attention, __nv_bfloat16* output,
                                   cudaStream_t stream, GqaGeometry geometry) {
    if (token_count == 0) {
        return cudaSuccess;
    }
    if (token_count < 0 || token_count > text_attention_max_tokens || q_gate == nullptr ||
        attention == nullptr || output == nullptr || !gqa_geometry_valid(geometry)) {
        return cudaErrorInvalidValue;
    }
    void* arguments[] = {
        static_cast<void*>(&q_gate),
        static_cast<void*>(&attention),
        static_cast<void*>(&output),
    };
    return cudaLaunchKernel(gqa_postgate, dim3(token_count * geometry.query_heads),
                            dim3(mxfp8_head_dim), arguments, 0, stream);
}

}

cudaError_t text_gqa_preprocess(int first_position, int token_count, const __nv_bfloat16* q_gate,
                                const __nv_bfloat16* keys, const __nv_bfloat16* q_norm,
                                const __nv_bfloat16* k_norm, __nv_bfloat16* rope_queries,
                                __nv_bfloat16* rope_keys, cudaStream_t stream) {
    return text_gqa_preprocess_impl(first_position, token_count, q_gate, keys, q_norm, k_norm,
                                    rope_queries, rope_keys, stream, gqa_full_geometry);
}

cudaError_t text_gqa_preprocess(int first_position, int token_count, const __nv_bfloat16* q_gate,
                                const __nv_bfloat16* keys, const __nv_bfloat16* q_norm,
                                const __nv_bfloat16* k_norm, __nv_bfloat16* rope_queries,
                                __nv_bfloat16* rope_keys, cudaStream_t stream,
                                GqaGeometry geometry) {
    return text_gqa_preprocess_impl(first_position, token_count, q_gate, keys, q_norm, k_norm,
                                    rope_queries, rope_keys, stream, geometry);
}

cudaError_t text_gqa_preprocess_keys(int first_position, int token_count, const __nv_bfloat16* keys,
                                     const __nv_bfloat16* k_norm, __nv_bfloat16* rope_keys,
                                     cudaStream_t stream) {
    return text_gqa_preprocess_keys_impl(first_position, token_count, keys, k_norm, rope_keys,
                                         stream, gqa_full_geometry);
}

cudaError_t text_gqa_preprocess_keys(int first_position, int token_count, const __nv_bfloat16* keys,
                                     const __nv_bfloat16* k_norm, __nv_bfloat16* rope_keys,
                                     cudaStream_t stream, GqaGeometry geometry) {
    return text_gqa_preprocess_keys_impl(first_position, token_count, keys, k_norm, rope_keys,
                                         stream, geometry);
}

cudaError_t text_gqa_postgate(int token_count, const __nv_bfloat16* q_gate,
                              const __nv_bfloat16* attention, __nv_bfloat16* output,
                              cudaStream_t stream) {
    return text_gqa_postgate_impl(token_count, q_gate, attention, output, stream,
                                  gqa_full_geometry);
}

cudaError_t text_gqa_postgate(int token_count, const __nv_bfloat16* q_gate,
                              const __nv_bfloat16* attention, __nv_bfloat16* output,
                              cudaStream_t stream, GqaGeometry geometry) {
    return text_gqa_postgate_impl(token_count, q_gate, attention, output, stream, geometry);
}

namespace {

cudaError_t decode_gqa_preprocess_impl(const int* position, const __nv_bfloat16* q_gate,
                                       const __nv_bfloat16* keys, const __nv_bfloat16* q_norm,
                                       const __nv_bfloat16* k_norm, __nv_bfloat16* rope_queries,
                                       __nv_bfloat16* rope_keys, cudaStream_t stream,
                                       GqaGeometry geometry) {
    if (!gqa_geometry_valid(geometry)) {
        return cudaErrorInvalidValue;
    }
    const int blocks = geometry.query_heads + geometry.kv_heads;
    void* arguments[] = {
        static_cast<void*>(&position),
        &geometry.query_heads,
        &geometry.kv_heads,
        static_cast<void*>(&q_gate),
        static_cast<void*>(&keys),
        static_cast<void*>(&q_norm),
        static_cast<void*>(&k_norm),
        static_cast<void*>(&rope_queries),
        static_cast<void*>(&rope_keys),
    };
    return cudaLaunchKernel(gqa_preprocess<const int*>, dim3(blocks), dim3(mxfp8_head_dim),
                            arguments, 0, stream);
}

cudaError_t mrope_gqa_preprocess_impl(const MropePosition* positions, int rows,
                                      const __nv_bfloat16* q_gate, const __nv_bfloat16* keys,
                                      const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                                      __nv_bfloat16* rope_queries, __nv_bfloat16* rope_keys,
                                      cudaStream_t stream, GqaGeometry geometry) {
    if (rows <= 0 || rows > text_attention_max_tokens || positions == nullptr ||
        q_gate == nullptr || keys == nullptr || q_norm == nullptr || k_norm == nullptr ||
        rope_queries == nullptr || rope_keys == nullptr || !gqa_geometry_valid(geometry)) {
        return cudaErrorInvalidValue;
    }
    const int blocks = rows * (geometry.query_heads + geometry.kv_heads);
    void* arguments[] = {
        static_cast<void*>(&positions),
        &geometry.query_heads,
        &geometry.kv_heads,
        static_cast<void*>(&q_gate),
        static_cast<void*>(&keys),
        static_cast<void*>(&q_norm),
        static_cast<void*>(&k_norm),
        static_cast<void*>(&rope_queries),
        static_cast<void*>(&rope_keys),
    };
    return cudaLaunchKernel(gqa_preprocess<const MropePosition*>, blocks, mxfp8_head_dim, arguments,
                            0, stream);
}

cudaError_t prefill_gqa_queries_impl(int position, const MropePosition* positions, int rows,
                                     const __nv_bfloat16* q_gate, const __nv_bfloat16* norm,
                                     __nv_bfloat16* queries, cudaStream_t stream,
                                     GqaGeometry geometry) {
    if (rows <= 0 || rows > text_attention_max_tokens || q_gate == nullptr || norm == nullptr ||
        queries == nullptr ||
        (positions == nullptr && (position < 0 || position > text_attention_max_tokens - rows)) ||
        !gqa_geometry_valid(geometry)) {
        return cudaErrorInvalidValue;
    }
    const auto launch = [&](auto first) {
        void* args[] = {
            static_cast<void*>(&first), &geometry.query_heads,        static_cast<void*>(&q_gate),
            static_cast<void*>(&norm),  static_cast<void*>(&queries),
        };
        return cudaLaunchKernel(gqa_preprocess_queries<decltype(first)>,
                                rows * geometry.query_heads, mxfp8_head_dim, args, 0, stream);
    };
    return positions != nullptr ? launch(positions) : launch(position);
}

cudaError_t mrope_gqa_preprocess_keys_impl(const MropePosition* positions, int rows,
                                           const __nv_bfloat16* keys, const __nv_bfloat16* k_norm,
                                           __nv_bfloat16* rope_keys, cudaStream_t stream,
                                           GqaGeometry geometry) {
    if (rows <= 0 || rows > text_attention_max_tokens || positions == nullptr || keys == nullptr ||
        k_norm == nullptr || rope_keys == nullptr || !gqa_geometry_valid(geometry)) {
        return cudaErrorInvalidValue;
    }
    int query_heads = 0;
    const __nv_bfloat16* unused_input = nullptr;
    __nv_bfloat16* unused_output = nullptr;
    void* arguments[] = {
        static_cast<void*>(&positions),
        &query_heads,
        &geometry.kv_heads,
        static_cast<void*>(&unused_input),
        static_cast<void*>(&keys),
        static_cast<void*>(&unused_input),
        static_cast<void*>(&k_norm),
        static_cast<void*>(&unused_output),
        static_cast<void*>(&rope_keys),
    };
    return cudaLaunchKernel(gqa_preprocess<const MropePosition*, false>, rows * geometry.kv_heads,
                            mxfp8_head_dim, arguments, 0, stream);
}

std::optional<cudaError_t>
try_prefill_gqa_postgate_quantize_impl(int rows, const __nv_bfloat16* q_gate,
                                       const __nv_bfloat16* attention, TextFp8Activation activation,
                                       cudaStream_t stream, GqaGeometry geometry) {
    using namespace text_kernel;
    if (!gqa_geometry_valid(geometry)) {
        return cudaErrorInvalidValue;
    }
    int q_width = geometry.query_heads * mxfp8_head_dim;
    const int blocks = q_width / (text_fp8_group_size * block_warps);
    if (rows != 4096 || q_width % (text_fp8_group_size * block_warps) != 0 || q_gate == nullptr ||
        attention == nullptr || activation.values == nullptr || activation.scales == nullptr ||
        !aligned(q_gate, alignof(__nv_bfloat162)) || !aligned(attention, alignof(__nv_bfloat162)) ||
        !aligned(activation.values, alignof(__nv_fp8x4_storage_t)) ||
        !aligned(activation.scales, alignof(float))) {
        return std::nullopt;
    }
    const auto pending = cudaGetLastError();
    if (pending != cudaSuccess)
        return pending;
    void* args[] = {
        static_cast<void*>(&q_gate),
        static_cast<void*>(&attention),
        &q_width,
        &activation,
    };
    const auto status =
        cudaLaunchKernel(gqa_postgate_quantize, dim3(blocks, rows), block_threads, args, 0, stream);
    const auto recorded = cudaGetLastError();
    return status == cudaSuccess ? recorded : status;
}

}

cudaError_t decoder::decode_gqa_preprocess(const int* position, const __nv_bfloat16* q_gate,
                                           const __nv_bfloat16* keys, const __nv_bfloat16* q_norm,
                                           const __nv_bfloat16* k_norm, __nv_bfloat16* rope_queries,
                                           __nv_bfloat16* rope_keys, cudaStream_t stream) {
    return decode_gqa_preprocess_impl(position, q_gate, keys, q_norm, k_norm, rope_queries,
                                      rope_keys, stream, gqa_full_geometry);
}

cudaError_t decoder::decode_gqa_preprocess(const int* position, const __nv_bfloat16* q_gate,
                                           const __nv_bfloat16* keys, const __nv_bfloat16* q_norm,
                                           const __nv_bfloat16* k_norm, __nv_bfloat16* rope_queries,
                                           __nv_bfloat16* rope_keys, cudaStream_t stream,
                                           GqaGeometry geometry) {
    return decode_gqa_preprocess_impl(position, q_gate, keys, q_norm, k_norm, rope_queries,
                                      rope_keys, stream, geometry);
}

cudaError_t decoder::mrope_gqa_preprocess(const MropePosition* positions, int rows,
                                          const __nv_bfloat16* q_gate, const __nv_bfloat16* keys,
                                          const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                                          __nv_bfloat16* rope_queries, __nv_bfloat16* rope_keys,
                                          cudaStream_t stream) {
    return mrope_gqa_preprocess_impl(positions, rows, q_gate, keys, q_norm, k_norm, rope_queries,
                                     rope_keys, stream, gqa_full_geometry);
}

cudaError_t decoder::mrope_gqa_preprocess(const MropePosition* positions, int rows,
                                          const __nv_bfloat16* q_gate, const __nv_bfloat16* keys,
                                          const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                                          __nv_bfloat16* rope_queries, __nv_bfloat16* rope_keys,
                                          cudaStream_t stream, GqaGeometry geometry) {
    return mrope_gqa_preprocess_impl(positions, rows, q_gate, keys, q_norm, k_norm, rope_queries,
                                     rope_keys, stream, geometry);
}

cudaError_t decoder::prefill_gqa_queries(int position, const MropePosition* positions, int rows,
                                         const __nv_bfloat16* q_gate, const __nv_bfloat16* norm,
                                         __nv_bfloat16* queries, cudaStream_t stream) {
    return prefill_gqa_queries_impl(position, positions, rows, q_gate, norm, queries, stream,
                                    gqa_full_geometry);
}

cudaError_t decoder::prefill_gqa_queries(int position, const MropePosition* positions, int rows,
                                         const __nv_bfloat16* q_gate, const __nv_bfloat16* norm,
                                         __nv_bfloat16* queries, cudaStream_t stream,
                                         GqaGeometry geometry) {
    return prefill_gqa_queries_impl(position, positions, rows, q_gate, norm, queries, stream,
                                    geometry);
}

cudaError_t decoder::mrope_gqa_preprocess_keys(const MropePosition* positions, int rows,
                                               const __nv_bfloat16* keys,
                                               const __nv_bfloat16* k_norm,
                                               __nv_bfloat16* rope_keys, cudaStream_t stream) {
    return mrope_gqa_preprocess_keys_impl(positions, rows, keys, k_norm, rope_keys, stream,
                                          gqa_full_geometry);
}

cudaError_t decoder::mrope_gqa_preprocess_keys(const MropePosition* positions, int rows,
                                               const __nv_bfloat16* keys,
                                               const __nv_bfloat16* k_norm,
                                               __nv_bfloat16* rope_keys, cudaStream_t stream,
                                               GqaGeometry geometry) {
    return mrope_gqa_preprocess_keys_impl(positions, rows, keys, k_norm, rope_keys, stream,
                                          geometry);
}

std::optional<cudaError_t>
decoder::try_prefill_gqa_postgate_quantize(int rows, const __nv_bfloat16* q_gate,
                                           const __nv_bfloat16* attention,
                                           TextFp8Activation activation, cudaStream_t stream) {
    return try_prefill_gqa_postgate_quantize_impl(rows, q_gate, attention, activation, stream,
                                                  gqa_full_geometry);
}

std::optional<cudaError_t> decoder::try_prefill_gqa_postgate_quantize(
    int rows, const __nv_bfloat16* q_gate, const __nv_bfloat16* attention,
    TextFp8Activation activation, cudaStream_t stream, GqaGeometry geometry) {
    return try_prefill_gqa_postgate_quantize_impl(rows, q_gate, attention, activation, stream,
                                                  geometry);
}

namespace decoder {
namespace {

template <int Capacity>
cudaError_t launch_verify_preprocess(const GqaVerifyRows<GqaVerifyPreprocessRow, Capacity>& batch,
                                     int count, const Bf16* q_norm, const Bf16* k_norm,
                                     cudaStream_t stream, GqaGeometry geometry) {
    if (count <= 0 || count > Capacity || q_norm == nullptr || k_norm == nullptr ||
        !gqa_geometry_valid(geometry)) {
        return cudaErrorInvalidValue;
    }
    for (int index = 0; index < count; ++index) {
        const auto& row = batch.rows[index];
        if (row.position < 0 || row.position >= text_attention_max_tokens ||
            row.q_gate == nullptr || row.keys == nullptr || row.rope_queries == nullptr ||
            row.rope_keys == nullptr) {
            return cudaErrorInvalidValue;
        }
    }
    auto launch_batch = batch;
    void* arguments[] = {
        &launch_batch,
        &geometry.query_heads,
        &geometry.kv_heads,
        static_cast<void*>(&q_norm),
        static_cast<void*>(&k_norm),
    };
    return cudaLaunchKernel(gqa_verify_preprocess_kernel<Capacity>,
                            dim3(count, geometry.query_heads + geometry.kv_heads), mxfp8_head_dim,
                            arguments, 0, stream);
}

}

cudaError_t gqa_verify_preprocess(const SglangOpsSm100GqaVerifyPreprocessEagerV1& batch, int count,
                                  const Bf16* q_norm, const Bf16* k_norm, cudaStream_t stream,
                                  GqaGeometry geometry) {
    return launch_verify_preprocess<target_split_eager_max_rows>(batch, count, q_norm, k_norm,
                                                                 stream, geometry);
}

cudaError_t gqa_verify_preprocess(const SglangOpsSm100GqaVerifyPreprocessGraphV1& batch, int count,
                                  const Bf16* q_norm, const Bf16* k_norm, cudaStream_t stream,
                                  GqaGeometry geometry) {
    return launch_verify_preprocess<sm100_verify_max_rows>(batch, count, q_norm, k_norm, stream,
                                                           geometry);
}

cudaError_t gqa_verify_preprocess_bound(
    const GqaVerifyRows<GqaVerifyPreprocessRow, sm100_verify_max_rows>& batch, int rows,
    const int* rotary, GqaGeometry geometry, const Bf16* q_norm, const Bf16* k_norm,
    cudaStream_t stream) {
    live_preprocess<<<dim3(rows, geometry.query_heads + geometry.kv_heads), mxfp8_head_dim, 0,
                      stream>>>(batch, rotary, geometry.query_heads, geometry.kv_heads, q_norm,
                                k_norm);
    return cudaPeekAtLastError();
}

cudaError_t draft_verify_preprocess_keys(const GqaVerifyRows<GqaVerifyPreprocessRow>& batch,
                                         int count, const Bf16* k_norm, cudaStream_t stream,
                                         GqaGeometry geometry) {
    if (count <= 0 || count > target_split_eager_max_rows || k_norm == nullptr ||
        !gqa_geometry_valid(geometry)) {
        return cudaErrorInvalidValue;
    }
    for (int index = 0; index < count; ++index) {
        const auto& row = batch.rows[index];
        if (row.position < 0 || row.position >= text_attention_max_tokens || row.keys == nullptr ||
            row.rope_keys == nullptr) {
            return cudaErrorInvalidValue;
        }
    }
    int query_heads = 0;
    const __nv_bfloat16* q_norm = nullptr;
    auto launch_batch = batch;
    void* args[] = {
        &launch_batch,
        &query_heads,
        &geometry.kv_heads,
        static_cast<void*>(&q_norm),
        static_cast<void*>(&k_norm),
    };
    return cudaLaunchKernel(gqa_verify_preprocess_kernel<target_split_eager_max_rows, false>,
                            dim3(count, geometry.kv_heads), mxfp8_head_dim, args, 0, stream);
}

namespace {

template <int Capacity>
cudaError_t launch_verify_postgate(const GqaVerifyRows<GqaVerifyGateRow, Capacity>& batch,
                                   int count, cudaStream_t stream, GqaGeometry geometry) {
    if (count <= 0 || count > Capacity || !gqa_geometry_valid(geometry)) {
        return cudaErrorInvalidValue;
    }
    for (int index = 0; index < count; ++index) {
        const auto& row = batch.rows[index];
        if (row.q_gate == nullptr || row.attention == nullptr) {
            return cudaErrorInvalidValue;
        }
    }
    auto launch_batch = batch;
    void* arguments[] = {&launch_batch};
    return cudaLaunchKernel(gqa_verify_postgate_kernel<Capacity>, dim3(count, geometry.query_heads),
                            mxfp8_head_dim, arguments, 0, stream);
}

}

cudaError_t gqa_verify_postgate(const SglangOpsSm100GqaVerifyGateEagerV1& batch, int count,
                                cudaStream_t stream, GqaGeometry geometry) {
    return launch_verify_postgate<target_split_eager_max_rows>(batch, count, stream, geometry);
}

cudaError_t gqa_verify_postgate(const SglangOpsSm100GqaVerifyGateGraphV1& batch, int count,
                                cudaStream_t stream, GqaGeometry geometry) {
    return launch_verify_postgate<sm100_verify_max_rows>(batch, count, stream, geometry);
}

}

}
