#include "sglang/decoder_cuda.cuh"
#include "sglang/text/gdn/gdn_chunk.cuh"
#include "sglang/text/gdn_local.h"
#include "sglang/text/text_cuda_primitives.cuh"
#include "sglang/text/gdn/gdn_prefill_kernels.cuh"

#include <algorithm>
#include <cstddef>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace sglang {
namespace {

using namespace gdn_prefill;

static_assert(sizeof(TextGdnMode) == 4);
static_assert(sizeof(TextGdnWeights) == 32 && alignof(TextGdnWeights) == 8);
static_assert(sizeof(TextGdnState) == 16 && alignof(TextGdnState) == 8);
static_assert(sizeof(TextGdnPrefillCheckpoint) == 24 &&
              offsetof(TextGdnPrefillCheckpoint, state) == 8);
static_assert(sizeof(TextGdnPrefillCheckpoints) == 16 &&
              offsetof(TextGdnPrefillCheckpoints, size) == 8);
static_assert(std::is_trivially_copyable_v<TextGdnWeights>);
static_assert(std::is_trivially_copyable_v<TextGdnState>);
static_assert(sizeof(decoder::GdnPrefillSegment) == 120 &&
              alignof(decoder::GdnPrefillSegment) == 8);
static_assert(offsetof(decoder::GdnPrefillSegment, state) == 40 &&
              offsetof(decoder::GdnPrefillSegment, output) == 72 &&
              offsetof(decoder::GdnPrefillSegment, checkpoints) == 104);
static_assert(std::is_trivially_copyable_v<decoder::GdnPrefillSegment>);

struct GdnFinish {
    const __nv_bfloat16* qkv;
    const __nv_bfloat16* z;
    const __nv_bfloat16* norm;
    const __nv_bfloat16* observable;
    __nv_bfloat16* history;
    __nv_bfloat16* output;
};

template <typename S> __global__ void gdn_finish(int token_count, GdnFinish finish) {
    const int norm_blocks = token_count * S::value_heads;
    const int channel = static_cast<int>(threadIdx.x);
    const int block = static_cast<int>(blockIdx.x);
    if (block >= norm_blocks) {
        const int feature = ((block - norm_blocks) * text_gdn_head_dim) + channel;
        finish_history<S>(token_count, {finish.qkv, finish.history}, finish.history, feature);
        return;
    }

    __shared__ float warp_squares[text_gdn_head_dim / warp_size];
    const std::size_t index = (static_cast<std::size_t>(block) * text_gdn_head_dim) + channel;
    const float value = __bfloat162float(finish.observable[index]);
    const float partial = warp_sum(value * value);
    if (channel % warp_size == 0) {
        warp_squares[channel / warp_size] = partial;
    }
    __syncthreads();
    float squares = 0.0F;
#pragma unroll
    for (const float warp_square : warp_squares) {
        squares += warp_square;
    }
    const float inverse_rms = rsqrtf((squares / text_gdn_head_dim) + norm_epsilon);
    finish.output[index] =
        finish_value({value, inverse_rms}, {finish.norm[channel], finish.z[index]});
}

constexpr int finish_heads_per_block = 4;
constexpr int finish_threads = finish_heads_per_block * warp_size;

template <typename S> __host__ __device__ constexpr int quantized_finish_blocks(int rows) {
    return rows * (S::value_heads / finish_heads_per_block) + S::qkv_width / finish_threads;
}

struct GdnQuantizedInput {
    const __nv_bfloat16* qkv;
    const __nv_bfloat16* z;
    const __nv_bfloat16* norm;
    const __nv_bfloat16* observable;
};

template <typename S>
__device__ __forceinline__ void gdn_write_quantized(int rows, GdnQuantizedInput input,
                                                    TextGdnState state, TextFp8Activation output) {
    const auto [qkv, z, norm, observable] = input;
    static_assert(text_gdn_head_dim == text_fp8_group_size);
    static_assert(S::value_heads % finish_heads_per_block == 0);
    constexpr int parts = text_gdn_head_dim / warp_size;
    const int norm_blocks = rows * (S::value_heads / finish_heads_per_block);
    const int block = static_cast<int>(blockIdx.x);
    const int thread = static_cast<int>(threadIdx.x);
    if (block >= norm_blocks) {
        const int feature = ((block - norm_blocks) * finish_threads) + thread;
        finish_history<S>(rows, {qkv, state.history}, state.history, feature);
        return;
    }

    const int lane = thread % warp_size;
    const int group = (block * finish_heads_per_block) + (thread / warp_size);
    const auto offset = (static_cast<std::size_t>(group) * text_gdn_head_dim) + lane;
    float values[parts];
    const float inverse_rms = finish_rms(observable + offset, values);
    float maximum = 0.0F;
#pragma unroll
    for (int part = 0; part < parts; ++part) {
        const int channel = lane + (part * warp_size);
        const auto value =
            finish_value({values[part], inverse_rms},
                         {norm[channel], z[offset + (static_cast<std::size_t>(part) * warp_size)]});
        values[part] = __bfloat162float(value);
        maximum = fmaxf(maximum, fabsf(values[part]));
    }
    const float amax = text_kernel::warp_max(maximum);
    float reciprocal = 0.0F;
    if (lane == 0) {
        const float scale =
            __fdiv_rn(fmaxf(text_kernel::quant_epsilon, amax), text_kernel::fp8_max);
        output.scales[group] = scale;
        reciprocal = __fdiv_rn(1.0F, scale);
    }
    reciprocal = __shfl_sync(text_kernel::warp_mask, reciprocal, 0);
#pragma unroll
    for (int part = 0; part < parts; ++part) {
        output.values[offset + (static_cast<std::size_t>(part) * warp_size)] =
            __nv_cvt_float_to_fp8(values[part] * reciprocal, __NV_SATFINITE, __NV_E4M3);
    }
}

template <typename S>
__global__ void gdn_finish_quantized(int rows, const __nv_bfloat16* qkv, const __nv_bfloat16* z,
                                     const __nv_bfloat16* norm, const __nv_bfloat16* observable,
                                     TextGdnState state, TextFp8Activation output) {
    gdn_write_quantized<S>(rows, {qkv, z, norm, observable}, state, output);
}

template <typename S>
__global__ void gdn_finish_segments(const __grid_constant__ gdn_prefill::Segments segments,
                                    const __nv_bfloat16* norm) {
    const auto& segment = segments.values[blockIdx.z];
    if (static_cast<int>(blockIdx.x) < quantized_finish_blocks<S>(segment.rows)) {
        const auto* observable =
            segment.workspace + static_cast<std::size_t>(segment.rows) * S::qkv_width;
        gdn_write_quantized<S>(segment.rows, {segment.qkv, segment.z, norm, observable},
                               segment.state, segment.output);
    }
}

template <typename S> cudaError_t finish_gdn(int rows, GdnFinish finish, cudaStream_t stream) {
    const int blocks = rows * S::value_heads + S::qkv_width / text_gdn_head_dim;
    void* args[] = {&rows, &finish};
    return cudaLaunchKernel(gdn_finish<S>, dim3(blocks), dim3(text_gdn_head_dim), args, 0, stream);
}

template <typename S> std::size_t workspace_bytes(int rows) {
    if constexpr (std::is_same_v<S, GdnFull>) {
        return text_gdn_workspace_bytes(rows);
    } else {
        return text_gdn_local_workspace_bytes(rows);
    }
}

template <bool Grouped>
using PrefillStatus = std::conditional_t<Grouped, std::optional<cudaError_t>, cudaError_t>;

template <typename S, bool Grouped>
PrefillStatus<Grouped>
submit_prefill(gdn_prefill::Segments& segments, gdn_chunk::Segments& chunk, SegmentExtent extent,
               const gdn_chunk::Launch& kernels, SegmentCheckpoints* points, TextGdnWeights weights,
               TextGdnMode mode, __nv_bfloat16* bf16, bool prepared, cudaStream_t stream) {
    auto& first = segments.values[0];
    auto status = launch_prepare<S>(segments, extent, weights, prepared, stream);
    if (status != cudaSuccess) {
        return status;
    }
    if (!prepared && points) {
        status = launch_history<S>(segments, extent.count, *points, stream);
        if (status != cudaSuccess) {
            return status;
        }
    }
    auto* capture = points ? &points->values[0] : nullptr;
    auto& observable = chunk.values[0].observable;
    status = kernels.recurrent ? gdn_chunk::launch<S>(chunk, extent, kernels, stream, points)
                               : launch_recur<S>(first, mode, weights, observable, stream, capture);
    if (status != cudaSuccess) {
        return status;
    }
    if (prepared && points) {
        status = launch_history<S>(segments, extent.count, *points, stream);
        if (status != cudaSuccess) {
            return status;
        }
    }
    if (bf16) {
        GdnFinish finish{first.qkv, first.z, weights.norm, observable, first.state.history, bf16};
        return finish_gdn<S>(first.rows, finish, stream);
    }
    const auto blocks = dim3(quantized_finish_blocks<S>(extent.max_rows), 1, extent.count);
    auto* norm = static_cast<void*>(&weights.norm);
    if constexpr (Grouped) {
        void* args[] = {&segments, norm};
        return cudaLaunchKernel(gdn_finish_segments<S>, blocks, dim3(finish_threads), args, 0,
                                stream);
    } else {
        void* args[] = {
            &first.rows,   static_cast<void*>(&first.qkv),  static_cast<void*>(&first.z),
            norm,          static_cast<void*>(&observable), &first.state,
            &first.output,
        };
        return cudaLaunchKernel(gdn_finish_quantized<S>, blocks, dim3(finish_threads), args, 0,
                                stream);
    }
}

template <typename S>
bool valid_segment(const decoder::GdnPrefillSegment& segment, bool prepared, bool fp8) {
    const bool valid = workspace_bytes<S>(segment.rows) != 0 && segment.qkv && segment.z &&
                       segment.b && segment.a && segment.workspace && segment.state.history &&
                       segment.state.recurrent;
    return valid && (!prepared || segment.gates) &&
           (!fp8 || (segment.output.values && segment.output.scales));
}

bool bind_checkpoints(std::optional<SegmentCheckpoints>& points, int index,
                      const decoder::GdnPrefillSegment& segment) {
    if (segment.checkpoints.size == 0) {
        return true;
    }
    if (!points) {
        points.emplace();
    }
    return pack_checkpoints(segment.rows, segment.state, segment.checkpoints,
                            points->values[index]);
}

template <typename S, bool Grouped = false>
PrefillStatus<Grouped>
prefill_segments(const decoder::GdnPrefillSegment* input, int count, TextGdnWeights weights,
                 cudaStream_t stream, __nv_bfloat16* bf16 = nullptr,
                 TextGdnMode mode = TextGdnMode::prefill, bool prepared = true) {
    if (!input || count > decoder::max_gdn_prefill_segments || !weights.convolution ||
        !weights.a_log || !weights.dt_bias || !weights.norm ||
        (mode != TextGdnMode::prefill && mode != TextGdnMode::decode)) {
        return cudaErrorInvalidValue;
    }
    gdn_prefill::Segments segments{};
    gdn_chunk::Segments chunk{};
    std::optional<SegmentCheckpoints> points;
    SegmentExtent extent{count, 0};
    bool chunked = prepared;
    for (int index = 0; index < count; ++index) {
        const auto& segment = input[index];
        const int rows = segment.rows;
        if (!valid_segment<S>(segment, prepared, bf16 == nullptr)) {
            return cudaErrorInvalidValue;
        }
        const bool eligible =
            prepared && gdn_chunk::eligible<S>(rows, segment.chunk_scratch, segment.chunk_bytes);
        if (Grouped && (!eligible || rows % prefill_rows_per_block ||
                        reinterpret_cast<std::uintptr_t>(segment.workspace) % alignof(uint4))) {
            return cudaErrorInvalidValue;
        }
        if (!bind_checkpoints(points, index, segment)) {
            return cudaErrorInvalidValue;
        }
        extent.max_rows = std::max(extent.max_rows, rows);
        chunked &= eligible;
        segments.values[index] = {
            rows,          segment.qkv,       segment.z,     segment.b,      segment.a,
            segment.state, segment.workspace, segment.gates, segment.output,
        };
        auto* observable = segment.workspace + static_cast<std::size_t>(rows) * S::qkv_width;
        chunk.values[index] = {
            rows,
            segment.workspace,
            segment.gates,
            static_cast<gdn_chunk::Matrices*>(segment.chunk_scratch),
            segment.state.recurrent,
            observable,
        };
    }
    gdn_chunk::Launch kernels{};
    if (chunked) {
        const auto status =
            gdn_chunk::configure<S>(kernels, Grouped, extent.max_rows >= 1024, points.has_value());
        if (status != cudaSuccess) {
            return status;
        }
    }
    if constexpr (Grouped) {
        if (kernels.recurrent == nullptr) {
            return std::nullopt;
        }
    }
    return submit_prefill<S, Grouped>(segments, chunk, extent, kernels, points ? &*points : nullptr,
                                      weights, mode, bf16, prepared, stream);
}

template <typename S>
cudaError_t forward_gdn(int rows, TextGdnMode mode, const __nv_bfloat16* qkv,
                        const __nv_bfloat16* z, const __nv_bfloat16* b, const __nv_bfloat16* a,
                        TextGdnWeights weights, TextGdnState state, __nv_bfloat16* workspace,
                        std::size_t bytes, __nv_bfloat16* output, cudaStream_t stream,
                        TextGdnPrefillCheckpoints checkpoints) {
    if (rows == 0) {
        return checkpoints.size == 0 ? cudaSuccess : cudaErrorInvalidValue;
    }
    if (!output || bytes < workspace_bytes<S>(rows) ||
        (checkpoints.size != 0 && mode != TextGdnMode::prefill)) {
        return cudaErrorInvalidValue;
    }
    const decoder::GdnPrefillSegment input{
        rows, qkv, z, b, a, state, workspace, nullptr, {}, nullptr, 0, checkpoints,
    };
    return prefill_segments<S>(&input, 1, weights, stream, output, mode, false);
}
}

std::size_t text_gdn_local_history_bytes() {
    return sizeof(__nv_bfloat16) * static_cast<std::size_t>(GdnLocal::qkv_width) *
           GdnLocal::history_taps;
}

std::size_t text_gdn_local_recurrent_bytes() {
    return sizeof(float) * static_cast<std::size_t>(GdnLocal::value_heads) * GdnLocal::head_dim *
           GdnLocal::head_dim;
}

cudaError_t decoder::tensor_core_prefill_gdn(
    int rows, const __nv_bfloat16* qkv, const __nv_bfloat16* z, const __nv_bfloat16* b,
    const __nv_bfloat16* a, TextGdnWeights weights, TextGdnState state, __nv_bfloat16* workspace,
    float2* gates, __nv_bfloat16* output, cudaStream_t stream, void* chunk_scratch,
    std::size_t chunk_bytes, TextGdnPrefillCheckpoints checkpoints) {
    const GdnPrefillSegment input{
        rows, qkv, z, b, a, state, workspace, gates, {}, chunk_scratch, chunk_bytes, checkpoints,
    };
    if (output == nullptr) {
        return cudaErrorInvalidValue;
    }
    return prefill_segments<GdnFull>(&input, 1, weights, stream, output);
}

cudaError_t decoder::tensor_core_prefill_gdn_local(
    int rows, const __nv_bfloat16* qkv, const __nv_bfloat16* z, const __nv_bfloat16* b,
    const __nv_bfloat16* a, TextGdnWeights weights, TextGdnState state, __nv_bfloat16* workspace,
    float2* gates, __nv_bfloat16* output, cudaStream_t stream, void* chunk_scratch,
    std::size_t chunk_bytes, TextGdnPrefillCheckpoints checkpoints) {
    const GdnPrefillSegment input{
        rows, qkv, z, b, a, state, workspace, gates, {}, chunk_scratch, chunk_bytes, checkpoints,
    };
    if (output == nullptr) {
        return cudaErrorInvalidValue;
    }
    return prefill_segments<GdnLocal>(&input, 1, weights, stream, output);
}

cudaError_t decoder::tensor_core_prefill_gdn(
    int rows, const __nv_bfloat16* qkv, const __nv_bfloat16* z, const __nv_bfloat16* b,
    const __nv_bfloat16* a, TextGdnWeights weights, TextGdnState state, __nv_bfloat16* workspace,
    float2* gates, TextFp8Activation output, cudaStream_t stream, void* chunk_scratch,
    std::size_t chunk_bytes, TextGdnPrefillCheckpoints checkpoints) {
    const GdnPrefillSegment input{
        rows,   qkv,           z,           b,           a, state, workspace, gates,
        output, chunk_scratch, chunk_bytes, checkpoints,
    };
    return prefill_segments<GdnFull>(&input, 1, weights, stream);
}

cudaError_t decoder::tensor_core_prefill_gdn_local(
    int rows, const __nv_bfloat16* qkv, const __nv_bfloat16* z, const __nv_bfloat16* b,
    const __nv_bfloat16* a, TextGdnWeights weights, TextGdnState state, __nv_bfloat16* workspace,
    float2* gates, TextFp8Activation output, cudaStream_t stream, void* chunk_scratch,
    std::size_t chunk_bytes, TextGdnPrefillCheckpoints checkpoints) {
    const GdnPrefillSegment input{
        rows,   qkv,           z,           b,           a, state, workspace, gates,
        output, chunk_scratch, chunk_bytes, checkpoints,
    };
    return prefill_segments<GdnLocal>(&input, 1, weights, stream);
}

std::optional<cudaError_t> decoder::tensor_core_prefill_gdn_group(const GdnPrefillSegment* input,
                                                                  int count, TextGdnWeights weights,
                                                                  cudaStream_t stream) {
    return count < 2 ? std::optional<cudaError_t>{cudaErrorInvalidValue}
                     : prefill_segments<GdnFull, true>(input, count, weights, stream);
}

std::optional<cudaError_t>
decoder::tensor_core_prefill_gdn_group_local(const GdnPrefillSegment* input, int count,
                                             TextGdnWeights weights, cudaStream_t stream) {
    return count < 2 ? std::optional<cudaError_t>{cudaErrorInvalidValue}
                     : prefill_segments<GdnLocal, true>(input, count, weights, stream);
}

cudaError_t text_gdn_forward(int token_count, TextGdnMode mode, const __nv_bfloat16* qkv,
                             const __nv_bfloat16* z, const __nv_bfloat16* b, const __nv_bfloat16* a,
                             TextGdnWeights weights, TextGdnState state, __nv_bfloat16* workspace,
                             std::size_t bytes, __nv_bfloat16* output, cudaStream_t stream,
                             TextGdnPrefillCheckpoints checkpoints) {
    return forward_gdn<GdnFull>(token_count, mode, qkv, z, b, a, weights, state, workspace, bytes,
                                output, stream, checkpoints);
}

cudaError_t text_gdn_forward_local(int token_count, TextGdnMode mode, const __nv_bfloat16* qkv,
                                   const __nv_bfloat16* z, const __nv_bfloat16* b,
                                   const __nv_bfloat16* a, TextGdnWeights weights,
                                   TextGdnState state, __nv_bfloat16* workspace, std::size_t bytes,
                                   __nv_bfloat16* output, cudaStream_t stream,
                                   TextGdnPrefillCheckpoints checkpoints) {
    return forward_gdn<GdnLocal>(token_count, mode, qkv, z, b, a, weights, state, workspace, bytes,
                                 output, stream, checkpoints);
}
}
