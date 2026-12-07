#include "sglang/text/gqa/decode_kernels.cuh"
#include "sglang/ops/verify_launch.h"
#include <algorithm>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang {

namespace {

using namespace gqa_device;

constexpr int split_warps = 8;

namespace combine {
using namespace gqa_decode;

struct CombineThread {
    int channel;
    int splits;
};

template <int Stride>
__device__ __forceinline__ void combine_weights(const Partial* part, float (&weights)[Stride],
                                                CombineThread thread, float maximum, float& total) {
    const auto [channel, splits] = thread;
    float global = maximum;
    for (int offset = 16; offset > 0; offset /= 2) {
        global = fmaxf(global, __shfl_xor_sync(0xffffffffU, global, offset));
    }
    const float delta = maximum - global;
    float weight = 0.0F;
    if (channel < splits) {
        weight = delta < -126.0F ? CUDART_NAN_F : exp2f(delta);
    }
    float contribution = channel < splits ? weight * part[channel].mass : 0.0F;
    for (int offset = 16; offset > 0; offset /= 2) {
        contribution += __shfl_xor_sync(0xffffffffU, contribution, offset);
    }
    if (channel < Stride) {
        weights[channel] = weight;
    }
    if (channel == 0) {
        total = contribution;
    }
}

template <int FixedSplits = 0>
__device__ inline bool combine_head(const decoder::PagedDecodeLane& lane, int head) {
    constexpr int stride = FixedSplits ? FixedSplits : max_splits;
    static_assert(stride <= 32);
    __shared__ float weights[stride];
    __shared__ float total;
    const int channel = static_cast<int>(threadIdx.x);
    const int splits = FixedSplits ? FixedSplits : split_count(lane.position);
    auto* part = partials<stride>(lane.buffers.scratch, head);
    const float maximum = channel < splits ? part[channel].maximum : -CUDART_INF_F;
    bool invalid = __syncthreads_or(channel < splits && !isfinite(maximum));
    if (!invalid) {
        if (channel < 32) {
            combine_weights(part, weights, {channel, splits}, maximum, total);
        }
        __syncthreads();
        float numerator = 0.0F;
        for (int split = 0; split < splits; ++split) {
            numerator = fmaf(weights[split], part[split].value[channel], numerator);
        }
        const auto result = __float2bfloat16_rn(numerator / total);
        invalid = __syncthreads_or(!(total > 0.0F) || !isfinite(total) || !isfinite(numerator) ||
                                   !isfinite(__bfloat162float(result)));
        if (!invalid) {
            lane.buffers.output[(head * mxfp8_head_dim) + channel] = result;
            return true;
        }
    }
    if (channel == 0) {
        part[0].maximum = CUDART_NAN_F;
    }
    return false;
}

}

__device__ void wide_decode_head(decoder::PagedDecodeLane input, int head) {
    constexpr int tile = mxfp8_group_size;
    __shared__ double scores[tile];
    __shared__ double weights[tile];
    __shared__ double history;
    __shared__ double mass;
    const auto thread = static_cast<int>(threadIdx.x);
    const int warp = thread / tile;
    const int lane = thread % tile;
    const int kv_head = head / queries_per_kv_head;
    float query[mxfp8_groups];
    load_query(gqa_query_heads(input.cache.kv_heads), input.buffers.queries, {head, lane}, query);
    double maximum = -CUDART_INF;
    double value = 0.0;
    double denominator = 0.0;
    for (int first = 0; first <= input.position; first += tile) {
        const int count = min(tile, input.position + 1 - first);
        const int page = input.pages.device_pages[first / mxfp8_page_size];
        const int slot = first % mxfp8_page_size;
        for (int index = warp; index < count; index += split_warps) {
            double dot = 0.0;
            const auto data =
                payload_offset(input.cache.kv_heads, page, slot + index, kv_head) + lane;
            const auto scale = scale_offset(input.cache.kv_heads, {page, slot + index, kv_head});
#pragma unroll
            for (int group = 0; group < mxfp8_groups; ++group) {
                const auto exponent = input.cache.key_scales[scale + group];
                const auto payload =
                    input.cache.key_payload[data + (static_cast<std::size_t>(group) * tile)];
                dot += static_cast<double>(query[group]) * decode_e8m0(payload, exponent);
            }
            for (int delta = tile / 2; delta > 0; delta /= 2) {
                dot += __shfl_down_sync(warp_mask, dot, delta);
            }
            if (lane == 0) {
                scores[index] = dot * softmax_scale;
            }
        }
        __syncthreads();
        if (thread == 0) {
            double next = maximum;
            for (int index = 0; index < count; ++index) {
                next = fmax(next, scores[index]);
            }
            history = exp(maximum - next);
            denominator *= history;
            for (int index = 0; index < count; ++index) {
                weights[index] = exp(scores[index] - next);
                denominator += weights[index];
            }
            mass = denominator;
            maximum = next;
        }
        __syncthreads();
        value *= history;
        for (int index = 0; index < count; ++index) {
            const auto data =
                payload_offset(input.cache.kv_heads, page, slot + index, kv_head) + thread;
            const auto scale =
                scale_offset(input.cache.kv_heads, {page, slot + index, kv_head, warp});
            const float decoded =
                decode_e8m0(input.cache.value_payload[data], input.cache.value_scales[scale]);
            value = fma(weights[index], static_cast<double>(decoded), value);
        }
        __syncthreads();
    }
    input.buffers.output[(head * mxfp8_head_dim) + thread] = __double2bfloat16(value / mass);
}

template <typename Binding, int FixedSplits = 0, bool AllowShort = false>
__global__ void target_split_combine(const __grid_constant__ Binding binding) {
    const auto lane = gqa_decode::resolve(binding);
    if ((!AllowShort && !decoder::target_split_position(lane.position, binding.end)) ||
        !gqa_decode::readable(lane)) {
        return;
    }
    const auto head = static_cast<int>(blockIdx.x);
    if (head >= gqa_query_heads(lane.cache.kv_heads)) {
        return;
    }
    if (!gqa_decode::tensor_aligned(lane) || !combine::combine_head<FixedSplits>(lane, head)) {
        wide_decode_head(lane, head);
    }
}

int target_split_heads(const decoder::PagedDecodeLane& lane) {
    return gqa_query_heads(lane.cache.kv_heads);
}

int target_split_heads(const gqa_decode::TargetLane& lane) {
    return lane.bound.position != nullptr ? mxfp8_query_heads : target_split_heads(lane.eager);
}

cudaError_t launch_target_split(gqa_decode::TargetLane lane, cudaStream_t stream) {
    const auto status = gqa_decode::launch(lane, stream);
    if (status != cudaSuccess) {
        return status;
    }
    target_split_combine<<<target_split_heads(lane), mxfp8_head_dim, 0, stream>>>(lane);
    return cudaGetLastError();
}

int target_split_kv_heads(const gqa_decode::EagerTargetBatch& batch) {
    return batch.lanes[0].cache.kv_heads;
}

int target_split_kv_heads(const gqa_decode::TargetBatch& batch) {
    return batch.kv_heads;
}

template <typename Batch>
cudaError_t launch_target_batch_combine(const Batch& batch, int count, cudaStream_t stream) {
    const int heads = gqa_query_heads(target_split_kv_heads(batch));
    target_split_combine<<<dim3(heads, 1, count), mxfp8_head_dim, 0, stream>>>(batch);
    return cudaGetLastError();
}

template <typename Batch>
cudaError_t launch_target_batch(const Batch& batch, int count, cudaStream_t stream) {
    const auto status = gqa_decode::launch(batch, count, stream);
    return status == cudaSuccess ? launch_target_batch_combine(batch, count, stream) : status;
}

bool valid_target_lane(const decoder::PagedDecodeLane& lane, int end) {
    return decoder::target_split_position(lane.position, end) && gqa_decode::readable(lane) &&
           gqa_decode::valid_buffers(lane.buffers);
}

bool valid_target_binding(const decoder::BoundPagedDecodeLane& lane) {
    return (lane.cache != nullptr) && (lane.pages != nullptr) && (lane.position != nullptr) &&
           (lane.scores != nullptr) && gqa_decode::valid_buffers(lane.buffers);
}

}

cudaError_t decoder::target_split_gqa(PagedDecodeLane lane, cudaStream_t stream, int end) {
    if (!valid_target_lane(lane, end)) {
        return cudaErrorInvalidValue;
    }
    const gqa_decode::TargetLane binding{.eager = lane, .end = end};
    return launch_target_split(binding, stream);
}

cudaError_t decoder::target_split_gqa(BoundPagedDecodeLane lane, cudaStream_t stream, int end) {
    if (!valid_target_binding(lane)) {
        return cudaErrorInvalidValue;
    }
    const gqa_decode::TargetLane binding{.bound = lane, .end = end};
    const auto status = launch_target_split(binding, stream);
    return status == cudaSuccess ? launch_target_fallback(lane, end, stream) : status;
}

cudaError_t decoder::target_split_gqa(const BoundPagedDecodeLane* lanes, int count, int end,
                                      cudaStream_t stream) {
    if ((lanes == nullptr) || count < 1 || count > text_gdn_max_verify_rows) {
        return cudaErrorInvalidValue;
    }
    gqa_decode::TargetBatch batch{{}, end};
    for (int index = 0; index < count; ++index) {
        if (!valid_target_binding(lanes[index])) {
            return cudaErrorInvalidValue;
        }
        batch.lanes[index] = lanes[index];
    }
    auto status = launch_target_batch(batch, count, stream);
    for (int index = 0; index < count && status == cudaSuccess; ++index) {
        status = launch_target_fallback(lanes[index], end, stream);
    }
    return status;
}

cudaError_t decoder::target_split_gqa_graph(const BoundPagedDecodeLane* lanes, int count,
                                            gqa_decode::SplitVariant variant, int kv_heads,
                                            cudaStream_t stream) {
    using gqa_decode::SplitVariant;
    if (lanes == nullptr || count < 1 || count > target_split_eager_max_rows) {
        return cudaErrorInvalidValue;
    }
    gqa_decode::TargetBatch batch{
        {},
        text_attention_max_tokens,
        variant != SplitVariant::multi_stage,
        kv_heads,
    };
    for (int index = 0; index < count; ++index) {
        const auto& lane = lanes[index];
        if (lane.cache == nullptr || lane.pages == nullptr || lane.position == nullptr ||
            !gqa_decode::valid_buffers(lane.buffers)) {
            return cudaErrorInvalidValue;
        }
        batch.lanes[index] = lanes[index];
    }
    if (variant == SplitVariant::reuse) {
        if (count != target_split_eager_max_rows)
            return cudaErrorInvalidValue;
        const auto status = gqa_decode::try_launch_reuse(batch, kv_heads, stream);
        if (!status)
            return cudaErrorNotSupported;
        return *status == cudaSuccess ? launch_target_batch_combine(batch, count, stream) : *status;
    }
    return launch_target_batch(batch, count, stream);
}

cudaError_t decoder::target_split_gqa(const PagedDecodeLane* lanes, int count, int end,
                                      cudaStream_t stream) {
    if ((lanes == nullptr) || count < 1 || count > target_split_eager_max_rows ||
        (count > text_gdn_max_verify_rows && end != text_attention_max_tokens)) {
        return cudaErrorInvalidValue;
    }
    for (int index = 0; index < count; ++index) {
        if (!valid_target_lane(lanes[index], end)) {
            return cudaErrorInvalidValue;
        }
    }
    if (count == target_split_eager_max_rows) {
        gqa_decode::EagerTargetBatch batch{{}, end};
        std::copy_n(lanes, count, batch.lanes);
        if (const auto status = gqa_decode::try_launch_reuse(batch, count, stream)) {
            if (*status != cudaSuccess) {
                return *status;
            }
            return launch_target_batch_combine(batch, count, stream);
        }
    }

    const int width =
        gqa_decode::split_variant(lanes, count, end, false) == gqa_decode::SplitVariant::multi_stage
            ? text_gdn_max_verify_rows
            : count;
    for (int offset = 0; offset < count; offset += width) {
        const int size = std::min(width, count - offset);
        gqa_decode::EagerTargetBatch batch{{}, end};
        std::copy_n(lanes + offset, size, batch.lanes);
        const auto status = launch_target_batch(batch, size, stream);
        if (status != cudaSuccess) {
            return status;
        }
    }
    return cudaSuccess;
}

namespace decoder {
template <typename Batch>
static cudaError_t launch_short_batch(const Batch& batch, int count, cudaStream_t stream) {
    const auto status = gqa_decode::launch_short(batch, count, stream);
    if (status != cudaSuccess)
        return status;
    const int heads = gqa_query_heads(target_split_kv_heads(batch));
    target_split_combine<Batch, 0, true>
        <<<dim3(heads, 1, count), mxfp8_head_dim, 0, stream>>>(batch);
    return cudaGetLastError();
}

cudaError_t target_short_split_gqa(const PagedDecodeLane* lanes, int count, cudaStream_t stream) {
    if (lanes == nullptr || count < 1 || count > target_split_eager_max_rows)
        return cudaErrorInvalidValue;
    gqa_decode::EagerTargetBatch batch{{}, text_attention_max_tokens};
    std::copy_n(lanes, count, batch.lanes);
    return launch_short_batch(batch, count, stream);
}

cudaError_t target_short_split_gqa(const BoundPagedDecodeLane* lanes, int count, int kv_heads,
                                   cudaStream_t stream) {
    if (lanes == nullptr || count < 1 || count > target_split_eager_max_rows)
        return cudaErrorInvalidValue;
    gqa_decode::TargetBatch batch{
        {},
        text_attention_max_tokens,
        count >= 2 * text_gdn_max_verify_rows,
        kv_heads,
    };
    std::copy_n(lanes, count, batch.lanes);
    return launch_short_batch(batch, count, stream);
}
}

namespace {

template <typename Batch>
cudaError_t combine_long(const Batch& batch, int splits, dim3 grid, cudaStream_t stream) {
    using namespace gqa_decode;
    static_assert(long_min_position >= (max_splits - 1) * min_split_chunks * split_chunk_tokens);
    void* arguments[] = {const_cast<Batch*>(&batch)};
    auto* kernel = target_split_combine<Batch, max_splits>;
    if (splits == long_single_rank_splits) {
        kernel = target_split_combine<Batch, long_single_rank_splits>;
    } else if (splits == long_rank_wide_splits) {
        kernel = target_split_combine<Batch, long_rank_wide_splits>;
    }
    return cudaLaunchKernel(kernel, grid, mxfp8_head_dim, arguments, 0, stream);
}

}

cudaError_t gqa_decode::combine_long_decode(const LongBatch& batch, int requests, int splits,
                                            cudaStream_t stream) {
    return combine_long(
        batch, splits,
        dim3(gqa_query_heads(batch.requests[0].cache.kv_heads), 1, requests * long_rows), stream);
}

cudaError_t gqa_decode::combine_long_decode(const BoundLongBatch& batch, int requests, int kv_heads,
                                            int splits, cudaStream_t stream) {
    return combine_long(batch, splits, dim3(gqa_query_heads(kv_heads), 1, requests * long_rows),
                        stream);
}

namespace gqa_device {

cudaError_t combine_target_batch(const gqa_decode::EagerTargetBatch& batch, int count,
                                 cudaStream_t stream) {
    return launch_target_batch_combine(batch, count, stream);
}

}

}
