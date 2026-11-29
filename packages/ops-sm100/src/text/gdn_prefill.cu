#include "sglang/text/gdn/gdn_prefill_kernels.cuh"
#include "sglang/text/gdn/gdn_chunk.cuh"
#include "sglang/text/gdn_local.h"

#include <algorithm>
#include <type_traits>

namespace sglang::gdn_prefill {
__device__ __inline_hint__ float warp_sum(float value) {
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffU, value, offset);
    }
    return value;
}

__device__ __inline_hint__ float sigmoid(float value) {
    return 1.0F / (1.0F + expf(-value));
}

static __device__ float softplus(float value) {
    return fmaxf(value, 0.0F) + log1pf(expf(-fabsf(value)));
}

__device__ __inline_hint__ float2 gated_decay(GateParameters weights,
                                              const __nv_bfloat162& inputs) {
    const float decay =
        expf(weights.negative_a * softplus(__bfloat162float(inputs.x) + weights.dt_bias));
    return {decay, sigmoid(__bfloat162float(inputs.y))};
}

__device__ __inline_hint__ float ordered_row(float (&state)[keys_per_lane], OrderedQK qk,
                                             float2 gates, float target) {
    float prediction = 0.0F;
#pragma unroll
    for (int part = 0; part < keys_per_lane; ++part) {
        state[part] *= gates.x;
        prediction =
            fmaf(state[part], qk.keys[static_cast<std::size_t>(part) * qk.stride], prediction);
    }
    const float correction = gates.y * (target - warp_sum(prediction));
    float result = 0.0F;
#pragma unroll
    for (int part = 0; part < keys_per_lane; ++part) {
        const auto index = static_cast<std::size_t>(part) * qk.stride;
        state[part] = fmaf(correction, qk.keys[index], state[part]);
        result = fmaf(state[part], qk.queries[index], result);
    }
    return warp_sum(result);
}

__device__ __inline_hint__ __nv_bfloat16 finish_value(float2 value_rms,
                                                      const __nv_bfloat162& norm_z) {
    const float gate = __bfloat162float(norm_z.y);
    return __float2bfloat16(value_rms.x * value_rms.y * __bfloat162float(norm_z.x) *
                            (gate * sigmoid(gate)));
}

__device__ __inline_hint__ float finish_rms(const __nv_bfloat16* observable,
                                            float (&values)[keys_per_lane]) {
    float squares = 0.0F;
#pragma unroll
    for (int part = 0; part < keys_per_lane; ++part) {
        const float value =
            __bfloat162float(observable[static_cast<std::size_t>(part) * warp_size]);
        values[part] = value;
        squares += warp_sum(value * value);
    }
    return rsqrtf((squares / text_gdn_head_dim) + norm_epsilon);
}

__device__ __inline_hint__ void store_checkpoint(const Checkpoints& checkpoints, int& next,
                                                 RowChannel point,
                                                 const float (&state)[keys_per_lane]) {
    if (next < checkpoints.count && checkpoints.values[next].rows == point.row) {
        auto* target = checkpoints.values[next++].state.recurrent + point.channel;
#pragma unroll
        for (int part = 0; part < keys_per_lane; ++part) {
            target[static_cast<std::size_t>(part) * warp_size] = state[part];
        }
    }
}

template <typename S>
static __device__ __nv_bfloat16 raw_sample(RawInput input, int row, int channel) {
    if (row < 0) {
        return input.history[(channel * text_gdn_history_taps) + row + text_gdn_history_taps];
    }
    return input.qkv[(static_cast<std::size_t>(row) * S::qkv_width) + channel];
}

template <typename S, int Rows>
static __device__ __forceinline__ void convolve_rows(RawInput input, const __nv_bfloat16* weights,
                                                     RowChannel point,
                                                     __nv_bfloat16 (&mixed)[Rows]) {
    const auto* taps = weights + (static_cast<std::size_t>(point.channel) * conv_taps);
    const float weight0 = __bfloat162float(taps[0]);
    const float weight1 = __bfloat162float(taps[1]);
    const float weight2 = __bfloat162float(taps[2]);
    const float weight3 = __bfloat162float(taps[3]);
    float oldest = __bfloat162float(raw_sample<S>(input, point.row - 3, point.channel));
    float middle = __bfloat162float(raw_sample<S>(input, point.row - 2, point.channel));
    float latest = __bfloat162float(raw_sample<S>(input, point.row - 1, point.channel));
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
        const float current =
            __bfloat162float(raw_sample<S>(input, point.row + row, point.channel));
        float value = fmaf(oldest, weight0, 0.0F);
        value = fmaf(middle, weight1, value);
        value = fmaf(latest, weight2, value);
        value = fmaf(current, weight3, value);
        mixed[row] = __float2bfloat16(value * sigmoid(value));
        oldest = middle;
        middle = latest;
        latest = current;
    }
}

template <typename S, int Rows, bool Normalize>
static __device__ __forceinline__ void prepare_rows(const Segment& segment,
                                                    TextGdnWeights weights) {
    constexpr int conv_blocks_per_token = S::qkv_width / conv_threads;
    constexpr int blocks_per_group = conv_blocks_per_token + Normalize;
    constexpr int warps = conv_threads / warp_size;
    const int first = (blockIdx.x / blocks_per_group) * Rows;
    const int block = blockIdx.x % blocks_per_group;
    const int feature = static_cast<int>(threadIdx.x);
    if (block == conv_blocks_per_token) {
        if (feature < S::value_heads) {
            const float negative_a = -expf(__bfloat162float(weights.a_log[feature]));
            const float dt_bias = __bfloat162float(weights.dt_bias[feature]);
#pragma unroll
            for (int row = 0; row < Rows; ++row) {
                const int index = (first + row) * S::value_heads + feature;
                segment.gates[index] =
                    gated_decay({negative_a, dt_bias}, {segment.a[index], segment.b[index]});
            }
        }
        return;
    }

    const int channel = (block * conv_threads) + feature;
    __nv_bfloat16 mixed[Rows];
    convolve_rows<S>({segment.qkv, segment.state.history}, weights.convolution, {first, channel},
                     mixed);
    if (Normalize && channel < 2 * S::qk_width) {
        __shared__ float warp_squares[Rows][warps];
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const float component = __bfloat162float(mixed[row]);
            const float partial = warp_sum(component * component);
            if (feature % warp_size == 0) {
                warp_squares[row][feature / warp_size] = partial;
            }
        }
        __syncthreads();
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
            float squares = 0.0F;
#pragma unroll
            for (int warp = 0; warp < warps; ++warp) {
                squares += warp_squares[row][warp];
            }
            const float component = __bfloat162float(mixed[row]);
            mixed[row] = __float2bfloat16(component * rsqrtf(squares + norm_epsilon));
        }
    }
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
        segment.workspace[static_cast<std::size_t>(first + row) * S::qkv_width + channel] =
            mixed[row];
    }
}

template <typename S>
__device__ void finish_history(int token_count, RawInput input, __nv_bfloat16* final_history,
                               int feature) {
#pragma unroll
    for (int tap = 0; tap < text_gdn_history_taps; ++tap) {
        final_history[(feature * text_gdn_history_taps) + tap] =
            raw_sample<S>(input, token_count - text_gdn_history_taps + tap, feature);
    }
}

namespace {
template <bool Grouped> using LaunchSegments = std::conditional_t<Grouped, Segments, Segment>;

template <typename S, int Rows, bool Grouped, bool Normalize = true>
__global__ void gdn_prefill_prepare(const __grid_constant__ LaunchSegments<Grouped> segments,
                                    TextGdnWeights weights) {
    if constexpr (Grouped) {
        const auto& segment = segments.values[blockIdx.z];
        constexpr int blocks = S::qkv_width / conv_threads + Normalize;
        if (static_cast<int>(blockIdx.x) < segment.rows / Rows * blocks) {
            prepare_rows<S, Rows, Normalize>(segment, weights);
        }
    } else {
        prepare_rows<S, Rows, Normalize>(segments, weights);
    }
}

template <bool Grouped>
using LaunchCheckpoints = std::conditional_t<Grouped, SegmentCheckpoints, Checkpoints>;

template <typename S, bool Grouped>
__global__ void gdn_checkpoint_history(const __grid_constant__ LaunchSegments<Grouped> segments,
                                       const __grid_constant__ LaunchCheckpoints<Grouped> checks) {
    const Segment* segment = nullptr;
    const Checkpoints* points = nullptr;
    if constexpr (Grouped) {
        segment = &segments.values[blockIdx.z];
        points = &checks.values[blockIdx.z];
        if (static_cast<int>(blockIdx.y) >= points->count) {
            return;
        }
    } else {
        segment = &segments;
        points = &checks;
    }
    const auto& point = points->values[blockIdx.y];
    finish_history<S>(point.rows, {segment->qkv, segment->state.history}, point.state.history,
                      (static_cast<int>(blockIdx.x) * conv_threads) +
                          static_cast<int>(threadIdx.x));
}

struct NoCheckpoints {};

constexpr float query_scale = 0.08838834764831845F;

template <typename S, bool Round>
__device__ __forceinline__ OrderedQK normalize_ordered_qk(const __nv_bfloat16* mixed, int qk_head,
                                                          GateParameters gate_weights,
                                                          const Segment& segment, int gate_index,
                                                          float2& gate) {
    __shared__ float qk[2][text_gdn_head_dim];
    __shared__ float warp_squares[recurrent_threads / warp_size];
    __shared__ float2 shared_gate;
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % warp_size;
    const int plane = thread / text_gdn_head_dim;
    const int channel = thread % text_gdn_head_dim;
    const int first_warp = plane * (text_gdn_head_dim / warp_size);
    const int offset = (plane * S::qk_width) + (qk_head * text_gdn_head_dim);
    const float component = __bfloat162float(mixed[offset + channel]);
    const float partial = warp_sum(component * component);
    if (lane == 0) {
        warp_squares[thread / warp_size] = partial;
    }
    if (thread == 0) {
        shared_gate = gated_decay(gate_weights, {segment.a[gate_index], segment.b[gate_index]});
    }
    __syncthreads();
    float squares = 0.0F;
#pragma unroll
    for (int part = 0; part < keys_per_lane; ++part) {
        squares += warp_squares[first_warp + part];
    }
    float normalized = component * rsqrtf(squares + norm_epsilon);
    if constexpr (Round) {
        normalized = __bfloat162float(__float2bfloat16(normalized));
    }
    qk[plane][channel] = plane == 0 ? normalized * query_scale : normalized;
    __syncthreads();
    gate = shared_gate;
    return {&qk[1][lane], &qk[0][lane], warp_size};
}

template <typename S, bool Snapshot, bool Prepared = true, bool Round = true>
__device__ __forceinline__ void recur_ordered(const Segment& segment, TextGdnWeights weights,
                                              __nv_bfloat16* observable,
                                              const Checkpoints* checkpoints) {
    const int head = static_cast<int>(blockIdx.x / value_blocks_per_head);
    const int qk_head = head / S::heads_per_qk;
    const int lane = static_cast<int>(threadIdx.x % warp_size);
    const int value =
        ((static_cast<int>(blockIdx.x) % value_blocks_per_head) * value_rows_per_block) +
        (static_cast<int>(threadIdx.x) / warp_size);
    const int feature = (head * text_gdn_head_dim) + value;
    const int q_offset = (qk_head * text_gdn_head_dim) + lane;
    const int state_offset = (feature * text_gdn_head_dim) + lane;
    auto* state = segment.state.recurrent + state_offset;
    GateParameters gate_weights{};
    if constexpr (!Prepared) {
        gate_weights = {
            -expf(__bfloat162float(weights.a_log[head])),
            __bfloat162float(weights.dt_bias[head]),
        };
    }
    float state_keys[keys_per_lane];
    int next_checkpoint = 0;
#pragma unroll
    for (int part = 0; part < keys_per_lane; ++part) {
        state_keys[part] = state[static_cast<std::size_t>(part) * warp_size];
    }
    for (int row = 0; row < segment.rows; ++row) {
        const auto* mixed = segment.workspace + static_cast<std::size_t>(row) * S::qkv_width;
        const int gate_index = row * S::value_heads + head;
        float keys[keys_per_lane];
        float queries[keys_per_lane];
        OrderedQK inputs{};
        float2 gate;
        if constexpr (Prepared) {
            gate = segment.gates[gate_index];
#pragma unroll
            for (int part = 0; part < keys_per_lane; ++part) {
                const int key = q_offset + (part * warp_size);
                keys[part] = __bfloat162float(mixed[S::qk_width + key]);
                queries[part] = __bfloat162float(mixed[key]) * query_scale;
            }
            inputs = {keys, queries, 1};
        } else {
            inputs = normalize_ordered_qk<S, Round>(mixed, qk_head, gate_weights, segment,
                                                    gate_index, gate);
        }
        const float target = __bfloat162float(mixed[2 * S::qk_width + feature]);
        const float sum = ordered_row(state_keys, inputs, gate, target);
        if (lane == 0) {
            observable[static_cast<std::size_t>(row) * S::value_width + feature] =
                __float2bfloat16(sum);
        }
        if constexpr (Snapshot) {
            store_checkpoint(*checkpoints, next_checkpoint, {row + 1, state_offset}, state_keys);
        }
        if constexpr (!Prepared) {
            __syncthreads();
        }
    }
#pragma unroll
    for (int part = 0; part < keys_per_lane; ++part) {
        state[static_cast<std::size_t>(part) * warp_size] = state_keys[part];
    }
}

template <typename S, bool Round, bool Snapshot>
__global__ void gdn_recur(
    const __grid_constant__ Segment segment, TextGdnWeights weights, __nv_bfloat16* observable,
    const __grid_constant__ std::conditional_t<Snapshot, Checkpoints, NoCheckpoints> checkpoints) {
    if constexpr (Snapshot) {
        recur_ordered<S, true, false, Round>(segment, weights, observable, &checkpoints);
    } else {
        recur_ordered<S, false, false, Round>(segment, weights, observable, nullptr);
    }
}

constexpr int paired_recurrent_threads = recurrent_threads / 2;
constexpr int paired_recurrent_min_rows = 32;
constexpr int recurrent_tile_rows = 8;
constexpr int value_pairs_per_block = value_rows_per_block / 2;

__device__ float2 multiply_channels(float2 values, float factor) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000
    asm("{ .reg .b64 pair, factors;\n"
        "mov.b64 pair, {%0,%1};\n"
        "mov.b64 factors, {%2,%2};\n"
        "mul.rn.f32x2 pair, pair, factors;\n"
        "mov.b64 {%0,%1}, pair; }"
        : "+f"(values.x), "+f"(values.y)
        : "f"(factor));
    return values;
#else
    return {values.x * factor, values.y * factor};
#endif
}

__device__ float2 multiply_add_channels(float2 values, float factor, float2 addends) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000
    asm("{ .reg .b64 pair, factors, sum;\n"
        "mov.b64 pair, {%2,%3};\n"
        "mov.b64 factors, {%4,%4};\n"
        "mov.b64 sum, {%0,%1};\n"
        "fma.rn.f32x2 sum, pair, factors, sum;\n"
        "mov.b64 {%0,%1}, sum; }"
        : "+f"(addends.x), "+f"(addends.y)
        : "f"(values.x), "f"(values.y), "f"(factor));
    return addends;
#else
    return {fmaf(values.x, factor, addends.x), fmaf(values.y, factor, addends.y)};
#endif
}

__device__ float2 add_channels(float2 values, float2 addends) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000
    asm("{ .reg .b64 pair, sum;\n"
        "mov.b64 pair, {%2,%3};\n"
        "mov.b64 sum, {%0,%1};\n"
        "add.rn.f32x2 sum, pair, sum;\n"
        "mov.b64 {%0,%1}, sum; }"
        : "+f"(addends.x), "+f"(addends.y)
        : "f"(values.x), "f"(values.y));
    return addends;
#else
    return {values.x + addends.x, values.y + addends.y};
#endif
}

__device__ float2 warp_sum_channels(float2 value) {
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        const float2 peer = {
            __shfl_xor_sync(0xffffffffU, value.x, offset),
            __shfl_xor_sync(0xffffffffU, value.y, offset),
        };
        value = add_channels(value, peer);
    }
    return value;
}

__device__ __forceinline__ void store_paired_carry(float* first, float* second,
                                                   const float2 (&state)[keys_per_lane]) {
#pragma unroll
    for (int part = 0; part < keys_per_lane; ++part) {
        const auto key = static_cast<std::size_t>(part) * warp_size;
        first[key] = state[part].x;
        second[key] = state[part].y;
    }
}

__device__ __forceinline__ void store_paired_checkpoint(const Checkpoints& checkpoints, int rows,
                                                        int& next, int offset,
                                                        const float2 (&state)[keys_per_lane]) {
    if (next < checkpoints.count && checkpoints.values[next].rows == rows) {
        auto* target = checkpoints.values[next++].state.recurrent + offset;
        store_paired_carry(target, target + text_gdn_head_dim, state);
    }
}

template <typename S>
__device__ __forceinline__ void store_paired_observable(__nv_bfloat16* observable, RowChannel point,
                                                        int lane, float2 value) {
    if (lane == 0) {
        auto* row_output = observable + (static_cast<std::size_t>(point.row) * S::value_width);
        reinterpret_cast<__nv_bfloat162*>(row_output)[point.channel / 2] =
            __float22bfloat162_rn(value);
    }
}

template <typename S, bool Snapshot>
__device__ __forceinline__ void
recur_ordered_paired(int rows, const __nv_bfloat16* convolved, const float2* gates,
                     float* recurrent, __nv_bfloat16* observable, const Checkpoints* checkpoints) {
    constexpr int components_per_vector = sizeof(uint4) / sizeof(__nv_bfloat16);
    constexpr int vectors_per_head = text_gdn_head_dim / components_per_vector;
    __shared__ uint4 packed_qk[recurrent_tile_rows][2][vectors_per_head];
    __shared__ float2 tile_gates[recurrent_tile_rows];
    __shared__ __nv_bfloat162 tile_targets[recurrent_tile_rows][value_pairs_per_block];
    const int head = static_cast<int>(blockIdx.x / value_blocks_per_head);
    const int qk_head = head / S::heads_per_qk;
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % warp_size;
    const int warp = thread / warp_size;
    const int first_feature =
        (head * text_gdn_head_dim) +
        ((static_cast<int>(blockIdx.x) % value_blocks_per_head) * value_rows_per_block);
    const int feature = first_feature + (2 * warp);
    const int state_offset = (feature * text_gdn_head_dim) + lane;
    auto* first_state = recurrent + state_offset;
    auto* second_state = first_state + text_gdn_head_dim;
    float2 state_keys[keys_per_lane];
    int next_checkpoint = 0;
#pragma unroll
    for (int part = 0; part < keys_per_lane; ++part) {
        const auto key = static_cast<std::size_t>(part) * warp_size;
        state_keys[part] = {first_state[key], second_state[key]};
    }
    for (int first = 0; first < rows; first += recurrent_tile_rows) {
        const int count = min(recurrent_tile_rows, rows - first);
        constexpr int vectors_per_row = 2 * vectors_per_head;
#pragma unroll
        for (int index = thread; index < recurrent_tile_rows * vectors_per_row;
             index += paired_recurrent_threads) {
            const int local_row = index / vectors_per_row;
            const int plane = index / vectors_per_head % 2;
            const int vector = index % vectors_per_head;
            if (local_row < count) {
                const auto row = static_cast<std::size_t>(first) + local_row;
                const auto* mixed = convolved + row * S::qkv_width;
                const auto* source = reinterpret_cast<const uint4*>(mixed + plane * S::qk_width +
                                                                    qk_head * text_gdn_head_dim);
                packed_qk[local_row][plane][vector] = source[vector];
            }
        }
        if (thread < count * value_pairs_per_block) {
            const int local_row = thread / value_pairs_per_block;
            const int pair = thread % value_pairs_per_block;
            const int row = first + local_row;
            const auto* mixed = convolved + static_cast<std::size_t>(row) * S::qkv_width;
            const auto* target =
                reinterpret_cast<const __nv_bfloat162*>(mixed + 2 * S::qk_width + first_feature);
            tile_targets[local_row][pair] = target[pair];
            if (pair == 0) {
                tile_gates[local_row] = gates[row * S::value_heads + head];
            }
        }
        __syncthreads();
        for (int local_row = 0; local_row < count; ++local_row) {
            const auto* queries_bf16 =
                reinterpret_cast<const __nv_bfloat16*>(packed_qk[local_row][0]);
            const auto* keys_bf16 = reinterpret_cast<const __nv_bfloat16*>(packed_qk[local_row][1]);
            const auto gate = tile_gates[local_row];
            const auto targets = __bfloat1622float2(tile_targets[local_row][warp]);
            float keys[keys_per_lane];
            float queries[keys_per_lane];
            float2 prediction = {0.0F, 0.0F};
#pragma unroll
            for (int part = 0; part < keys_per_lane; ++part) {
                const int key = (part * warp_size) + lane;
                constexpr float query_scale = 0.08838834764831845F;
                keys[part] = __bfloat162float(keys_bf16[key]);
                queries[part] = __bfloat162float(queries_bf16[key]) * query_scale;
                state_keys[part] = multiply_channels(state_keys[part], gate.x);
                prediction = multiply_add_channels(state_keys[part], keys[part], prediction);
            }
            const float2 predicted = warp_sum_channels(prediction);
            const auto correction =
                multiply_channels(add_channels(targets, {-predicted.x, -predicted.y}), gate.y);
            float2 result = {0.0F, 0.0F};
#pragma unroll
            for (int part = 0; part < keys_per_lane; ++part) {
                state_keys[part] = multiply_add_channels(correction, keys[part], state_keys[part]);
                result = multiply_add_channels(state_keys[part], queries[part], result);
            }
            store_paired_observable<S>(observable, {first + local_row, feature}, lane,
                                       warp_sum_channels(result));
            if constexpr (Snapshot) {
                store_paired_checkpoint(*checkpoints, first + local_row + 1, next_checkpoint,
                                        (feature * text_gdn_head_dim) + lane, state_keys);
            }
        }
        __syncthreads();
    }
    store_paired_carry(first_state, second_state, state_keys);
}

template <typename S, bool Paired, bool Snapshot>
__global__ void gdn_prefill_recur(
    const __grid_constant__ Segment segment, __nv_bfloat16* observable,
    const __grid_constant__ std::conditional_t<Snapshot, Checkpoints, NoCheckpoints> points) {
    const Checkpoints* checkpoints = nullptr;
    if constexpr (Snapshot) {
        checkpoints = &points;
    }
    if constexpr (Paired) {
        recur_ordered_paired<S, Snapshot>(segment.rows, segment.workspace, segment.gates,
                                          segment.state.recurrent, observable, checkpoints);
    } else {
        recur_ordered<S, Snapshot>(segment, {}, observable, checkpoints);
    }
}
}

bool pack_checkpoints(int rows, TextGdnState active, TextGdnPrefillCheckpoints input,
                      Checkpoints& result) {
    if (input.size < 0 || input.size > text_gdn_max_prefill_checkpoints ||
        (input.size != 0 && input.data == nullptr)) {
        return false;
    }
    int previous = 0;
    result.count = 0;
    for (int point_index = 0; point_index < input.size; ++point_index) {
        const auto& point = input.data[point_index];
        if (point.rows <= previous || point.rows > rows || point.state.history == nullptr ||
            point.state.recurrent == nullptr || point.state.history == active.history ||
            point.state.recurrent == active.recurrent) {
            return false;
        }
        for (int index = 0; index < result.count; ++index) {
            const auto& destination = result.values[index].state;
            if (point.state.history == destination.history ||
                point.state.recurrent == destination.recurrent) {
                return false;
            }
        }
        result.values[result.count++] = point;
        previous = point.rows;
    }
    return true;
}

template <typename S>
cudaError_t launch_prepare(Segments& segments, SegmentExtent extent, TextGdnWeights weights,
                           bool normalize, cudaStream_t stream) {
    const bool grouped = extent.count > 1;
    const bool four = normalize && extent.max_rows >= gdn_chunk::min_count &&
                      extent.max_rows % prefill_rows_per_block == 0;
    const void* kernel = reinterpret_cast<const void*>(gdn_prefill_prepare<S, 1, false>);
    if (!normalize) {
        kernel = reinterpret_cast<const void*>(gdn_prefill_prepare<S, 1, false, false>);
    } else if (grouped) {
        kernel =
            reinterpret_cast<const void*>(gdn_prefill_prepare<S, prefill_rows_per_block, true>);
    } else if (four) {
        kernel =
            reinterpret_cast<const void*>(gdn_prefill_prepare<S, prefill_rows_per_block, false>);
    }
    const int groups = four ? extent.max_rows / prefill_rows_per_block : extent.max_rows;
    void* args[] = {grouped ? static_cast<void*>(&segments) : &segments.values[0], &weights};
    const int blocks = groups * (S::qkv_width / conv_threads + normalize);
    return cudaLaunchKernel(kernel, dim3(blocks, 1, extent.count), dim3(conv_threads), args, 0,
                            stream);
}

template <typename S>
cudaError_t launch_history(Segments& segments, int count, SegmentCheckpoints& checkpoints,
                           cudaStream_t stream) {
    int points = 0;
    for (int lane = 0; lane < count; ++lane) {
        points = std::max(points, checkpoints.values[lane].count);
    }
    const bool grouped = count > 1;
    void* args[] = {
        grouped ? static_cast<void*>(&segments) : &segments.values[0],
        grouped ? static_cast<void*>(&checkpoints) : &checkpoints.values[0],
    };
    const void* kernel = grouped ? reinterpret_cast<const void*>(gdn_checkpoint_history<S, true>)
                                 : reinterpret_cast<const void*>(gdn_checkpoint_history<S, false>);
    return cudaLaunchKernel(kernel, dim3(S::qkv_width / conv_threads, points, count),
                            dim3(conv_threads), args, 0, stream);
}

template <typename S>
cudaError_t launch_recur(Segment& segment, TextGdnMode mode, TextGdnWeights weights,
                         __nv_bfloat16* observable, cudaStream_t stream, Checkpoints* checkpoints) {
    NoCheckpoints empty{};
    auto* points = checkpoints ? static_cast<void*>(checkpoints) : &empty;
    const bool paired = segment.gates && segment.rows >= paired_recurrent_min_rows &&
                        reinterpret_cast<std::uintptr_t>(segment.workspace) % alignof(uint4) == 0;
    const void* kernel = nullptr;
    auto* output = static_cast<void*>(&observable);
    void* arguments[] = {&segment, output, points};
    void* raw_arguments[] = {&segment, &weights, output, points};
    if (!segment.gates) {
        if (checkpoints) {
            kernel = reinterpret_cast<const void*>(gdn_recur<S, true, true>);
        } else {
            kernel = mode == TextGdnMode::prefill
                         ? reinterpret_cast<const void*>(gdn_recur<S, true, false>)
                         : reinterpret_cast<const void*>(gdn_recur<S, false, false>);
        }
    } else if (paired) {
        kernel = checkpoints ? reinterpret_cast<const void*>(gdn_prefill_recur<S, true, true>)
                             : reinterpret_cast<const void*>(gdn_prefill_recur<S, true, false>);
    } else {
        kernel = checkpoints ? reinterpret_cast<const void*>(gdn_prefill_recur<S, false, true>)
                             : reinterpret_cast<const void*>(gdn_prefill_recur<S, false, false>);
    }
    const int threads = paired ? paired_recurrent_threads : recurrent_threads;
    return cudaLaunchKernel(kernel, dim3(S::value_heads * value_blocks_per_head), dim3(threads),
                            segment.gates ? arguments : raw_arguments, 0, stream);
}

template __device__ void finish_history<GdnFull>(int, RawInput, __nv_bfloat16*, int);
template __device__ void finish_history<GdnLocal>(int, RawInput, __nv_bfloat16*, int);
template cudaError_t launch_prepare<GdnFull>(Segments&, SegmentExtent, TextGdnWeights, bool,
                                             cudaStream_t);
template cudaError_t launch_prepare<GdnLocal>(Segments&, SegmentExtent, TextGdnWeights, bool,
                                              cudaStream_t);
template cudaError_t launch_history<GdnFull>(Segments&, int, SegmentCheckpoints&, cudaStream_t);
template cudaError_t launch_history<GdnLocal>(Segments&, int, SegmentCheckpoints&, cudaStream_t);
template cudaError_t launch_recur<GdnFull>(Segment&, TextGdnMode, TextGdnWeights, __nv_bfloat16*,
                                           cudaStream_t, Checkpoints*);
template cudaError_t launch_recur<GdnLocal>(Segment&, TextGdnMode, TextGdnWeights, __nv_bfloat16*,
                                            cudaStream_t, Checkpoints*);
}
