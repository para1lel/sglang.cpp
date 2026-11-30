#include "sglang/text_ops.h"

#include "sglang/decoder_cuda.cuh"
#include "sglang/ops/cuda_status.h"
#include "sglang/prefill_fp8.h"
#include "sglang/text/text_cuda_primitives.cuh"
#include "sglang/text/quantization/quantize_warp.cuh"
#include "sglang/text/quantization/rms_quantize.cuh"
#include "sglang/ops/verify_launch.h"

#include <cuda_fp8.h>

namespace sglang {
namespace {

using namespace text_kernel;
using Bf16 = __nv_bfloat16;
constexpr int vector_width = 8;
constexpr int group_width = text_fp8_group_size;
constexpr int group_lanes = 8;
constexpr int groups_per_block = block_threads / group_lanes;
constexpr int groups = rms_hidden_width / group_width;
static_assert(group_width == 2 * group_lanes * vector_width);
static_assert(groups % (warp_width / group_lanes) == 0);

struct alignas(16) PackedPair {
    uint2 lower;
    uint2 upper;
};

__device__ __forceinline__ unsigned round_bf16_pair(float low, float high) {
    const auto lo = static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(low)));
    const auto hi = static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(high)));
    return lo | (hi << 16);
}

__device__ __forceinline__ uint2 round_bf16(float4 values) {
    return {round_bf16_pair(values.x, values.y), round_bf16_pair(values.z, values.w)};
}

__device__ __forceinline__ uint4 prefill_bf16_sum(uint4 local, uint4 peer) {
    uint4 output;
    asm("{ .reg .b32 first, second, third, fourth;\n\t"
        "add.rn.bf16x2 first, %4, %8;\n\t"
        "add.rn.bf16x2 second, %5, %9;\n\t"
        "add.rn.bf16x2 third, %6, %10;\n\t"
        "add.rn.bf16x2 fourth, %7, %11;\n\t"
        "mov.b32 %0, first; mov.b32 %1, second;\n\t"
        "mov.b32 %2, third; mov.b32 %3, fourth; }"
        : "=r"(output.x), "=r"(output.y), "=r"(output.z), "=r"(output.w)
        : "r"(local.x), "r"(local.y), "r"(local.z), "r"(local.w), "r"(peer.x), "r"(peer.y),
          "r"(peer.z), "r"(peer.w));
    return output;
}

struct PackedRmsInputs {
    uint2 branch;
    uint2 residual;
    uint2 gain;
};

template <bool Residual>
__device__ __forceinline__ uint2 normalize4(PackedRmsInputs inputs, float inverse, uint2& updated) {
    auto value = rms_quant_values(inputs.branch);
    if constexpr (Residual) {
        const auto addend = rms_quant_values(inputs.residual);
        value = {value.x + addend.x, value.y + addend.y, value.z + addend.z, value.w + addend.w};
        updated = round_bf16(value);
    }
    const auto gain = rms_quant_values(inputs.gain);
    return round_bf16({
        (value.x * inverse) * (1.0F + gain.x),
        (value.y * inverse) * (1.0F + gain.y),
        (value.z * inverse) * (1.0F + gain.z),
        (value.w * inverse) * (1.0F + gain.w),
    });
}

struct RmsInputs {
    const Bf16* branch;
    const Bf16* residual;
    const Bf16* weight;
};

struct RmsOutputs {
    Bf16* normalized;
    Bf16* residual;
};

struct RmsVectorPosition {
    int col;
    float inverse;
};

template <bool Residual, bool SaveNormalized>
__device__ __forceinline__ float4 prepare_half(RmsInputs inputs, RmsOutputs outputs,
                                               RmsVectorPosition position, float4& second) {
    const auto col = position.col;
    const auto input = reinterpret_cast<const PackedPair*>(inputs.branch + col)[0];
    const auto gain = reinterpret_cast<const PackedPair*>(inputs.weight + col)[0];
    PackedPair addend{};
    if constexpr (Residual) {
        addend = reinterpret_cast<const PackedPair*>(inputs.residual + col)[0];
    }
    PackedPair updated{};
    const PackedPair result{
        normalize4<Residual>({input.lower, addend.lower, gain.lower}, position.inverse,
                             updated.lower),
        normalize4<Residual>({input.upper, addend.upper, gain.upper}, position.inverse,
                             updated.upper),
    };
    if constexpr (Residual) {
        reinterpret_cast<PackedPair*>(outputs.residual + col)[0] = updated;
    }
    if constexpr (SaveNormalized) {
        reinterpret_cast<PackedPair*>(outputs.normalized + col)[0] = result;
    }
    second = rms_quant_values(result.upper);
    return rms_quant_values(result.lower);
}

template <bool Residual, bool SaveNormalized, bool Peer = false>
__global__ __launch_bounds__(block_threads) void vector_rms(const Bf16* branch, Bf16* residual,
                                                            const Bf16* gain, Bf16* normalized,
                                                            TextFp8Activation activation,
                                                            const Bf16* remote) {
    const auto offset = static_cast<std::size_t>(blockIdx.x) * rms_hidden_width;
    branch += offset;
    if constexpr (Peer)
        remote += offset;
    if constexpr (Residual)
        residual += offset;
    if constexpr (SaveNormalized)
        normalized += offset;
    activation.values += offset;
    activation.scales += static_cast<std::size_t>(blockIdx.x) * groups;

    __shared__ alignas(16) Bf16 staged_branch[rms_hidden_width];
    __shared__ alignas(16) Bf16 staged_residual[Residual ? rms_hidden_width : 1];
    const auto thread = static_cast<int>(threadIdx.x);
    if constexpr (Peer) {
        constexpr int columns_per_step = block_threads * vector_width;
        constexpr int steps = (rms_hidden_width + columns_per_step - 1) / columns_per_step;
        uint4 local[steps];
#pragma unroll
        for (int step = 0; step < steps; ++step) {
            const int col = (thread * vector_width) + (step * columns_per_step);
            if (col < rms_hidden_width) {
                stage_rms_vector_async(remote + col, staged_branch + col);
                if constexpr (Residual)
                    stage_rms_vector_async(residual + col, staged_residual + col);
                local[step] = reinterpret_cast<const uint4*>(branch + col)[0];
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
        for (int step = 0; step < steps; ++step) {
            const int col = (thread * vector_width) + (step * columns_per_step);
            if (col < rms_hidden_width) {
                auto& packed = reinterpret_cast<uint4*>(staged_branch + col)[0];
                packed = prefill_bf16_sum(local[step], packed);
            }
        }
    } else {
        for (int col = thread * vector_width; col < rms_hidden_width;
             col += block_threads * vector_width) {
            stage_rms_vector_async(branch + col, staged_branch + col);
            if constexpr (Residual)
                stage_rms_vector_async(residual + col, staged_residual + col);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    float squares = 0.0F;
#pragma unroll
    for (int col = thread; col < rms_hidden_width; col += block_threads) {
        const auto value = residual_sum({staged_branch, Residual ? staged_residual : nullptr}, col);
        squares = fmaf(value, value, squares);
    }
    const float inverse = rms_inverse(squares, rms_hidden_width);
    const int lane = thread % group_lanes;
    const RmsInputs inputs{staged_branch, staged_residual, gain};
    const RmsOutputs outputs{normalized, residual};
    for (int group = thread / group_lanes; group < groups; group += groups_per_block) {
        const int col = (group * group_width) + (lane * vector_width);
        float4 second{};
        float4 fourth{};
        const auto first =
            prepare_half<Residual, SaveNormalized>(inputs, outputs, {col, inverse}, second);
        const auto third = prepare_half<Residual, SaveNormalized>(
            inputs, outputs, {col + (group_width / 2), inverse}, fourth);
        float maximum = fmaxf(fmaxf(rms_quant_maximum(first), rms_quant_maximum(second)),
                              fmaxf(rms_quant_maximum(third), rms_quant_maximum(fourth)));
#pragma unroll
        for (int delta = group_lanes / 2; delta > 0; delta /= 2) {
            maximum = fmaxf(maximum, __shfl_down_sync(warp_mask, maximum, delta, group_lanes));
        }
        float reciprocal = 0;
        if (lane == 0) {
            const float scale = __fdiv_rn(fmaxf(quant_epsilon, maximum), fp8_max);
            activation.scales[group] = scale;
            reciprocal = __fdiv_rn(1.0F, scale);
        }
        reciprocal = __shfl_sync(warp_mask, reciprocal, 0, group_lanes);
        auto* fp8 = reinterpret_cast<uint2*>(activation.values + col);
        fp8[0] = {rms_quant_pack(first, reciprocal), rms_quant_pack(second, reciprocal)};
        fp8[group_width / 2 / sizeof(uint2)] = {
            rms_quant_pack(third, reciprocal),
            rms_quant_pack(fourth, reciprocal),
        };
    }
}

__device__ __forceinline__ void rms_norm_row(RmsInputs inputs, int width, RmsOutputs outputs) {
    __shared__ float warp_squares[block_warps];
    __shared__ float inverse_rms;
    const auto thread = static_cast<int>(threadIdx.x);
    const int lane = thread % warp_width;
    const int warp = thread / warp_width;
    const auto count = static_cast<std::size_t>(width);
    float squares = 0.0F;
    for (std::size_t col = threadIdx.x; col < count; col += block_threads) {
        const float value = residual_sum({inputs.branch, inputs.residual}, col);
        squares = fmaf(value, value, squares);
    }
    squares = warp_sum(squares);
    if (lane == 0) {
        warp_squares[warp] = squares;
    }
    __syncthreads();
    if (warp == 0) {
        squares = warp_sum(lane < block_warps ? warp_squares[lane] : 0.0F);
        if (lane == 0) {
            inverse_rms = rsqrtf((squares / static_cast<float>(width)) + rms_epsilon);
        }
    }
    __syncthreads();
    for (std::size_t col = threadIdx.x; col < count; col += block_threads) {
        const float value = residual_sum({inputs.branch, inputs.residual}, col);
        const float gain = 1.0F + __bfloat162float(inputs.weight[col]);
        if (outputs.residual != nullptr) {
            outputs.residual[col] = __float2bfloat16_rn(value);
        }
        outputs.normalized[col] = __float2bfloat16_rn((value * inverse_rms) * gain);
    }
}

template <bool Batched>
__global__ void rms_norm_kernel(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                                const __nv_bfloat16* weight, int width, __nv_bfloat16* output,
                                __nv_bfloat16* residual_output) {
    const auto offset = Batched ? static_cast<std::size_t>(blockIdx.x) * width : 0;
    rms_norm_row(
        {branch + offset, residual != nullptr ? residual + offset : nullptr, weight}, width,
        {output + offset, residual_output != nullptr ? residual_output + offset : nullptr});
}

__global__ void rms_norm_pair_rows_kernel(const __nv_bfloat16* first, const __nv_bfloat16* second,
                                          const __nv_bfloat16* first_weight,
                                          const __nv_bfloat16* second_weight, int width,
                                          __nv_bfloat16* output) {
    const auto offset = static_cast<std::size_t>(blockIdx.x) * width;
    const bool second_half = blockIdx.y != 0;
    rms_norm_row(
        {
            (second_half ? second : first) + offset,
            nullptr,
            second_half ? second_weight : first_weight,
        },
        width, {output + (2 * offset) + (static_cast<std::size_t>(blockIdx.y) * width), nullptr});
}

struct RmsStaging {
    Bf16* shared{};
    Bf16* output = nullptr;
};

__device__ void stage_rms_vector(const Bf16* input, RmsStaging staging) {
    const uint4 vector = load_128(input);
    if (staging.output != nullptr) {
        *reinterpret_cast<uint4*>(staging.output) = vector;
    }
    const auto address = static_cast<unsigned int>(__cvta_generic_to_shared(staging.shared));
    asm("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(address), "r"(vector.x), "r"(vector.y),
        "r"(vector.z), "r"(vector.w)
        : "memory");
}

__device__ void store_rms(float value, float inverse_rms, const __nv_bfloat16* weight,
                          std::size_t col, RmsOutputs outputs) {
    const float gain = 1.0F + __bfloat162float(weight[col]);
    if (outputs.residual != nullptr) {
        outputs.residual[col] = __float2bfloat16_rn(value);
    }
    outputs.normalized[col] = __float2bfloat16_rn((value * inverse_rms) * gain);
}

template <bool HasResidual, bool StoresResidual, bool Pack = false, bool EmitsState = false>
__device__ void rms_norm_vector(RmsInputs inputs, RmsOutputs outputs, Bf16* packed = nullptr,
                                const TextModelStateRow* state = nullptr) {
    __shared__ alignas(16) __nv_bfloat16 branch_values[rms_hidden_width];
    __shared__ alignas(16) __nv_bfloat16 residual_values[HasResidual ? rms_hidden_width : 1];
    __shared__ alignas(16) __nv_bfloat16 gains[rms_hidden_width];
    constexpr int vector_width = sizeof(uint4) / sizeof(__nv_bfloat16);
    static_assert(rms_hidden_width % block_threads == 0 && rms_hidden_width % vector_width == 0);
    TextModelStateRow destination{};
    if constexpr (EmitsState) {
        destination = *state;
    }
    const auto thread = static_cast<int>(threadIdx.x);
    for (int col = thread * vector_width; col < rms_hidden_width;
         col += block_threads * vector_width) {
        stage_rms_vector(inputs.branch + col,
                         {
                             branch_values + col,
                             destination.hidden != nullptr ? destination.hidden + col : nullptr,
                         });
        if constexpr (HasResidual) {
            stage_rms_vector(
                inputs.residual + col,
                {
                    residual_values + col,
                    destination.residual != nullptr ? destination.residual + col : nullptr,
                });
        }
        stage_rms_vector(inputs.weight + col, {gains + col});
    }
    __syncthreads();

    constexpr int values_per_thread = rms_hidden_width / block_threads;
    float values[values_per_thread];
    float squares = 0.0F;
#pragma unroll
    for (int index = 0; index < values_per_thread; ++index) {
        const int col = thread + (index * block_threads);
        const float value =
            residual_sum({branch_values, HasResidual ? residual_values : nullptr}, col);
        values[index] = value;
        squares = fmaf(value, value, squares);
    }
    const float inverse_rms = rms_inverse(squares, rms_hidden_width);
#pragma unroll
    for (int index = 0; index < values_per_thread; ++index) {
        const int col = thread + (index * block_threads);
        if constexpr (Pack) {
            const float gain = 1.0F + __bfloat162float(gains[col]);
            const auto normalized = __float2bfloat16_rn((values[index] * inverse_rms) * gain);
            outputs.normalized[col] = normalized;
            packed[col] = normalized;
        } else {
            store_rms(values[index], inverse_rms, gains, col,
                      {outputs.normalized, StoresResidual ? outputs.residual : nullptr});
        }
    }
}

template <bool HasResidual, bool StoresResidual>
__global__ void rms_norm_vector_kernel(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                                       const __nv_bfloat16* weight, __nv_bfloat16* output,
                                       __nv_bfloat16* residual_output) {
    rms_norm_vector<HasResidual, StoresResidual>({branch, residual, weight},
                                                 {output, residual_output});
}

__global__ void final_rms_bound(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                                const __nv_bfloat16* weight, __nv_bfloat16* output,
                                const TextModelStateRow* state) {
    rms_norm_vector<true, false, false, true>({branch, residual, weight}, {output, nullptr},
                                              nullptr, state);
}

__global__ void draft_input_rms(const __grid_constant__ decoder::DraftRmsRows embeddings,
                                const __grid_constant__ decoder::DraftRmsRows hidden,
                                const __nv_bfloat16* embedding_weight,
                                const __nv_bfloat16* hidden_weight) {
    const auto& row = blockIdx.y == 0 ? embeddings.rows[blockIdx.x] : hidden.rows[blockIdx.x];
    const auto* weight = blockIdx.y == 0 ? embedding_weight : hidden_weight;
    rms_norm_vector<false, false>({row.branch, nullptr, weight}, {row.output, nullptr});
}

__global__ void draft_output_rms(const __grid_constant__ decoder::DraftRmsRows rows,
                                 const __nv_bfloat16* weight) {
    const auto& row = rows.rows[blockIdx.x];
    rms_norm_vector<true, false>({row.branch, row.residual, weight}, {row.output, nullptr});
}

__global__ void packed_vocab_rms_kernel(const __grid_constant__ decoder::TcVocabRmsRows rows,
                                        const __nv_bfloat16* weight, __nv_bfloat16* packed) {
    const auto& row = rows.rows[blockIdx.x];
    const auto offset = static_cast<std::size_t>(blockIdx.x) * rms_hidden_width;
    rms_norm_vector<true, false, true>({row.branch, row.residual, weight},
                                       {row.normalized, nullptr}, packed + offset);
}

template <bool HasResidual, bool PackedGroups = false, bool LaunchDependents = false,
          bool AsyncStage = PackedGroups, bool Peer = false>
__device__ __forceinline__ void rms_quantize(const __nv_bfloat16* branch, __nv_bfloat16* residual,
                                             const __nv_bfloat16* weight, __nv_bfloat16* normalized,
                                             TextFp8Activation activation,
                                             const __nv_bfloat16* remote = nullptr) {
    constexpr int vector_width = sizeof(uint4) / sizeof(__nv_bfloat16);
    __shared__ alignas(16) __nv_bfloat16 branch_values[rms_hidden_width];
    __shared__ alignas(16) __nv_bfloat16 residual_values[HasResidual ? rms_hidden_width : 1];
    __shared__ alignas(16) __nv_bfloat16 gains[rms_hidden_width];
    for (int col = static_cast<int>(threadIdx.x) * vector_width; col < rms_hidden_width;
         col += block_threads * vector_width) {
        if constexpr (Peer) {
            const auto first = reinterpret_cast<const uint4*>(branch + col)[0];
            const auto second = reinterpret_cast<const uint4*>(remote + col)[0];
            reinterpret_cast<uint4*>(branch_values + col)[0] = prefill_bf16_sum(first, second);
        }
        if constexpr (AsyncStage) {
            if constexpr (!Peer)
                stage_rms_vector_async(branch + col, branch_values + col);
            if constexpr (HasResidual) {
                stage_rms_vector_async(residual + col, residual_values + col);
            }
            stage_rms_vector_async(weight + col, gains + col);
        } else {
            if constexpr (!Peer)
                stage_rms_vector(branch + col, {branch_values + col});
            if constexpr (HasResidual) {
                stage_rms_vector(residual + col, {residual_values + col});
            }
            stage_rms_vector(weight + col, {gains + col});
        }
    }
    if constexpr (AsyncStage) {
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    if constexpr (LaunchDependents) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    rms_quantize_staged<HasResidual, PackedGroups>(
        {branch_values, residual_values, gains, residual, normalized}, activation);
}

template <bool HasResidual, bool PackedGroups = false, bool LaunchDependents = false,
          bool AsyncStage = PackedGroups>
__global__ void prefill_rms_quantize(const __nv_bfloat16* branch, __nv_bfloat16* residual,
                                     const __nv_bfloat16* weight, __nv_bfloat16* normalized,
                                     TextFp8Activation activation) {
    const auto offset = static_cast<std::size_t>(blockIdx.x) * rms_hidden_width;
    activation.values += offset;
    activation.scales += offset / text_fp8_group_size;
    rms_quantize<HasResidual, PackedGroups, LaunchDependents, AsyncStage>(
        branch + offset, HasResidual ? residual + offset : nullptr, weight, normalized + offset,
        activation);
}

template <bool PackedGroups, bool LaunchDependents, bool AsyncStage>
__global__ void prefill_peer_rms_kernel(const Bf16* first, const Bf16* second, Bf16* residual,
                                        const Bf16* gain, Bf16* normalized,
                                        TextFp8Activation activation) {
    const auto offset = static_cast<std::size_t>(blockIdx.x) * rms_hidden_width;
    activation.values += offset;
    activation.scales += offset / text_fp8_group_size;
    rms_quantize<true, PackedGroups, LaunchDependents, AsyncStage, true>(
        first + offset, residual + offset, gain, normalized + offset, activation, second + offset);
}

template <bool HasResidual, typename Rows>
__global__ void verify_rms_kernel(const __grid_constant__ Rows rows, const __nv_bfloat16* weight) {
    const auto& row = rows.entries[blockIdx.x];
    rms_quantize<HasResidual, true>(row.branch, row.residual, weight, row.normalized, row.output);
}

template <bool ApplySwiglu, typename Rows>
__global__ void verify_quantize_kernel(const __grid_constant__ Rows rows, int width) {
    const auto& row = rows.entries[blockIdx.y];
    quantize_warp<ApplySwiglu>({row.input, row.up}, width, row.output);
}

struct QuantizeShape {
    int count;
    int width;
};

template <typename Rows>
cudaError_t launch_verify_quantize(Rows& rows, QuantizeShape shape, cudaStream_t stream) {
    const int groups = shape.width / text_fp8_group_size;
    const dim3 grid((groups + block_warps - 1) / block_warps, shape.count);
    void* args[] = {&rows, &shape.width};
    const auto kernel = rows.entries[0].up != nullptr ? verify_quantize_kernel<true, Rows>
                                                      : verify_quantize_kernel<false, Rows>;
    return cudaLaunchKernel(kernel, grid, block_threads, args, 0, stream);
}

cudaError_t wide_verify_launch_status(cudaError_t direct) {
    const auto recorded = cudaPeekAtLastError();
    if (!ops_sm100::terminal_cuda_error(direct) && ops_sm100::terminal_cuda_error(recorded)) {
        return cudaGetLastError();
    }
    if (direct != cudaSuccess && recorded == direct) {
        (void)cudaGetLastError();
    }
    return direct;
}
}

cudaError_t decoder::pack_tc_vocab_rms(const TcVocabRmsRows& rows, const Bf16* weight, Bf16* packed,
                                       cudaStream_t stream) {
    auto launch_rows = rows;
    void* args[] = {&launch_rows, static_cast<void*>(&weight), static_cast<void*>(&packed)};
    return wide_verify_launch_status(cudaLaunchKernel(packed_vocab_rms_kernel, tc_vocab_wide_rows,
                                                      block_threads, args, 0, stream));
}

cudaError_t decoder::normalize_draft_inputs(DraftRmsInputRows rows, const Bf16* embedding_weight,
                                            const Bf16* hidden_weight, int count,
                                            cudaStream_t stream) {
    auto launch_embeddings = *rows.embeddings;
    auto launch_hidden = *rows.hidden;
    void* args[] = {
        &launch_embeddings,
        &launch_hidden,
        static_cast<void*>(&embedding_weight),
        static_cast<void*>(&hidden_weight),
    };
    return cudaLaunchKernel(draft_input_rms, dim3(count, 2), block_threads, args, 0, stream);
}

cudaError_t decoder::normalize_draft_output(const DraftRmsRows& rows, const Bf16* weight, int count,
                                            cudaStream_t stream) {
    auto launch_rows = rows;
    void* args[] = {&launch_rows, static_cast<void*>(&weight)};
    return cudaLaunchKernel(draft_output_rms, count, block_threads, args, 0, stream);
}

cudaError_t decoder::verify_quantize_fp8(VerifyQuantizeRows rows, int width, cudaStream_t stream) {
    return launch_verify_quantize(rows, {fused_verify_rows, width}, stream);
}

cudaError_t decoder::verify_quantize_partial_fp8(VerifyQuantizeRows rows, int count, int width,
                                                 cudaStream_t stream) {
    if (count < 3 || count >= fused_verify_rows || width <= 0 || width % text_fp8_group_size != 0) {
        return cudaErrorInvalidValue;
    }
    return launch_verify_quantize(rows, {count, width}, stream);
}

cudaError_t decoder::verify_quantize_fp8_wide(WideVerifyQuantizeRows rows, int count, int width,
                                              cudaStream_t stream) {
    if (count <= 0 || count > WideVerifyQuantizeRows::capacity || width <= 0 ||
        width % text_fp8_group_size != 0) {
        return cudaErrorInvalidValue;
    }
    return wide_verify_launch_status(launch_verify_quantize(rows, {count, width}, stream));
}

cudaError_t decoder::verify_rms_quantize(VerifyRmsQuantizeRows rows, const __nv_bfloat16* weight,
                                         cudaStream_t stream) {
    void* args[] = {&rows, static_cast<void*>(&weight)};
    const auto kernel = rows.entries[0].residual != nullptr
                            ? verify_rms_kernel<true, VerifyRmsQuantizeRows>
                            : verify_rms_kernel<false, VerifyRmsQuantizeRows>;
    return cudaLaunchKernel(kernel, fused_verify_rows, block_threads, args, 0, stream);
}

cudaError_t decoder::verify_rms_quantize_partial(VerifyRmsQuantizeRows rows, int count,
                                                 const __nv_bfloat16* weight, cudaStream_t stream) {
    if (count < 3 || count >= fused_verify_rows)
        return cudaErrorInvalidValue;
    void* args[] = {&rows, static_cast<void*>(&weight)};
    const auto kernel = rows.entries[0].residual != nullptr
                            ? verify_rms_kernel<true, VerifyRmsQuantizeRows>
                            : verify_rms_kernel<false, VerifyRmsQuantizeRows>;
    return cudaLaunchKernel(kernel, count, block_threads, args, 0, stream);
}

cudaError_t decoder::verify_rms_quantize_wide(WideVerifyRmsQuantizeRows rows, int count,
                                              const __nv_bfloat16* weight, cudaStream_t stream) {
    if (count <= 0 || count > WideVerifyRmsQuantizeRows::capacity) {
        return cudaErrorInvalidValue;
    }
    void* args[] = {&rows, static_cast<void*>(&weight)};
    const auto kernel = rows.entries[0].residual != nullptr
                            ? verify_rms_kernel<true, WideVerifyRmsQuantizeRows>
                            : verify_rms_kernel<false, WideVerifyRmsQuantizeRows>;
    return wide_verify_launch_status(
        cudaLaunchKernel(kernel, count, block_threads, args, 0, stream));
}

namespace {

bool aligned_prefill_norm(const decoder::PrefillPeerNormRow& row) {
    return row.branch != nullptr && row.gain != nullptr && row.activation.values != nullptr &&
           row.activation.scales != nullptr && aligned(row.branch, alignof(uint4)) &&
           aligned(row.residual, alignof(uint4)) && aligned(row.gain, alignof(uint4)) &&
           aligned(row.normalized, alignof(uint4)) &&
           aligned(row.activation.values, alignof(uint2)) &&
           aligned(row.activation.scales, alignof(float));
}

template <bool Peer>
cudaError_t launch_prefill_norm_vector(decoder::PrefillPeerNormRow row, const __nv_bfloat16* remote,
                                       cudaStream_t stream) {
    const auto pending = cudaGetLastError();
    if (pending != cudaSuccess)
        return pending;
    const auto with_residual =
        row.normalized != nullptr ? vector_rms<true, true, Peer> : vector_rms<true, false, Peer>;
    const auto without_residual =
        row.normalized != nullptr ? vector_rms<false, true, Peer> : vector_rms<false, false, Peer>;
    const auto kernel = Peer || row.residual != nullptr ? with_residual : without_residual;
    void* args[] = {
        static_cast<void*>(&row.branch),
        static_cast<void*>(&row.residual),
        static_cast<void*>(&row.gain),
        static_cast<void*>(&row.normalized),
        &row.activation,
        static_cast<void*>(&remote),
    };
    const auto submitted =
        cudaLaunchKernel(kernel, grouped_prefill_max_rows, block_threads, args, 0, stream);
    const auto recorded = cudaGetLastError();
    if (ops_sm100::terminal_cuda_error(recorded) && !ops_sm100::terminal_cuda_error(submitted)) {
        return recorded;
    }
    return submitted == cudaSuccess ? recorded : submitted;
}

}

bool decoder::aligned_prefill_peer_norm(const PrefillPeerNormRow& row) {
    return row.residual != nullptr && aligned_prefill_norm(row);
}

cudaError_t decoder::prefill_peer_rms_quantize(PrefillPeerNormRow row, const __nv_bfloat16* peer,
                                               cudaStream_t stream) {
    return launch_prefill_norm_vector<true>(row, peer, stream);
}

cudaError_t decoder::prefill_peer_rms_quantize_rows(PrefillPeerNormRow row, const Bf16* peer,
                                                    int rank, int rows, bool vector,
                                                    RmsQuantizeLaunch launch, cudaStream_t stream) {
    if (rows <= 0 || rows > grouped_prefill_max_rows || rank < 0 || rank > 1 ||
        !aligned_prefill_peer_norm(row) || peer == nullptr || !aligned(peer, alignof(uint4)) ||
        (!vector && row.normalized == nullptr) || (vector && rows != grouped_prefill_max_rows)) {
        return cudaErrorInvalidValue;
    }
    if (rank == 1)
        std::swap(row.branch, peer);
    if (vector)
        return launch_prefill_norm_vector<true>(row, peer, stream);
    using Launch = RmsQuantizeLaunch;
    const bool prefetch = launch == Launch::prefetch_decode_weights;
    void* args[]{
        static_cast<void*>(&row.branch),     static_cast<void*>(&peer),
        static_cast<void*>(&row.residual),   static_cast<void*>(&row.gain),
        static_cast<void*>(&row.normalized), &row.activation,
    };
    const auto kernel = [&] {
        if (launch == Launch::full_group_prefill && rows == grouped_prefill_max_rows)
            return prefill_peer_rms_kernel<true, false, false>;
        if (rows >= 2 && rows <= 32) {
            if (prefetch || (launch == Launch::packed_gate_up && rows == 32))
                return prefill_peer_rms_kernel<true, true, true>;
            return prefill_peer_rms_kernel<true, false, true>;
        }
        if (prefetch)
            return prefill_peer_rms_kernel<false, true, false>;
        return prefill_peer_rms_kernel<false, false, false>;
    }();
    return wide_verify_launch_status(
        cudaLaunchKernel(kernel, rows, block_threads, args, 0, stream));
}

std::optional<cudaError_t>
decoder::try_prefill_rms_quantize_vector(const __nv_bfloat16* branch, __nv_bfloat16* residual,
                                         const __nv_bfloat16* weight, __nv_bfloat16* normalized,
                                         TextFp8Activation activation, cudaStream_t stream) {
    const PrefillPeerNormRow row{branch, residual, weight, normalized, activation};
    if (!aligned_prefill_norm(row))
        return std::nullopt;
    cudaStreamCaptureStatus capture{};
    const auto query = cudaStreamIsCapturing(stream, &capture);
    if (query != cudaSuccess)
        return query;
    if (capture != cudaStreamCaptureStatusNone)
        return std::nullopt;
    return launch_prefill_norm_vector<false>(row, nullptr, stream);
}

cudaError_t
decoder::tensor_core_prefill_rms_quantize(const __nv_bfloat16* branch, __nv_bfloat16* residual,
                                          const __nv_bfloat16* weight, int width, int rows,
                                          __nv_bfloat16* normalized, TextFp8Activation activation,
                                          cudaStream_t stream, RmsQuantizeLaunch launch) {
    if (width != rms_hidden_width || !aligned(branch, alignof(uint4)) ||
        !aligned(residual, alignof(uint4)) || !aligned(weight, alignof(uint4))) {
        const auto status =
            text_rms_norm_rows(branch, residual, weight, width, rows, normalized, residual, stream);
        return status == cudaSuccess
                   ? text_quantize_fp8_rows(normalized, width, rows, activation, stream)
                   : status;
    }
    void* args[] = {
        static_cast<void*>(&branch),
        static_cast<void*>(&residual),
        static_cast<void*>(&weight),
        static_cast<void*>(&normalized),
        &activation,
    };
    const bool prefetch_weights = launch == RmsQuantizeLaunch::prefetch_decode_weights;
    if (launch == RmsQuantizeLaunch::full_group_prefill && rows == 4096 &&
        aligned(activation.values, alignof(uint2))) {
        const auto pending = cudaGetLastError();
        if (pending != cudaSuccess)
            return pending;
        const auto kernel = residual != nullptr ? prefill_rms_quantize<true, true, false, false>
                                                : prefill_rms_quantize<false, true, false, false>;
        const auto status = cudaLaunchKernel(kernel, rows, block_threads, args, 0, stream);
        const auto recorded = cudaGetLastError();
        return status == cudaSuccess ? recorded : status;
    }
    if (residual != nullptr && rows >= 2 && rows <= 32 &&
        aligned(activation.values, alignof(uint2))) {
        const bool early =
            prefetch_weights || (launch == RmsQuantizeLaunch::packed_gate_up && rows == 32);
        const auto kernel =
            early ? prefill_rms_quantize<true, true, true> : prefill_rms_quantize<true, true>;
        return cudaLaunchKernel(kernel, rows, block_threads, args, 0, stream);
    }
    if (prefetch_weights) {
        const auto kernel = residual != nullptr ? prefill_rms_quantize<true, false, true>
                                                : prefill_rms_quantize<false, false, true>;
        return cudaLaunchKernel(kernel, rows, block_threads, args, 0, stream);
    }
    const auto kernel =
        residual != nullptr ? prefill_rms_quantize<true> : prefill_rms_quantize<false>;
    return cudaLaunchKernel(kernel, rows, block_threads, args, 0, stream);
}

cudaError_t text_rms_norm(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                          const __nv_bfloat16* weight, int width, __nv_bfloat16* output,
                          __nv_bfloat16* residual_output, cudaStream_t stream) {
    if (branch == nullptr || weight == nullptr || output == nullptr || width <= 0 ||
        output == residual_output) {
        return cudaErrorInvalidValue;
    }
    if (width == rms_hidden_width && aligned(branch, alignof(uint4)) &&
        aligned(residual, alignof(uint4)) && aligned(weight, alignof(uint4))) {
        void* args[] = {
            static_cast<void*>(&branch),          static_cast<void*>(&residual),
            static_cast<void*>(&weight),          static_cast<void*>(&output),
            static_cast<void*>(&residual_output),
        };
        const bool store_residual = residual_output != nullptr;
        const auto with_residual = store_residual ? rms_norm_vector_kernel<true, true>
                                                  : rms_norm_vector_kernel<true, false>;
        const auto without_residual = store_residual ? rms_norm_vector_kernel<false, true>
                                                     : rms_norm_vector_kernel<false, false>;
        const auto kernel = residual != nullptr ? with_residual : without_residual;
        return cudaLaunchKernel(kernel, 1, block_threads, args, 0, stream);
    }
    void* args[] = {
        static_cast<void*>(&branch), static_cast<void*>(&residual),
        static_cast<void*>(&weight), &width,
        static_cast<void*>(&output), static_cast<void*>(&residual_output),
    };
    return cudaLaunchKernel(rms_norm_kernel<false>, 1, block_threads, args, 0, stream);
}

cudaError_t text_final_rms_bound(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                                 const __nv_bfloat16* weight, __nv_bfloat16* output,
                                 const TextModelStateRow* device_state, cudaStream_t stream) {
    void* args[] = {
        static_cast<void*>(&branch), static_cast<void*>(&residual),     static_cast<void*>(&weight),
        static_cast<void*>(&output), static_cast<void*>(&device_state),
    };
    return cudaLaunchKernel(final_rms_bound, 1, block_threads, args, 0, stream);
}

cudaError_t text_rms_norm_rows(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                               const __nv_bfloat16* weight, int width, int rows,
                               __nv_bfloat16* output, __nv_bfloat16* residual_output,
                               cudaStream_t stream) {
    if (branch == nullptr || weight == nullptr || output == nullptr || width <= 0 || rows <= 0 ||
        output == residual_output) {
        return cudaErrorInvalidValue;
    }
    void* args[] = {
        static_cast<void*>(&branch), static_cast<void*>(&residual),
        static_cast<void*>(&weight), &width,
        static_cast<void*>(&output), static_cast<void*>(&residual_output),
    };
    return cudaLaunchKernel(rms_norm_kernel<true>, rows, block_threads, args, 0, stream);
}

cudaError_t text_rms_norm_pair_rows(const __nv_bfloat16* first, const __nv_bfloat16* second,
                                    const __nv_bfloat16* first_weight,
                                    const __nv_bfloat16* second_weight, int width, int rows,
                                    __nv_bfloat16* output, cudaStream_t stream) {
    if (first == nullptr || second == nullptr || first_weight == nullptr ||
        second_weight == nullptr || output == nullptr || width <= 0 || rows <= 0) {
        return cudaErrorInvalidValue;
    }
    void* args[] = {
        static_cast<void*>(&first),
        static_cast<void*>(&second),
        static_cast<void*>(&first_weight),
        static_cast<void*>(&second_weight),
        &width,
        static_cast<void*>(&output),
    };
    return cudaLaunchKernel(rms_norm_pair_rows_kernel, dim3(rows, 2), block_threads, args, 0,
                            stream);
}

}
