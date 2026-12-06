#include "sglang/model_deepseek_v41/detail/dspark/device_verifier.h"

#include "sglang/model_deepseek_v41/checkpoint.h"

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda/functional>
#include <math_constants.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int32_t threads = 256;
constexpr int32_t partitions = (vocabulary + threads - 1) / threads;
using FloatReduce = cub::BlockReduce<float, threads>;
using MassReduce = cub::BlockReduce<double, threads>;
using TokenReduce = cub::BlockReduce<int32_t, threads>;
using MassScan = cub::BlockScan<double, threads>;

__device__ int32_t proposal_count(const DeviceVerification& wave) {
    return wave.geometry == nullptr ? wave.proposal_count : wave.geometry->proposal_count;
}

__device__ bool is_active(const DeviceVerification& wave, int32_t lane) {
    return wave.geometry == nullptr || lane < wave.geometry->active;
}

__device__ const float* proposal_weights(const DeviceVerification& wave, int32_t row,
                                         int32_t step) {
    return wave.proposal_weights +
           (((static_cast<int64_t>(step) * proposal_count(wave)) + row) * vocabulary);
}

__device__ float* target_weights(const DeviceVerification& wave, int32_t offset, int32_t step) {
    auto* logits = wave.geometry == nullptr ? wave.target_logits : wave.geometry->target_logits;
    return logits + ((static_cast<int64_t>(offset) + step) * vocabulary);
}

__global__ void normalize(const DeviceVerification wave) {
    const auto lane = static_cast<int32_t>(blockIdx.x);
    if (!is_active(wave, lane)) {
        return;
    }
    const auto step = static_cast<int32_t>(blockIdx.y);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    const auto& input = wave.items[lane];
    const float* proposal =
        step < draft_block_size ? proposal_weights(wave, input.item.proposal_row, step) : nullptr;
    float* target = target_weights(wave, input.item.score_offset, step);
    __shared__ FloatReduce::TempStorage max_scratch;
    __shared__ MassReduce::TempStorage sum_scratch;
    __shared__ double normalization;
    __shared__ float maximum;
    float local_max = -CUDART_INF_F;
    for (int32_t token = thread; token < vocabulary; token += threads) {
        local_max = fmaxf(local_max, target[token]);
    }
    const float row_max = FloatReduce(max_scratch).Reduce(local_max, cuda::maximum<>{});
    if (thread == 0) {
        maximum = row_max;
    }
    __syncthreads();

    double sum = 0.0;
    double draft_sum = 0.0;
    for (int32_t token = thread; token < vocabulary; token += threads) {
        const auto weight = static_cast<float>(exp(static_cast<double>(target[token]) - maximum));
        target[token] = weight;
        sum += weight;
        if (proposal != nullptr) {
            draft_sum += proposal[token];
        }
    }
    const double total = MassReduce(sum_scratch).Sum(sum);
    if (thread == 0) {
        normalization = total;
    }
    __syncthreads();
    auto& row = wave.rows[(lane * (draft_block_size + 1)) + step];
    if (!isfinite(normalization) || normalization <= 0.0) {
        if (thread == 0) {
            row.target_mass = 0.0;
            row.proposal_inverse_mass = 0.0;
        }
        return;
    }
    const double draft_mass = MassReduce(sum_scratch).Sum(draft_sum);
    if (thread == 0) {
        row.proposal_inverse_mass =
            draft_mass > 0.0 && isfinite(draft_mass) ? 1.0 / draft_mass : 0.0;
    }
    sum = 0.0;
    for (int32_t token = thread; token < vocabulary; token += threads) {
        const auto weight = static_cast<float>(target[token] / normalization);
        target[token] = weight;
        sum += weight;
    }
    __syncthreads();
    const double mass = MassReduce(sum_scratch).Sum(sum);
    if (thread == 0) {
        row.target_mass = mass;
    }
}

constexpr int32_t tiled_normalization_lanes = 16;
constexpr int32_t normalization_tile = 2048;

__device__ VerificationRow& normalization_row(const DeviceVerification& wave, int32_t lane,
                                              int32_t step) {
    return wave.rows[(lane * (draft_block_size + 1)) + step];
}

__global__ void normalization_max(const DeviceVerification wave) {
    const auto lane = static_cast<int32_t>(blockIdx.x);
    if (!is_active(wave, lane)) {
        return;
    }
    const auto step = static_cast<int32_t>(blockIdx.y);
    const auto* target = target_weights(wave, wave.items[lane].item.score_offset, step);
    __shared__ FloatReduce::TempStorage scratch;
    float local_max = -CUDART_INF_F;
    for (auto token = static_cast<int32_t>(threadIdx.x); token < vocabulary; token += threads) {
        local_max = fmaxf(local_max, target[token]);
    }
    const float row_max = FloatReduce(scratch).Reduce(local_max, cuda::maximum<>{});
    if (threadIdx.x == 0) {
        normalization_row(wave, lane, step).target_mass = row_max;
    }
}

template <bool exponentiate> __global__ void normalization_weights(const DeviceVerification wave) {
    const auto lane = static_cast<int32_t>(blockIdx.x);
    if (!is_active(wave, lane)) {
        return;
    }
    const auto step = static_cast<int32_t>(blockIdx.y);
    const double mass = normalization_row(wave, lane, step).target_mass;
    if constexpr (!exponentiate) {
        if (mass <= 0.0) {
            return;
        }
    }
    auto* target = target_weights(wave, wave.items[lane].item.score_offset, step);
    const auto first = static_cast<int32_t>(blockIdx.z) * normalization_tile;
    const auto end = min(first + normalization_tile, vocabulary);
    for (int32_t token = first + static_cast<int32_t>(threadIdx.x); token < end; token += threads) {
        if constexpr (exponentiate) {
            target[token] = static_cast<float>(exp(static_cast<double>(target[token]) - mass));
        } else {
            target[token] = static_cast<float>(target[token] / mass);
        }
    }
}

struct MassSums {
    double target;
    double draft;
};

__device__ __forceinline__ void store_normalization_mass(VerificationRow& row, MassSums mass,
                                                         MassReduce::TempStorage& scratch,
                                                         double& normalization) {
    if (threadIdx.x == 0) {
        normalization = isfinite(mass.target) && mass.target > 0.0 ? mass.target : 0.0;
        row.target_mass = normalization;
    }
    __syncthreads();
    if (normalization == 0.0) {
        if (threadIdx.x == 0) {
            row.proposal_inverse_mass = 0.0;
        }
        return;
    }
    const double draft_mass = MassReduce(scratch).Sum(mass.draft);
    if (threadIdx.x == 0) {
        row.proposal_inverse_mass =
            isfinite(draft_mass) && draft_mass > 0.0 ? 1.0 / draft_mass : 0.0;
    }
}

template <bool final> __global__ void normalization_mass(const DeviceVerification wave) {
    const auto lane = static_cast<int32_t>(blockIdx.x);
    if (!is_active(wave, lane)) {
        return;
    }
    const auto step = static_cast<int32_t>(blockIdx.y);
    auto& row = normalization_row(wave, lane, step);
    if constexpr (final) {
        if (row.target_mass <= 0.0) {
            return;
        }
    }
    const auto& item = wave.items[lane].item;
    const auto* target = target_weights(wave, item.score_offset, step);
    const float* proposal = nullptr;
    if constexpr (!final) {
        if (step < draft_block_size) {
            proposal = proposal_weights(wave, item.proposal_row, step);
        }
    }
    __shared__ MassReduce::TempStorage scratch;
    double sum = 0.0;
    double draft_sum = 0.0;
    for (auto token = static_cast<int32_t>(threadIdx.x); token < vocabulary; token += threads) {
        sum += target[token];
        if constexpr (!final) {
            if (proposal != nullptr) {
                draft_sum += proposal[token];
            }
        }
    }
    const double mass = MassReduce(scratch).Sum(sum);
    if constexpr (final) {
        if (threadIdx.x == 0) {
            row.target_mass = mass;
        }
    } else {
        __shared__ double normalization;
        store_normalization_mass(row, {mass, draft_sum}, scratch, normalization);
    }
}

cudaError_t normalize_tiled(const DeviceVerification& wave, uint32_t blocks, cudaStream_t stream) {
    const dim3 rows(blocks, draft_block_size + 1);
    const dim3 tiles(blocks, draft_block_size + 1,
                     (vocabulary + normalization_tile - 1) / normalization_tile);
    normalization_max<<<rows, threads, 0, stream>>>(wave);
    normalization_weights<true><<<tiles, threads, 0, stream>>>(wave);
    normalization_mass<false><<<rows, threads, 0, stream>>>(wave);
    normalization_weights<false><<<tiles, threads, 0, stream>>>(wave);
    normalization_mass<true><<<rows, threads, 0, stream>>>(wave);
    return cudaGetLastError();
}

struct ResidualDistribution {
    const float* target;
    const float* proposal;
    double target_inverse;
    double proposal_inverse;
    double prefix;
};

__device__ double residual(const ResidualDistribution& distribution, int32_t token) {
    const double p = distribution.target[token] * distribution.target_inverse;
    const double q = distribution.proposal[token] * distribution.proposal_inverse;
    return fmax(__dsub_rn(__dmul_rn(distribution.prefix, p), q), 0.0);
}

__global__ void evaluate_prefix(const DeviceVerification wave) {
    const auto lane = static_cast<int32_t>(blockIdx.x);
    if (!is_active(wave, lane)) {
        return;
    }
    const auto length = static_cast<int32_t>(blockIdx.y) + 1;
    if (length < 1 || length > draft_block_size) {
        __builtin_unreachable();
    }
    const auto thread = static_cast<int32_t>(threadIdx.x);
    const auto& input = wave.items[lane];
    auto* rows = wave.rows + (static_cast<int64_t>(lane) * (draft_block_size + 1));
    const auto proposal_row = input.item.proposal_row;
    const auto score_offset = input.item.score_offset;
    __shared__ MassReduce::TempStorage scratch;
    __shared__ double prefix;
    if (thread == 0) {
        double capped = 1.0;
        for (int32_t step = 0; step < length; ++step) {
            const int32_t token = wave.tokens[(step * proposal_count(wave)) + proposal_row];
            const double q = proposal_weights(wave, proposal_row, step)[token] *
                             rows[step].proposal_inverse_mass;
            const double p =
                target_weights(wave, score_offset, step)[token] * (1.0 / rows[step].target_mass);
            capped = fmin(capped * (p / q), 1.0);
        }
        prefix = capped;
        rows[length].prefix = capped;
    }
    __syncthreads();
    const double uniform = input.uniform[length - 1];
    if (length == draft_block_size) {
        if (thread == 0) {
            rows[length].accepted = uniform <= prefix;
        }
        return;
    }
    const ResidualDistribution distribution{
        .target = target_weights(wave, score_offset, length),
        .proposal = proposal_weights(wave, proposal_row, length),
        .target_inverse = 1.0 / rows[length].target_mass,
        .proposal_inverse = rows[length].proposal_inverse_mass,
        .prefix = prefix,
    };
    double subtotal = 0.0;
    for (int32_t token = thread; token < vocabulary; token += threads) {
        subtotal += residual(distribution, token);
    }
    const double mass = MassReduce(scratch).Sum(subtotal);
    if (thread == 0) {
        const double denominator = mass + (1.0 - prefix);
        rows[length].accepted = denominator == 0.0 || uniform <= mass / denominator;
    }
}

__device__ int32_t draw_token(const ResidualDistribution& distribution, double uniform) {
    const auto thread = static_cast<int32_t>(threadIdx.x);
    const int32_t first = thread * partitions;
    const int32_t end = min(first + partitions, vocabulary);
    if (thread < 0 || thread >= threads) {
        __builtin_unreachable();
    }
    __shared__ MassScan::TempStorage scan_scratch;
    __shared__ TokenReduce::TempStorage token_scratch;
    __shared__ double cutoffs[threads];
    __shared__ int32_t stripe;
    double subtotal = 0.0;
    for (int32_t token = first; token < end; ++token) {
        subtotal += distribution.proposal == nullptr ? distribution.target[token]
                                                     : residual(distribution, token);
    }
    MassScan(scan_scratch).InclusiveSum(subtotal, cutoffs[thread]);
    __syncthreads();
    const double mass = cutoffs[threads - 1];
    const double threshold = fmin(uniform * mass, nextafter(mass, 0.0));
    const int32_t candidate = subtotal > 0.0 && threshold < cutoffs[thread] ? thread : threads;
    const int32_t winner = TokenReduce(token_scratch).Reduce(candidate, cuda::minimum<>{});
    if (thread == 0) {
        stripe = winner;
    }
    __syncthreads();
    if (thread != stripe) {
        return -1;
    }
    const double start = thread == 0 ? 0.0 : cutoffs[thread - 1];
    const double local_threshold = fmin(threshold - start, nextafter(subtotal, 0.0));
    double cumulative = 0.0;
    for (int32_t token = first; token < end; ++token) {
        const double weight = distribution.proposal == nullptr ? distribution.target[token]
                                                               : residual(distribution, token);
        cumulative += weight;
        if (weight > 0.0 && cumulative > local_threshold) {
            return token;
        }
    }
    return -1;
}

__global__ __launch_bounds__(threads) void select_token(const DeviceVerification wave) {
    const auto lane = static_cast<int32_t>(blockIdx.x);
    if (!is_active(wave, lane)) {
        return;
    }
    const auto& input = wave.items[lane];
    const auto* rows = wave.rows + (static_cast<int64_t>(lane) * (draft_block_size + 1));
    if (threadIdx.x == 0) {
        wave.results[lane] = {{0, -1}, input.random};
    }
    int32_t accepted = 0;
    for (int32_t step = 0; step <= draft_block_size; ++step) {
        if (rows[step].target_mass <= 0.0 ||
            (step < draft_block_size && rows[step].proposal_inverse_mass <= 0.0)) {
            return;
        }
        if (step > 0 && rows[step].accepted) {
            accepted = step;
        }
    }
    __syncthreads();
    const auto& chosen = rows[accepted];
    const ResidualDistribution distribution{
        .target = target_weights(wave, input.item.score_offset, accepted),
        .proposal = accepted < draft_block_size
                        ? proposal_weights(wave, input.item.proposal_row, accepted)
                        : nullptr,
        .target_inverse = 1.0 / chosen.target_mass,
        .proposal_inverse = chosen.proposal_inverse_mass,
        .prefix = accepted == 0 ? 1.0 : chosen.prefix,
    };
    const int32_t token = draw_token(distribution, input.uniform[draft_block_size]);
    if (token >= 0) {
        wave.results[lane] = {{accepted, token}, input.random};
    }
}

}

cudaError_t draft_verify_device(const DeviceVerification& wave, int32_t count,
                                cudaStream_t stream) {
    const auto blocks = static_cast<uint32_t>(count);
    cudaError_t normalization = cudaSuccess;
    if (count <= tiled_normalization_lanes) {
        normalization = normalize_tiled(wave, blocks, stream);
    } else {
        normalize<<<dim3(blocks, draft_block_size + 1), threads, 0, stream>>>(wave);
        normalization = cudaGetLastError();
    }
    if (normalization != cudaSuccess) {
        return normalization;
    }
    evaluate_prefix<<<dim3(blocks, draft_block_size), threads, 0, stream>>>(wave);
    if (const auto result = cudaGetLastError(); result != cudaSuccess) {
        return result;
    }
    select_token<<<blocks, threads, 0, stream>>>(wave);
    return cudaGetLastError();
}

}
