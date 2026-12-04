#include "sglang/model_deepseek_v41/detail/mega_gate.h"

#include <cuda.h>
#include <cuda/ptx>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <tuple>

namespace sglang::deepseek_v41 {
namespace {

constexpr int hidden = 5120;
constexpr int columns = 128;
constexpr int rows_per_tile = 16;
constexpr int depth = 32;
constexpr int stages = 4;
constexpr int warp = 32;
constexpr int threads = 128;
constexpr int sms = 148;

struct Maps {
    CUtensorMap input;
    CUtensorMap weight;
};

struct Tile {
    int row;
    int expert;
    int split;
};

struct ScoreLayout {
    int rows;
    int splits;
};

struct TileAllocation {
    Tile origin;
    unsigned tmem;
};

struct alignas(512) Stage {
    __nv_bfloat16 weight[columns][depth];
    __nv_bfloat16 input[rows_per_tile][depth];
};

struct Barriers {
    unsigned long long load;
    unsigned long long mma;
};

constexpr int ceil_divide(int value, int divisor) {
    return (value + divisor - 1) / divisor;
}

int reference_tile(int rows, int workers) {
    constexpr int max_tile = 256;
    const int waves = ceil_divide(ceil_divide(rows, max_tile), workers);
    return std::min(max_tile, ceil_divide(rows, waves * workers * rows_per_tile) * rows_per_tile);
}

bool eligible(int rows, int cluster, int splits, int ctas, int waves) {
    if (ctas * 2 >= 64) {
        return true;
    }
    const int workers = sms / (ctas * 2);
    const int tile = reference_tile(rows, workers);
    if (cluster == 1 && splits != 8) {
        return ceil_divide(rows, tile * workers) > waves + 2;
    }
    return cluster != 2 || splits != 1 || waves != 1 || tile != reference_tile(rows, sms / ctas);
}

int split_count(const MegaGateInput& input) {
    const int rows = input.rows;
    std::tuple<int, int, int, int, int> best{};
    for (const int cluster : {1, 2}) {
        for (const int splits : {1, 2, 4, 8}) {
            if (cluster == 2 && splits == 8) {
                continue;
            }
            const int ctas = (input.experts / columns) * cluster * splits;
            const int workers = sms / ctas;
            const int tile = reference_tile(rows, workers);
            const int tiles = ceil_divide(rows, tile);
            const int waves = ceil_divide(tiles, workers);
            if (eligible(rows, cluster, splits, ctas, waves)) {
                best = std::max(best, std::tuple{std::min(tile / cluster, 56),
                                                 std::min(workers, tiles) * ctas, cluster, -splits,
                                                 -waves});
            }
        }
    }
    return -std::get<3>(best);
}

__device__ unsigned smem(const void* pointer) {
    return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}

__device__ void initialize(const Barriers& barrier) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                 "mbarrier.init.shared::cta.b64 [%1], 1;" ::"r"(smem(&barrier.load)),
                 "r"(smem(&barrier.mma))
                 : "memory");
}

__device__ void wait_for(const unsigned long long* barrier, int phase) {
    asm volatile("{ .reg .pred done;\n"
                 "WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra.uni WAIT; }" ::"r"(smem(barrier)),
                 "r"(phase)
                 : "memory");
}

__device__ void load(Stage& stage, const Maps& maps, Tile origin, int k, const Barriers& barriers) {
    constexpr auto bytes = static_cast<unsigned>(sizeof(Stage));
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%2], [%3, {%4, %5}], [%0];\n"
                 "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%6], [%7, {%4, %8}], [%0];" ::"r"(smem(&barriers.load)),
                 "r"(bytes), "r"(smem(stage.weight)), "l"(&maps.weight), "r"(k), "r"(origin.expert),
                 "r"(smem(stage.input)), "l"(&maps.input), "r"(origin.row)
                 : "memory");
}

__device__ uint64_t descriptor(const void* pointer) {
    constexpr uint64_t layout = (uint64_t{4} << 61) | (uint64_t{1} << 46);
    constexpr uint64_t stride = (uint64_t{8} * depth * sizeof(__nv_bfloat16) / 16) << 32;
    constexpr uint64_t leading = uint64_t{1} << 16;
    return layout | stride | leading | (smem(pointer) / 16);
}

__device__ void multiply(Stage& stage, unsigned tmem, bool accumulate, const Barriers& barriers) {
    constexpr int fragment = 16;
    constexpr unsigned shape = ((columns / 16U) << 24) | ((rows_per_tile / 8U) << 17);
    constexpr unsigned formats = (1U << 4) | (1U << 7) | (1U << 10);
#pragma unroll
    for (int k = 0; k < depth; k += fragment) {
        asm volatile("{ .reg .pred add; setp.ne.u32 add, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, add; }" ::"r"(tmem),
                     "l"(descriptor(stage.weight[0] + k)), "l"(descriptor(stage.input[0] + k)),
                     "r"(shape | formats), "r"(static_cast<unsigned>(accumulate || k != 0))
                     : "memory");
    }
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(smem(&barriers.mma))
        : "memory");
}

__device__ void run(Stage (&buffers)[stages], const Barriers (&barriers)[stages], const Maps& maps,
                    TileAllocation tile, ScoreLayout layout) {
    const int count = hidden / (layout.splits * depth);
    const int start = tile.origin.split * count * depth;
#pragma unroll
    for (int i = 0; i < stages; ++i) {
        load(buffers[i], maps, tile.origin, start + (i * depth), barriers[i]);
    }
    for (int i = 0; i < count; ++i) {
        const int slot = i % stages;
        const int phase = (i / stages) % 2;
        wait_for(&barriers[slot].load, phase);
        multiply(buffers[slot], tile.tmem, i != 0, barriers[slot]);
        const int following = i + stages;
        if (following < count) {
            wait_for(&barriers[slot].mma, phase);
            load(buffers[slot], maps, tile.origin, start + (following * depth), barriers[slot]);
        }
    }
#pragma unroll
    for (const auto& barrier : barriers) {
        wait_for(&barrier.mma, ((count / stages) - 1) % 2);
    }
}

constexpr int natural_splits = 8;

__device__ void run_natural(Stage (&buffers)[stages], const Barriers (&barriers)[stages],
                            const Maps& maps, TileAllocation tile) {
    constexpr int count = hidden / (natural_splits * depth);
    const int start = tile.origin.split * count * depth;
    if (threadIdx.x == 0) {
        for (int i = 0; i < count; ++i) {
            const int slot = i % stages;
            if (i >= stages) {
                wait_for(&barriers[slot].mma, ((i / stages) - 1) % 2);
            }
            load(buffers[slot], maps, tile.origin, start + (i * depth), barriers[slot]);
        }
    } else if (threadIdx.x == warp) {
        for (int i = 0; i < count; ++i) {
            const int slot = i % stages;
            wait_for(&barriers[slot].load, (i / stages) % 2);
            multiply(buffers[slot], tile.tmem, i != 0, barriers[slot]);
        }
        for (const auto& barrier : barriers) {
            wait_for(&barrier.mma, ((count / stages) - 1) % 2);
        }
    }
}

__device__ void store(float* scores, TileAllocation tile, ScoreLayout layout) {
    unsigned values[rows_per_tile];
    const auto address = tile.tmem + ((threadIdx.x / warp) << 21);
    cuda::ptx::tcgen05_ld_32x32b(values, address);
    cuda::ptx::tcgen05_wait_ld();
    const auto row_count = min(rows_per_tile, layout.rows - tile.origin.row);
    const size_t expert_count = static_cast<size_t>(gridDim.x) * columns;
    const size_t expert = tile.origin.expert + threadIdx.x;
#pragma unroll
    for (int i = 0; i < rows_per_tile; ++i) {
        if (i < row_count) {
            const auto row =
                (static_cast<size_t>(tile.origin.row + i) * layout.splits) + tile.origin.split;
            scores[(row * expert_count) + expert] = __uint_as_float(values[i]);
        }
    }
}

template <bool Natural = false>
__global__ __launch_bounds__(threads) void gate_scores(const __grid_constant__ Maps maps,
                                                       float* scores, ScoreLayout layout) {
    const Tile tile{
        static_cast<int>(blockIdx.y) * rows_per_tile,
        static_cast<int>(blockIdx.x) * columns,
        static_cast<int>(blockIdx.z),
    };
    __shared__ Stage buffers[stages];
    __shared__ Barriers barriers[stages];
    __shared__ unsigned tmem;
    constexpr int allocation = 32;
    if (threadIdx.x == 0) {
        for (const auto& barrier : barriers) {
            initialize(barrier);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (threadIdx.x < warp) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &tmem, allocation);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    __syncthreads();
    if constexpr (Natural) {
        run_natural(buffers, barriers, maps, {tile, tmem});
    } else if (threadIdx.x == 0) {
        run(buffers, barriers, maps, {tile, tmem}, layout);
    }
    cuda::ptx::tcgen05_fence_before_thread_sync();
    __syncthreads();
    cuda::ptx::tcgen05_fence_after_thread_sync();
    store(scores, {tile, tmem}, layout);
    __syncthreads();
    if (threadIdx.x < warp) {
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, tmem, allocation);
    }
}

struct Candidate {
    float score;
    int expert;
};

struct SelectionInput {
    const float* scores;
    const float* bias;
    const float* image_bias;
    const uint16_t* image_mask;
    int splits;
};

__device__ Candidate best(Candidate a, Candidate b) {
    return b.score > a.score || (b.score == a.score && b.expert < a.expert) ? b : a;
}

template <int Experts, int TopK>
__global__ void gate_select(SelectionInput input, MegaGateOutput output) {
    constexpr unsigned lanes = 0xffffffffU;
    constexpr int per_lane = Experts / warp;
    const auto row = static_cast<int>(blockIdx.x);
    const auto lane = static_cast<int>(threadIdx.x);
    const auto* source = input.scores + (static_cast<size_t>(row) * Experts * input.splits);
    const auto* bias =
        input.image_mask != nullptr && input.image_mask[row] != 0 ? input.image_bias : input.bias;
    float unbiased[per_lane];
    float biased[per_lane];
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        const int expert = (i * warp) + lane;
        float value = source[expert];
        for (int split = 1; split < input.splits; ++split) {
            value += source[(split * Experts) + expert];
        }
        unbiased[i] = sqrtf(value > 20.F ? value : log1pf(expf(value)));
        biased[i] = unbiased[i] + bias[expert];
    }
    float selected = 0.F;
#pragma unroll
    for (int slot = 0; slot < TopK; ++slot) {
        Candidate candidate{-CUDART_INF_F, Experts};
#pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            candidate = best(candidate, {biased[i], (i * warp) + lane});
        }
        for (int distance = warp / 2; distance != 0; distance /= 2) {
            const Candidate peer{
                __shfl_xor_sync(lanes, candidate.score, distance),
                __shfl_xor_sync(lanes, candidate.expert, distance),
            };
            candidate = best(candidate, peer);
        }
        const int expert = min(candidate.expert, Experts - 1);
        const int owner = expert % warp;
        const int part = expert / warp;
        const float weight = __shfl_sync(lanes, unbiased[part], owner);
        if (lane == slot) {
            output.ids[(row * TopK) + slot] = expert;
            selected = weight;
        }
        if (lane == owner) {
            biased[part] = -CUDART_INF_F;
        }
    }
    float sum = selected;
    for (int distance = 4; distance != 0; distance /= 2) {
        sum += __shfl_xor_sync(lanes, sum, distance);
    }
    if (lane < TopK) {
        output.weights[(row * TopK) + lane] = (selected / (sum + 1.e-20F)) * 1.5F;
    }
}

constexpr int natural_experts = 384;
constexpr int natural_top_k = 6;
constexpr unsigned full_warp = 0xffffffffU;

struct RankedExpert {
    unsigned key;
    int expert;
    float weight;
};

__device__ unsigned score_key(float score) {
    const unsigned bits = __float_as_uint(score == 0.F ? 0.F : score);
    return bits ^ ((bits & 0x80000000U) != 0 ? full_warp : 0x80000000U);
}

__device__ int best_expert(RankedExpert local) {
    const unsigned maximum = __reduce_max_sync(full_warp, local.key);
    return __reduce_min_sync(full_warp, local.key == maximum ? local.expert : natural_experts);
}

__device__ __forceinline__ RankedExpert rank_expert(const float* source, int expert,
                                                    const float* bias) {
    float value = source[expert];
#pragma unroll
    for (int split = 1; split < natural_splits; ++split) {
        value += source[(split * natural_experts) + expert];
    }
    const float weight = sqrtf(value > 20.F ? value : log1pf(expf(value)));
    const float score = weight + bias[expert];
    return {isnan(score) ? 0U : score_key(score), expert, weight};
}

__device__ __forceinline__ bool wins_finalist(int expert, RankedExpert local, int lane) {
    return local.expert == expert && (expert != natural_experts || lane == 0);
}

__device__ __forceinline__ float select_finalists(RankedExpert local, MegaGateOutput output,
                                                  int lane, RankedExpert inactive, int row) {
    float selected = 0.F;
#pragma unroll
    for (int slot = 0; slot < natural_top_k; ++slot) {
        const int expert = best_expert(local);
        const int owner = __reduce_min_sync(full_warp, local.expert == expert ? lane : warp);
        const float weight = __shfl_sync(full_warp, local.weight, owner);
        if (lane == slot) {
            output.ids[(row * natural_top_k) + slot] = min(expert, natural_experts - 1);
            selected = weight;
        }
        if (lane == owner) {
            local = inactive;
        }
    }
    return selected;
}

__global__ __launch_bounds__(threads) void gate_select_natural(SelectionInput input,
                                                               MegaGateOutput output) {
    constexpr int per_thread = natural_experts / threads;
    constexpr int finalists_count = (threads / warp) * natural_top_k;
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % warp;
    const int group = thread / warp;
    const int row = static_cast<int>(blockIdx.x);
    const auto* source =
        input.scores + (static_cast<size_t>(row) * natural_experts * natural_splits);
    const auto* bias =
        input.image_mask != nullptr && input.image_mask[row] != 0 ? input.image_bias : input.bias;
    constexpr RankedExpert inactive{0, natural_experts, 0.F};
    RankedExpert candidates[per_thread];
#pragma unroll
    for (int i = 0; i < per_thread; ++i) {
        candidates[i] = rank_expert(source, (i * threads) + thread, bias);
    }

    __shared__ RankedExpert finalists[finalists_count];
#pragma unroll
    for (int slot = 0; slot < natural_top_k; ++slot) {
        RankedExpert local = inactive;
#pragma unroll
        for (const RankedExpert candidate : candidates) {
            if (candidate.key > local.key) {
                local = candidate;
            }
        }
        const int expert = best_expert(local);
        if (wins_finalist(expert, local, lane)) {
            finalists[(group * natural_top_k) + slot] = local;
#pragma unroll
            for (auto& candidate : candidates) {
                if (candidate.expert == expert) {
                    candidate = inactive;
                }
            }
        }
    }
    __syncthreads();

    if (group != 0) {
        return;
    }
    RankedExpert local = lane < finalists_count ? finalists[lane] : inactive;
    const float selected = select_finalists(local, output, lane, inactive, row);
    float sum = selected;
    for (int distance = 4; distance != 0; distance /= 2) {
        sum += __shfl_xor_sync(full_warp, sum, distance);
    }
    if (lane < natural_top_k) {
        output.weights[(row * natural_top_k) + lane] = (selected / (sum + 1.e-20F)) * 1.5F;
    }
}

struct TensorTile {
    int rows;
    int tile_rows;
};

CUtensorMap map(const void* data, TensorTile shape) {
    static const auto encoder = [] {
        void* entry = nullptr;
        check_cuda(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000,
                                                    cudaEnableDefault, nullptr),
                   "Resolve DeepSeek gate tensor encoding");
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
    }();
    CUtensorMap output{};
    const cuuint64_t dimensions[]{hidden, static_cast<cuuint64_t>(shape.rows)};
    const cuuint64_t strides[]{hidden * sizeof(__nv_bfloat16)};
    const cuuint32_t tile[]{depth, static_cast<cuuint32_t>(shape.tile_rows)};
    const cuuint32_t units[]{1, 1};
    const auto address = reinterpret_cast<CUdeviceptr>(data);
    if (encoder(&output, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(address),
                dimensions, strides, tile, units, CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        check_cuda(cudaErrorInvalidValue, "Encode DeepSeek gate tensor map");
    }
    return output;
}
}

size_t target_mega_gate_scratch_bytes(int max_rows) {
    MegaGateInput input{};
    input.experts = 384;
    int slots = 0;
    for (input.rows = 17; input.rows <= max_rows; ++input.rows)
        slots = std::max(slots, input.rows * split_count(input));
    return static_cast<size_t>(slots) * input.experts * sizeof(float);
}

void launch_mega_gate(const MegaGateInput& input, MegaGateOutput output, DeviceBuffer& scores) {
    const int splits = split_count(input);
    const bool natural = input.experts == natural_experts && input.rows >= 48 && input.rows <= 96 &&
                         splits == natural_splits;
    scores.reserve(input.device,
                   static_cast<size_t>(input.rows) * input.experts * splits * sizeof(float));
    const Maps maps{
        map(input.activations, {input.rows, rows_per_tile}),
        map(input.weight, {input.experts, columns}),
    };
    const dim3 grid(input.experts / columns, ceil_divide(input.rows, rows_per_tile), splits);
    auto* values = static_cast<float*>(scores.data());
    if (natural) {
        gate_scores<true><<<grid, threads, 0, input.stream>>>(maps, values, {input.rows, splits});
    } else {
        gate_scores<><<<grid, threads, 0, input.stream>>>(maps, values, {input.rows, splits});
    }
    check_cuda(cudaGetLastError(), "Project DeepSeek routing scores");
    const SelectionInput selection{values, input.bias, input.image_bias, input.image_mask, splits};
    if (natural) {
        gate_select_natural<<<input.rows, threads, 0, input.stream>>>(selection, output);
    } else if (input.experts == 384) {
        gate_select<384, 6><<<input.rows, warp, 0, input.stream>>>(selection, output);
    } else {
        gate_select<128, 3><<<input.rows, warp, 0, input.stream>>>(selection, output);
    }
    check_cuda(cudaGetLastError(), "Select DeepSeek routed experts");
}
}
