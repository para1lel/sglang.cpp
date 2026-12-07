#include "sglang/model_deepseek_v41/core.h"
#include <cuda.h>
#include <cuda/ptx>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <tuple>
namespace sglang::deepseek_v41 {
namespace {
constexpr int hidden = 5120, columns = 128, rows_per_tile = 16, depth = 32, stages = 4, warp = 32,
              threads = 128, sms = 148, target_experts = 384, draft_experts = 128;
constexpr unsigned full_warp = 0xffffffffU;
struct Maps {
    CUtensorMap input, weight;
};
struct Tile {
    int row, expert, split;
};
struct ScoreLayout {
    int rows, splits;
};
struct alignas(512) Stage {
    __nv_bfloat16 weight[columns][depth], input[rows_per_tile][depth];
};
struct Barriers {
    unsigned long long load, mma;
};
struct SelectionInput {
    const float *scores, *bias, *image_bias;
    const uint16_t* image_mask;
    int splits;
};
struct RankedExpert {
    unsigned key;
    int expert;
    float weight;
};
constexpr int ceil_div(int v, int d) {
    return (v + d - 1) / d;
}
int ref_tile(int rows, int workers) {
    constexpr int max_tile = 256;
    const int waves = ceil_div(ceil_div(rows, max_tile), workers);
    return std::min(max_tile, ceil_div(rows, waves * workers * rows_per_tile) * rows_per_tile);
}
int split_count(int rows, bool is_target) {
    const int experts = is_target ? target_experts : draft_experts;
    std::tuple<int, int, int, int, int> best{};
    for (const int cluster : {1, 2}) {
        for (const int splits : {1, 2, 4, 8}) {
            if (cluster == 2 && splits == 8)
                continue;
            const int ctas = (experts / columns) * cluster * splits;
            const int workers = sms / ctas;
            const int tile = ref_tile(rows, workers);
            const int tiles = ceil_div(rows, tile);
            const int waves = ceil_div(tiles, workers);
            bool ok = ctas * 2 >= 64;
            if (!ok) {
                const int w2 = sms / (ctas * 2);
                const int t2 = ref_tile(rows, w2);
                ok = cluster == 1 && splits != 8
                         ? ceil_div(rows, t2 * w2) > waves + 2
                         : cluster != 2 || splits != 1 || waves != 1 || t2 != tile;
            }
            if (ok)
                best = std::max(best, std::tuple{std::min(tile / cluster, 56),
                                                 std::min(workers, tiles) * ctas, cluster, -splits,
                                                 -waves});
        }
    }
    return -std::get<3>(best);
}
__device__ unsigned smem(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ void wait_for(const unsigned long long* b, int phase) {
    asm volatile("{ .reg .pred done;\n"
                 "WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra.uni WAIT; }" ::"r"(smem(b)),
                 "r"(phase)
                 : "memory");
}
__device__ uint64_t descriptor(const void* p) {
    constexpr uint64_t layout = (uint64_t{4} << 61) | (uint64_t{1} << 46);
    constexpr uint64_t stride = (uint64_t{8} * depth * sizeof(__nv_bfloat16) / 16) << 32;
    return layout | stride | (uint64_t{1} << 16) | (smem(p) / 16);
}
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
    if (threadIdx.x == 0) {
        for (const auto& b : barriers) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                         "mbarrier.init.shared::cta.b64 [%1], 1;" ::"r"(smem(&b.load)),
                         "r"(smem(&b.mma))
                         : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (threadIdx.x < warp) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &tmem, 32);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    __syncthreads();
    const int count = hidden / (layout.splits * depth);
    const int start = tile.split * count * depth;
    if (threadIdx.x == 0) {
        constexpr auto bytes = static_cast<unsigned>(sizeof(Stage));
        for (int i = 0; i < count; ++i) {
            const int s = i % stages;
            const int k = start + (i * depth);
            if (i >= stages)
                wait_for(&barriers[s].mma, ((i / stages) - 1) % 2);
            asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                         "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                         "[%2], [%3, {%4, %5}], [%0];\n"
                         "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                         "[%6], [%7, {%4, %8}], [%0];" ::"r"(smem(&barriers[s].load)),
                         "r"(bytes), "r"(smem(buffers[s].weight)), "l"(&maps.weight), "r"(k),
                         "r"(tile.expert), "r"(smem(buffers[s].input)), "l"(&maps.input),
                         "r"(tile.row)
                         : "memory");
        }
    } else if (threadIdx.x == warp) {
        constexpr unsigned desc = ((columns / 16U) << 24) | ((rows_per_tile / 8U) << 17) |
                                  (1U << 4) | (1U << 7) | (1U << 10);
        for (int i = 0; i < count; ++i) {
            const int s = i % stages;
            wait_for(&barriers[s].load, (i / stages) % 2);
#pragma unroll
            for (int k = 0; k < depth; k += 16) {
                asm volatile(
                    "{ .reg .pred add; setp.ne.u32 add, %4, 0;\n"
                    "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, add; }" ::"r"(tmem),
                    "l"(descriptor(buffers[s].weight[0] + k)),
                    "l"(descriptor(buffers[s].input[0] + k)), "r"(desc),
                    "r"(static_cast<unsigned>(i != 0 || k != 0))
                    : "memory");
            }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(
                             smem(&barriers[s].mma))
                         : "memory");
        }
        for (const auto& b : barriers)
            wait_for(&b.mma, ((count / stages) - 1) % 2);
    }
    cuda::ptx::tcgen05_fence_before_thread_sync();
    __syncthreads();
    cuda::ptx::tcgen05_fence_after_thread_sync();
    unsigned vals[rows_per_tile];
    cuda::ptx::tcgen05_ld_32x32b(vals, tmem + ((threadIdx.x / warp) << 21));
    cuda::ptx::tcgen05_wait_ld();
    const auto row_count = min(rows_per_tile, layout.rows - tile.row);
    const size_t expert_count = static_cast<size_t>(gridDim.x) * columns;
    const size_t expert = tile.expert + threadIdx.x;
#pragma unroll
    for (int i = 0; i < rows_per_tile; ++i) {
        if (i < row_count) {
            const auto r = (static_cast<size_t>(tile.row + i) * layout.splits) + tile.split;
            scores[(r * expert_count) + expert] = __uint_as_float(vals[i]);
        }
    }
    __syncthreads();
    if (threadIdx.x < warp)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, tmem, 32);
}
__device__ unsigned score_key(float s) {
    const unsigned bits = __float_as_uint(s == 0.F ? 0.F : s);
    return bits ^ ((bits & 0x80000000U) != 0 ? full_warp : 0x80000000U);
}
template <int Experts> __device__ int best_expert(RankedExpert local) {
    const unsigned mx = __reduce_max_sync(full_warp, local.key);
    return __reduce_min_sync(full_warp, local.key == mx ? local.expert : Experts);
}
template <int Experts, int TopK, int PerThread>
__device__ void collect_finalists(RankedExpert (&cands)[PerThread], RankedExpert* dest, int lane) {
    constexpr RankedExpert inactive{0, Experts, 0.F};
#pragma unroll
    for (int slot = 0; slot < TopK; ++slot) {
        RankedExpert local = inactive;
#pragma unroll
        for (const RankedExpert c : cands) {
            if (c.key > local.key)
                local = c;
        }
        const int e = best_expert<Experts>(local);
        if (local.expert == e && (e != Experts || lane == 0)) {
            dest[slot] = local;
#pragma unroll
            for (auto& c : cands) {
                if (c.expert == e)
                    c = inactive;
            }
        }
    }
}
template <int Experts, int TopK>
__global__ __launch_bounds__(threads) void gate_select(SelectionInput in, FfnRoutes out) {
    constexpr int per_thread = Experts / threads;
    constexpr int finalists_count = (threads / warp) * TopK;
    constexpr RankedExpert inactive{0, Experts, 0.F};
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 0 || tid >= threads)
        __builtin_unreachable();
    const int lane = tid % warp;
    const int group = tid / warp;
    const int row = static_cast<int>(blockIdx.x);
    const auto* src = in.scores + (static_cast<size_t>(row) * Experts * in.splits);
    const auto* bias =
        in.image_mask != nullptr && in.image_mask[row] != 0 ? in.image_bias : in.bias;
    RankedExpert cands[per_thread];
#pragma unroll
    for (int i = 0; i < per_thread; ++i) {
        const int e = (i * threads) + tid;
        float v = src[e];
        for (int s = 1; s < in.splits; ++s)
            v += src[(s * Experts) + e];
        const float w = sqrtf(v > 20.F ? v : log1pf(expf(v)));
        const float sc = w + bias[e];
        cands[i] = {isnan(sc) ? 0U : score_key(sc), e, w};
    }
    __shared__ RankedExpert finalists[finalists_count];
    collect_finalists<Experts, TopK>(cands, finalists + (group * TopK), lane);
    __syncthreads();
    if (group != 0)
        return;
    RankedExpert local = lane < finalists_count ? finalists[lane] : inactive;
    float selected = 0.F;
#pragma unroll
    for (int slot = 0; slot < TopK; ++slot) {
        const int e = best_expert<Experts>(local);
        const int owner = __reduce_min_sync(full_warp, local.expert == e ? lane : warp);
        const float w = __shfl_sync(full_warp, local.weight, owner);
        if (lane == slot) {
            out.ids[(row * TopK) + slot] = min(e, Experts - 1);
            selected = w;
        }
        if (lane == owner)
            local = inactive;
    }
    float sum = selected;
    for (int d = 4; d != 0; d /= 2)
        sum += __shfl_xor_sync(full_warp, sum, d);
    if (lane < TopK)
        out.weights[(row * TopK) + lane] = (selected / (sum + 1.e-20F)) * 1.5F;
}
struct MapRows {
    int rows, tile_rows;
};
CUtensorMap encode_map(const void* data, MapRows shape) {
    static const auto encoder = [] {
        void* entry = nullptr;
        check_cuda(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000,
                                                    cudaEnableDefault, nullptr));
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
    }();
    CUtensorMap out{};
    const cuuint64_t dims[]{hidden, static_cast<cuuint64_t>(shape.rows)};
    const cuuint64_t strides[]{hidden * sizeof(__nv_bfloat16)};
    const cuuint32_t tile[]{depth, static_cast<cuuint32_t>(shape.tile_rows)};
    const cuuint32_t units[]{1, 1};
    const auto addr = reinterpret_cast<CUdeviceptr>(data);
    if (encoder(&out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(addr), dims,
                strides, tile, units, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        check_cuda(cudaErrorInvalidValue);
    return out;
}
}
size_t FfnWorkspace::device_bytes() const noexcept {
    return logits.size() + routing.size();
}
void reserve_ffn_gate(const FfnRank& rank) {
    const int experts = rank.weights->router.rows;
    int slots = rank.rows * 8;
    if (experts == target_experts) {
        slots = 0;
        for (int r = 1; r <= rank.rows; ++r)
            slots = std::max(slots, r * split_count(r, true));
    }
    rank.workspace->logits.reserve(rank.device, static_cast<size_t>(slots) * experts * 4U);
}
void launch_ffn_gate(const FfnRank& rank, FfnRoutes routes) {
    const auto& w = *rank.weights;
    const int experts = w.router.rows;
    const int splits = split_count(rank.rows, experts == target_experts);
    auto& scores = rank.workspace->logits;
    scores.reserve(rank.device, static_cast<size_t>(rank.rows) * experts * splits * sizeof(float));
    const Maps maps{
        encode_map(rank.input, {rank.rows, rows_per_tile}),
        encode_map(w.router.data, {experts, columns}),
    };
    auto* vals = static_cast<float*>(scores.data());
    gate_scores<<<dim3(experts / columns, ceil_div(rank.rows, rows_per_tile), splits), threads, 0,
                  rank.stream>>>(maps, vals, {rank.rows, splits});
    check_cuda(cudaGetLastError());
    const SelectionInput sel{vals, w.bias, w.image_bias, rank.image_mask, splits};
    if (experts == target_experts)
        gate_select<target_experts, 6><<<rank.rows, threads, 0, rank.stream>>>(sel, routes);
    else
        gate_select<draft_experts, 3><<<rank.rows, threads, 0, rank.stream>>>(sel, routes);
    check_cuda(cudaGetLastError());
}
FfnWeights load_ffn(const RankWeights& weights, std::string_view layer_prefix, int rank) {
    if (rank < 0 || rank >= dep_ranks)
        throw std::invalid_argument("Invalid DeepSeek expert rank");
    const std::string p = std::string(layer_prefix) + ".ffn";
    const Matrix router = weights.at(p + ".gate.weight");
    const Matrix bias = weights.at(p + ".gate.bias");
    const Matrix image_bias = weights.at(p + ".gate.bias_vl");
    if ((router.rows != target_experts && router.rows != draft_experts) ||
        router.cols != hidden_width || router.format != WeightFormat::bf16 ||
        bias.rows != router.rows || bias.cols != 1 || bias.format != WeightFormat::fp32 ||
        image_bias.rows != router.rows || image_bias.cols != 1 ||
        image_bias.format != WeightFormat::fp32)
        throw std::invalid_argument("Invalid DeepSeek routing tensors at " + p);
    const auto* packed = weights.packed_ffn(layer_prefix);
    if (packed == nullptr)
        throw std::runtime_error("Missing packed MegaMoE weights at " + p);
    return {
        router,
        static_cast<const float*>(bias.data),
        static_cast<const float*>(image_bias.data),
        router.rows / dep_ranks,
        router.rows == target_experts ? 6 : 3,
        packed,
    };
}
}
