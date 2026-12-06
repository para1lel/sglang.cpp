#include "sglang/model_deepseek_v41/core.h"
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
constexpr int natural_splits = 8;
constexpr int natural_experts = 384;
constexpr int natural_top_k = 6;
constexpr unsigned full_warp = 0xffffffffU;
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
struct alignas(512) Stage {
    __nv_bfloat16 weight[columns][depth];
    __nv_bfloat16 input[rows_per_tile][depth];
};
struct Barriers {
    unsigned long long load;
    unsigned long long mma;
};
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
bool eligible(int rows, int cluster, int splits, int ctas, int waves) {
    if (ctas * 2 >= 64)
        return true;
    const int workers = sms / (ctas * 2);
    const int tile = ref_tile(rows, workers);
    if (cluster == 1 && splits != 8)
        return ceil_div(rows, tile * workers) > waves + 2;
    return cluster != 2 || splits != 1 || waves != 1 || tile != ref_tile(rows, sms / ctas);
}
int split_count(const MegaGateInput& in) {
    std::tuple<int, int, int, int, int> best{};
    for (const int cluster : {1, 2}) {
        for (const int splits : {1, 2, 4, 8}) {
            if (cluster == 2 && splits == 8)
                continue;
            const int ctas = (in.experts / columns) * cluster * splits;
            const int workers = sms / ctas;
            const int tile = ref_tile(in.rows, workers);
            const int tiles = ceil_div(in.rows, tile);
            const int waves = ceil_div(tiles, workers);
            if (eligible(in.rows, cluster, splits, ctas, waves)) {
                best = std::max(best, std::tuple{std::min(tile / cluster, 56),
                                                 std::min(workers, tiles) * ctas, cluster, -splits,
                                                 -waves});
            }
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
__device__ void load(Stage& st, const Maps& maps, Tile org, int k, const Barriers& b) {
    constexpr auto bytes = static_cast<unsigned>(sizeof(Stage));
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%2], [%3, {%4, %5}], [%0];\n"
                 "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%6], [%7, {%4, %8}], [%0];" ::"r"(smem(&b.load)),
                 "r"(bytes), "r"(smem(st.weight)), "l"(&maps.weight), "r"(k), "r"(org.expert),
                 "r"(smem(st.input)), "l"(&maps.input), "r"(org.row)
                 : "memory");
}
__device__ uint64_t descriptor(const void* p) {
    constexpr uint64_t layout = (uint64_t{4} << 61) | (uint64_t{1} << 46);
    constexpr uint64_t stride = (uint64_t{8} * depth * sizeof(__nv_bfloat16) / 16) << 32;
    return layout | stride | (uint64_t{1} << 16) | (smem(p) / 16);
}
__device__ void multiply(Stage& st, unsigned tmem, bool acc, const Barriers& b) {
    constexpr unsigned desc =
        ((columns / 16U) << 24) | ((rows_per_tile / 8U) << 17) | (1U << 4) | (1U << 7) | (1U << 10);
#pragma unroll
    for (int k = 0; k < depth; k += 16) {
        asm volatile("{ .reg .pred add; setp.ne.u32 add, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, add; }" ::"r"(tmem),
                     "l"(descriptor(st.weight[0] + k)), "l"(descriptor(st.input[0] + k)), "r"(desc),
                     "r"(static_cast<unsigned>(acc || k != 0))
                     : "memory");
    }
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(smem(&b.mma))
                 : "memory");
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
        for (int i = 0; i < count; ++i) {
            const int s = i % stages;
            if (i >= stages)
                wait_for(&barriers[s].mma, ((i / stages) - 1) % 2);
            load(buffers[s], maps, tile, start + (i * depth), barriers[s]);
        }
    } else if (threadIdx.x == warp) {
        for (int i = 0; i < count; ++i) {
            const int s = i % stages;
            wait_for(&barriers[s].load, (i / stages) % 2);
            multiply(buffers[s], tmem, i != 0, barriers[s]);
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
__device__ Candidate best(Candidate a, Candidate b) {
    return b.score > a.score || (b.score == a.score && b.expert < a.expert) ? b : a;
}
template <int Experts, int TopK>
__global__ void gate_select(SelectionInput in, MegaGateOutput out) {
    constexpr int per_lane = Experts / warp;
    const auto row = static_cast<int>(blockIdx.x);
    const auto lane = static_cast<int>(threadIdx.x);
    const auto* src = in.scores + (static_cast<size_t>(row) * Experts * in.splits);
    const auto* bias =
        in.image_mask != nullptr && in.image_mask[row] != 0 ? in.image_bias : in.bias;
    float unbiased[per_lane];
    float biased[per_lane];
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        const int e = (i * warp) + lane;
        float v = src[e];
        for (int s = 1; s < in.splits; ++s)
            v += src[(s * Experts) + e];
        unbiased[i] = sqrtf(v > 20.F ? v : log1pf(expf(v)));
        biased[i] = unbiased[i] + bias[e];
    }
    float selected = 0.F;
#pragma unroll
    for (int slot = 0; slot < TopK; ++slot) {
        Candidate cand{-CUDART_INF_F, Experts};
#pragma unroll
        for (int i = 0; i < per_lane; ++i)
            cand = best(cand, {biased[i], (i * warp) + lane});
        for (int d = warp / 2; d != 0; d /= 2) {
            cand = best(cand, {
                                  __shfl_xor_sync(full_warp, cand.score, d),
                                  __shfl_xor_sync(full_warp, cand.expert, d),
                              });
        }
        const int e = min(cand.expert, Experts - 1);
        const int owner = e % warp;
        const int part = e / warp;
        const float w = __shfl_sync(full_warp, unbiased[part], owner);
        if (lane == slot) {
            out.ids[(row * TopK) + slot] = e;
            selected = w;
        }
        if (lane == owner)
            biased[part] = -CUDART_INF_F;
    }
    float sum = selected;
    for (int d = 4; d != 0; d /= 2)
        sum += __shfl_xor_sync(full_warp, sum, d);
    if (lane < TopK)
        out.weights[(row * TopK) + lane] = (selected / (sum + 1.e-20F)) * 1.5F;
}
__device__ unsigned score_key(float s) {
    const unsigned bits = __float_as_uint(s == 0.F ? 0.F : s);
    return bits ^ ((bits & 0x80000000U) != 0 ? full_warp : 0x80000000U);
}
__device__ int best_expert(RankedExpert local) {
    const unsigned mx = __reduce_max_sync(full_warp, local.key);
    return __reduce_min_sync(full_warp, local.key == mx ? local.expert : natural_experts);
}
constexpr RankedExpert kInactiveExpert{0, natural_experts, 0.F};
__device__ void select_group_finalists(RankedExpert (&cands)[natural_experts / threads], int group,
                                       RankedExpert* finalists, int lane) {
#pragma unroll
    for (int slot = 0; slot < natural_top_k; ++slot) {
        RankedExpert local = kInactiveExpert;
#pragma unroll
        for (const RankedExpert c : cands) {
            if (c.key > local.key)
                local = c;
        }
        const int e = best_expert(local);
        if (local.expert == e && (e != natural_experts || lane == 0)) {
            finalists[(group * natural_top_k) + slot] = local;
#pragma unroll
            for (auto& c : cands) {
                if (c.expert == e)
                    c = kInactiveExpert;
            }
        }
    }
}
__global__ __launch_bounds__(threads) void gate_select_natural(SelectionInput in,
                                                               MegaGateOutput out) {
    constexpr int per_thread = natural_experts / threads;
    constexpr int finalists_count = (threads / warp) * natural_top_k;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % warp;
    const int group = tid / warp;
    const int row = static_cast<int>(blockIdx.x);
    const auto* src = in.scores + (static_cast<size_t>(row) * natural_experts * natural_splits);
    const auto* bias =
        in.image_mask != nullptr && in.image_mask[row] != 0 ? in.image_bias : in.bias;
    RankedExpert cands[per_thread];
#pragma unroll
    for (int i = 0; i < per_thread; ++i) {
        const int e = (i * threads) + tid;
        float v = src[e];
#pragma unroll
        for (int s = 1; s < natural_splits; ++s)
            v += src[(s * natural_experts) + e];
        const float w = sqrtf(v > 20.F ? v : log1pf(expf(v)));
        const float sc = w + bias[e];
        cands[i] = {isnan(sc) ? 0U : score_key(sc), e, w};
    }
    __shared__ RankedExpert finalists[finalists_count];
    select_group_finalists(cands, group, finalists, lane);
    __syncthreads();
    if (group != 0)
        return;
    constexpr RankedExpert inactive = kInactiveExpert;
    RankedExpert local = lane < finalists_count ? finalists[lane] : inactive;
    float selected = 0.F;
#pragma unroll
    for (int slot = 0; slot < natural_top_k; ++slot) {
        const int e = best_expert(local);
        const int owner = __reduce_min_sync(full_warp, local.expert == e ? lane : warp);
        const float w = __shfl_sync(full_warp, local.weight, owner);
        if (lane == slot) {
            out.ids[(row * natural_top_k) + slot] = min(e, natural_experts - 1);
            selected = w;
        }
        if (lane == owner)
            local = inactive;
    }
    float sum = selected;
    for (int d = 4; d != 0; d /= 2)
        sum += __shfl_xor_sync(full_warp, sum, d);
    if (lane < natural_top_k)
        out.weights[(row * natural_top_k) + lane] = (selected / (sum + 1.e-20F)) * 1.5F;
}
struct MapRows {
    int rows;
    int tile_rows;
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
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        check_cuda(cudaErrorInvalidValue);
    }
    return out;
}
}
size_t target_mega_gate_scratch_bytes(int max_rows) {
    MegaGateInput in{};
    in.experts = natural_experts;
    int slots = 0;
    for (in.rows = 1; in.rows <= max_rows; ++in.rows)
        slots = std::max(slots, in.rows * split_count(in));
    return static_cast<size_t>(slots) * in.experts * sizeof(float);
}
void launch_mega_gate(const MegaGateInput& in, MegaGateOutput out, DeviceBuffer& scores) {
    const int splits = split_count(in);
    scores.reserve(in.device, static_cast<size_t>(in.rows) * in.experts * splits * sizeof(float));
    const Maps maps{
        encode_map(in.activations, {in.rows, rows_per_tile}),
        encode_map(in.weight, {in.experts, columns}),
    };
    const dim3 grid(in.experts / columns, ceil_div(in.rows, rows_per_tile), splits);
    auto* vals = static_cast<float*>(scores.data());
    gate_scores<<<grid, threads, 0, in.stream>>>(maps, vals, {in.rows, splits});
    check_cuda(cudaGetLastError());
    const SelectionInput sel{vals, in.bias, in.image_bias, in.image_mask, splits};
    if (in.experts == natural_experts && splits == natural_splits)
        gate_select_natural<<<in.rows, threads, 0, in.stream>>>(sel, out);
    else if (in.experts == 384)
        gate_select<384, 6><<<in.rows, warp, 0, in.stream>>>(sel, out);
    else
        gate_select<128, 3><<<in.rows, warp, 0, in.stream>>>(sel, out);
    check_cuda(cudaGetLastError());
}
}
