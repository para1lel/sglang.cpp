#include "sglang/ops/detail/internal.h"
#include <bit>
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>
#include <deep_gemm/impls/sm100_sparse_mqa_logits.cuh>
#include <deep_gemm/impls/sm100_stock_ordered_mqa_logits.cuh>
#include <deep_gemm/scheduler/sm100_sparse_mqa_logits_metadata.cuh>
namespace sglang::deepseek_v41::detail {
namespace {
using namespace deep_gemm;
using namespace deep_gemm::layout::sparse_mqa_logits;
using deep_gemm::sched::sparse_mqa_logits::build_paged_schedule;
using Cluster = cooperative_groups::cluster_group;
using Fp4 = cutlass::float_e2m1_t;
constexpr int32_t width = 16384;
constexpr int32_t heads = 32;
constexpr int32_t sms = 148;
constexpr int32_t candidates = 2048;
constexpr int32_t threads = 256;
constexpr int32_t split_blocks = 80;
constexpr int32_t kv_page_bytes = 64 * 68;
constexpr size_t alignment = 256;
constexpr int32_t sel_blocks = 4;
constexpr int32_t sel_warps = threads / 32;
constexpr int32_t sel_seg = width / sel_blocks;
constexpr int32_t sel_wspan = sel_seg / sel_warps;
constexpr int32_t sel_items = sel_wspan / 32;
constexpr int32_t sel_shards = 4;
constexpr int32_t sel_top = 512;
constexpr uint32_t full_warp = 0xffffffffU;
constexpr uint32_t block_q = 2;
constexpr uint32_t sparse_kv = 4;
constexpr uint32_t splits_per_entry = 8;
constexpr uint32_t present_bit = 1U << (kNumSparseSlotBits - 1);
constexpr uint32_t slot_mask = present_bit - 1U;
constexpr uint32_t blocks_per_thr =
    math::constexpr_ceil_div(block_q * uint32_t{candidates}, uint32_t{threads});
constexpr int32_t paged_q = 4;
constexpr int32_t subpage_rows = 64;
constexpr int32_t val_bytes = 64;
constexpr int32_t rec_bytes = 68;
constexpr int32_t subpage_bytes = subpage_rows * rec_bytes;
constexpr uint32_t paged_split = 384;
using ComputeStorage = SharedStorage<2, 8, 640, 2, 5, 5, Fp4>;
using MetaSmem =
    deep_gemm::sched::sparse_mqa_logits::SharedStorage<block_q, candidates, split_blocks,
                                                       splits_per_entry, threads>;
using Split = KVSplit<split_blocks>;
struct StockReduction {
    template <uint32_t Heads>
    static __device__ __forceinline__ void accumulate(const float* values, const float* weights,
                                                      float& sum) {
#pragma unroll
        for (uint32_t h = 0; h < Heads; ++h)
            sum = fmaf(fmaxf(values[h], 0.0F), weights[h], sum);
    }
    static __device__ __forceinline__ float finish(float sum, float scale) {
        return sum * scale;
    }
};
constexpr auto paged_kernel =
    deep_gemm::sm100_paged_mqa_logits<32, 128, 64, paged_q, 128, 2, 8, 3, paged_split, 8, 128, 384,
                                      Fp4, float, float, 3, StockReduction>;
constexpr int32_t paged_smem = static_cast<int32_t>(
    sizeof(deep_gemm::layout::MQALogitsSharedStorage<32, 128, paged_q, paged_split, 128, 2, 8, 3,
                                                     Fp4, float>));
static_assert(paged_smem == 227840);
struct Arena {
    uintptr_t next;
    template <typename T> T* take(size_t n) {
        auto* r = reinterpret_cast<T*>(next);
        next += ((n * sizeof(T)) + alignment - 1) & ~(alignment - 1);
        return r;
    }
};
struct Work {
    uint4* queries;
    uint32_t *scales, *lengths, *offsets;
    __nv_bfloat16 *weights, *scores;
    uint8_t *metadata, *state;
};
struct PagedWork {
    uint4* queries;
    uint32_t *scales, *starts, *ends, *subpages, *schedule;
    float* weights;
};
struct ScheduleInput {
    uint32_t num_q_tokens, native_page_rows;
    const uint32_t *context_lens, *indices, *rosters;
    const int32_t* block_table;
};
struct QueryBlock {
    uint32_t base, tokens, lengths[block_q];
};
struct Cutoff {
    uint32_t key;
    int32_t ties;
};
struct EmitCounts {
    int32_t greater, ties;
};
struct SelectorStorage {
    int32_t shards[sel_shards][256], histogram[256];
    Cutoff cutoff;
    EmitCounts warp_counts[sel_warps], total;
};
size_t state_bytes(size_t rows) {
    return sizeof(WorkspaceState) + (rows * sizeof(QBlockInfo));
}
int32_t subpages_for(int32_t w) {
    return (w + subpage_rows - 1) / subpage_rows;
}
bool sm100_supported(int32_t min_shared) {
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr)
        return false;
    CUdevice dev = 0;
    int32_t count = 0;
    int32_t shared = 0;
    return cuCtxGetDevice(&dev) == CUDA_SUCCESS &&
           cuDeviceGetAttribute(&count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) ==
               CUDA_SUCCESS &&
           count == sms &&
           cuDeviceGetAttribute(&shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                                dev) == CUDA_SUCCESS &&
           shared >= min_shared;
}
struct Tma2D {
    uint64_t x, y, stride;
    uint32_t tx, ty;
    CUtensorMapDataType type;
    CUtensorMapSwizzle swizzle;
};
void* tma_address(const void* data) {
    return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(data));
}
bool encode_2d(CUtensorMap& out, const void* data, Tma2D d) {
    const cuuint64_t ext[]{d.x, d.y};
    const cuuint64_t str[]{d.stride};
    const cuuint32_t box[]{d.tx, d.ty};
    constexpr cuuint32_t step[]{1, 1};
    return cuTensorMapEncodeTiled(&out, d.type, 2, tma_address(data), ext, str, box, step,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, d.swizzle,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
Work allocate(Arena& a, size_t rows) {
    const size_t splits = rows * ((candidates + split_blocks - 1) / split_blocks);
    const size_t sched = ((splits + sms - 1) / sms) * sms;
    const size_t meta =
        sizeof(MetadataHeader) + (splits * sizeof(Split)) + (sched * sizeof(ScheduleEntry));
    return {
        a.take<uint4>(rows * heads * 4),
        a.take<uint32_t>(rows * heads),
        a.take<uint32_t>(rows),
        a.take<uint32_t>(rows),
        a.take<__nv_bfloat16>(rows * heads),
        a.take<__nv_bfloat16>((rows + (rows % 2)) * width),
        a.take<uint8_t>(meta),
        a.take<uint8_t>(state_bytes(rows)),
    };
}
PagedWork allocate_paged(Arena& a, size_t rows, size_t subpages) {
    const auto rec = rows * heads;
    return {
        a.take<uint4>(rec * (val_bytes / sizeof(uint4))),
        a.take<uint32_t>(rec),
        a.take<uint32_t>(rows),
        a.take<uint32_t>(rows),
        a.take<uint32_t>(subpages),
        a.take<uint32_t>(size_t{2} * (sms + 1)),
        a.take<float>(rec),
    };
}
__device__ __forceinline__ void collect_queries(MetaSmem& smem, WorkspaceState* ws, uint32_t& q_idx,
                                                ScheduleInput in, uint32_t tid) {
    if (tid == 0) {
        smem.q_block.num_q_tokens = 0;
        while (q_idx < in.num_q_tokens) {
            const uint32_t req = in.indices[q_idx];
            uint32_t req_base = q_idx;
            while (req_base > 0 && in.indices[req_base - 1] == req)
                --req_base;
            if ((q_idx - req_base) % block_q != 0) {
                q_idx = gridDim.x + ptx::atomic_add(&ws->next_q_offset, 1U);
                continue;
            }
            const uint32_t toks =
                q_idx + 1 < in.num_q_tokens && in.indices[q_idx + 1] == req ? block_q : 1;
            const auto kv_blocks = [&](uint32_t r) {
                return cute::min(uint32_t{candidates},
                                 math::ceil_div(in.context_lens[r], sparse_kv));
            };
            smem.q_block.q_token_base = q_idx;
            smem.q_block.num_q_tokens = toks;
            smem.q_block.num_kv_blocks[0] = kv_blocks(q_idx);
            smem.q_block.num_kv_blocks[1] = toks == block_q ? kv_blocks(q_idx + 1) : 0;
            break;
        }
    }
    __syncthreads();
}
__device__ __forceinline__ uint32_t merge_split_point(MetaSmem& smem, uint32_t n0, uint32_t n1,
                                                      uint32_t begin) {
    uint32_t lo = cute::max(begin, n1) - n1;
    uint32_t hi = cute::min(begin, n0);
    while (lo < hi) {
        const uint32_t i0 = (lo + hi) / 2;
        const uint32_t i1 = begin - i0;
        if (i1 > 0 && i0 < n0 &&
            ptx::ld_shared(smem.logical_kv_block_indices[1] + i1 - 1) >=
                ptx::ld_shared(smem.logical_kv_block_indices[0] + i0))
            lo = i0 + 1;
        else
            hi = i0;
    }
    return lo;
}
__device__ __forceinline__ void merge_rosters(MetaSmem& smem, QueryBlock q, uint32_t tid,
                                              uint32_t (&slots)[blocks_per_thr], uint32_t& count) {
    const uint32_t n0 = q.lengths[0];
    const uint32_t n1 = q.lengths[1];
    const uint32_t begin = tid * (n0 + n1) / threads;
    const uint32_t end = (tid + 1) * (n0 + n1) / threads;
    const uint32_t lo = merge_split_point(smem, n0, n1, begin);
    uint32_t i0 = lo;
    uint32_t i1 = begin - lo;
    uint32_t rem = end - begin;
    count = 0;
    if (rem > 0 && i0 > 0 && i1 < n1 &&
        ptx::ld_shared(smem.logical_kv_block_indices[0] + i0 - 1) ==
            ptx::ld_shared(smem.logical_kv_block_indices[1] + i1)) {
        ++i1;
        --rem;
    }
#pragma unroll
    for (auto& slot : slots) {
        if (rem == 0)
            continue;
        const uint32_t b0 = i0 < n0 ? ptx::ld_shared(smem.logical_kv_block_indices[0] + i0) : ~0U;
        const uint32_t b1 = i1 < n1 ? ptx::ld_shared(smem.logical_kv_block_indices[1] + i1) : ~0U;
        const bool in0 = b0 <= b1;
        const bool in1 = b1 <= b0;
        const uint32_t c0 = in0 ? 1U : 0U;
        const uint32_t c1 = (in1 && rem > c0) ? 1U : 0U;
        slot = (i0 | (in0 ? present_bit : 0U)) |
               ((i1 | (in1 ? present_bit : 0U)) << kNumSparseSlotBits);
        ++count;
        i0 += c0;
        i1 += c1;
        rem -= c0 + c1;
    }
    DG_DEVICE_ASSERT(rem == 0);
}
__device__ __forceinline__ void emit_splits(MetaSmem& smem, WorkspaceState* ws, QBlockInfo* infos,
                                            Split* splits, ScheduleInput in, QueryBlock q,
                                            uint32_t tid, const uint32_t (&slots)[blocks_per_thr],
                                            uint32_t thread_count) {
    uint32_t merged_total = 0;
    const uint32_t merged_base =
        math::cta_exclusive_sum<threads>(thread_count, smem.warp_sums, merged_total);
    const uint32_t split_count = math::ceil_div(merged_total, uint32_t{split_blocks});
    if (tid == 0) {
        smem.q_block.kv_split_base =
            split_count == 0 ? 0 : ptx::atomic_add(&ws->num_kv_splits, split_count);
        infos[q.base] = QBlockInfo(smem.q_block.kv_split_base, split_count);
        if (q.tokens == block_q)
            infos[q.base + 1] = QBlockInfo(0, 0);
    }
#pragma unroll
    for (uint32_t i = 0; i < blocks_per_thr; ++i)
        if (i < thread_count && (merged_base + i) % split_blocks == 0)
            smem.packed_slot_bases_by_kv_split[(merged_base + i) / split_blocks] =
                slots[i] & (slot_mask | (slot_mask << kNumSparseSlotBits));
    __syncthreads();
    const uint32_t kv_base = smem.q_block.kv_split_base;
    const uint32_t per_page = in.native_page_rows / sparse_kv;
#pragma unroll
    for (uint32_t i = 0; i < blocks_per_thr; ++i) {
        if (i >= thread_count)
            continue;
        const uint32_t idx = merged_base + i;
        const uint32_t s_off = idx / split_blocks;
        const uint32_t s_idx = kv_base + s_off;
        const uint32_t blk_in_s = idx % split_blocks;
        const uint32_t packed = slots[i];
        const uint32_t bases = ptx::ld_shared(smem.packed_slot_bases_by_kv_split + s_off);
        const uint32_t s0 = packed & slot_mask;
        const uint32_t s1 = (packed >> kNumSparseSlotBits) & slot_mask;
        const uint32_t b0 = bases & slot_mask;
        const uint32_t b1 = (bases >> kNumSparseSlotBits) & slot_mask;
        const bool in0 = (packed & present_bit) != 0;
        const bool in1 = ((packed >> kNumSparseSlotBits) & present_bit) != 0;
        const uint32_t logical = in0 ? ptx::ld_shared(smem.logical_kv_block_indices[0] + s0)
                                     : ptx::ld_shared(smem.logical_kv_block_indices[1] + s1);
        const auto page =
            static_cast<uint32_t>(in.block_table[in.indices[q.base] + (logical / per_page)]);
        if (blk_in_s == 0)
            splits[s_idx].header =
                KVSplitHeader(q.base, cute::min(uint32_t{split_blocks}, merged_total - idx), false,
                              false, b0, q.tokens == block_q ? b1 : ~0U);
        splits[s_idx].kv_block_infos[blk_in_s] =
            KVBlockInfo((page * per_page) + (logical % per_page),
                        in0 ? s0 - b0 : kInvalidSparseSlot, in1 ? s1 - b1 : kInvalidSparseSlot);
    }
    for (uint32_t p = merged_total + tid; p < split_count * split_blocks; p += threads)
        splits[kv_base + (p / split_blocks)].kv_block_infos[p % split_blocks] =
            KVBlockInfo(0, kInvalidSparseSlot, kInvalidSparseSlot);
}
struct MetaBuffers {
    uint8_t* metadata;
    uint8_t* workspace;
};
__global__ __launch_bounds__(threads, 4) void metadata_kernel(ScheduleInput in,
                                                              MetaBuffers buffers) {
    const uint32_t tid = threadIdx.x;
    cudaGridDependencySynchronize();
    auto* ws = reinterpret_cast<WorkspaceState*>(buffers.workspace);
    auto* infos = reinterpret_cast<QBlockInfo*>(buffers.workspace + sizeof(WorkspaceState));
    auto* splits = reinterpret_cast<Split*>(buffers.metadata + sizeof(MetadataHeader));
    extern __shared__ uint4 storage[];
    auto& smem = *reinterpret_cast<MetaSmem*>(storage);
    uint32_t q_idx = blockIdx.x;
    while (true) {
        collect_queries(smem, ws, q_idx, in, tid);
        if (smem.q_block.num_q_tokens == 0)
            break;
        const QueryBlock q{
            smem.q_block.q_token_base,
            smem.q_block.num_q_tokens,
            {smem.q_block.num_kv_blocks[0], smem.q_block.num_kv_blocks[1]},
        };
#pragma unroll
        for (uint32_t o = 0; o < block_q; ++o) {
            const auto* src = in.rosters + ((static_cast<uint64_t>(q.base) + o) * candidates);
            auto* dst = smem.logical_kv_block_indices[o];
            for (uint32_t s = tid * 4; s < q.lengths[o]; s += threads * 4)
                ptx::cp_async_cg<256>(reinterpret_cast<const uint4*>(src + s),
                                      reinterpret_cast<uint4*>(dst + s));
        }
        cutlass::arch::cp_async_fence();
        cutlass::arch::cp_async_wait<0>();
        __syncthreads();
        uint32_t slots[blocks_per_thr];
        uint32_t count = 0;
        merge_rosters(smem, q, tid, slots, count);
        emit_splits(smem, ws, infos, splits, in, q, tid, slots, count);
        if (tid == 0)
            q_idx = gridDim.x + ptx::atomic_add(&ws->next_q_offset, 1U);
    }
    if (tid == 0) {
        smem.is_last_cta =
            (ptx::atomic_add_rel(&ws->num_finished_ctas, 1U) + 1 == gridDim.x) ? 1U : 0U;
        if (smem.is_last_cta != 0)
            ptx::ld_acq(&ws->num_finished_ctas);
    }
    __syncthreads();
    if (smem.is_last_cta == 0)
        return;
    const uint32_t total = ws->num_kv_splits;
    const uint32_t waves = build_paged_schedule<block_q, splits_per_entry, sms, threads>(
        reinterpret_cast<ScheduleEntry*>(splits + total), infos, in.num_q_tokens, in.indices, smem);
    if (tid == 0) {
        *reinterpret_cast<MetadataHeader*>(buffers.metadata) = {total, waves, 0U, sms};
        ws->num_kv_splits = ws->next_q_offset = ws->num_finished_ctas = 0;
    }
}
__global__ void prepare_restricted(const uint32_t* queries, const __nv_bfloat16* weights,
                                   IndexPlan plan, Work work) {
    using Reduce = cub::BlockReduce<int32_t, 128>;
    __shared__ Reduce::TempStorage red;
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto col = static_cast<int32_t>(threadIdx.x);
    const auto rec = (static_cast<int64_t>(row) * heads) + (col / 4);
    const auto off = (col % 4) * 4;
    const auto* in = queries + (rec * 17) + off;
    work.queries[(rec * 4) + (col % 4)] = make_uint4(in[0], in[1], in[2], in[3]);
    if (off == 0) {
        work.scales[rec] = in[16];
        work.weights[rec] = __hmul(weights[rec], __float2bfloat16_rn(1.0F / 64.0F));
    }
    const auto span = plan.spans[row];
    const auto* roster = plan.candidates + (static_cast<int64_t>(row) * candidates);
    int32_t count = min(candidates, (span.global_visible + 7) / 8);
    for (int32_t i = col; i < count; i += static_cast<int32_t>(blockDim.x))
        if (roster[i] < 0 || roster[i] * 8 >= span.global_visible)
            count = i;
    count = Reduce(red).Reduce(count, cuda::minimum<>());
    if (col == 0) {
        work.lengths[row] = static_cast<uint32_t>(count * 8);
        work.offsets[row] = static_cast<uint32_t>(span.page_offset);
    }
}
__device__ uint32_t valid_score_key(__nv_bfloat16 value) {
    uint32_t bits = __bfloat16_as_ushort(value);
    const uint32_t mag = bits & 0x7fffU;
    if (mag > 0x7f80U || bits == 0xff80U)
        return 0;
    if (mag == 0)
        bits = 0;
    return bits ^ ((bits & 0x8000U) != 0 ? 0xffffU : 0x8000U);
}
__device__ void cluster_reduce_cutoff(SelectorStorage& shared, Cutoff cutoff, uint32_t dshift) {
    int32_t sum = 0;
    for (const auto& shard : shared.shards)
        sum += shard[threadIdx.x];
    shared.histogram[threadIdx.x] = sum;
    Cluster::sync();
    if (Cluster::block_rank() == 0) {
        for (int32_t b = 1; b < sel_blocks; ++b)
            sum += *Cluster::map_shared_rank(shared.histogram + threadIdx.x, b);
        shared.histogram[threadIdx.x] = sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            int32_t bin = 255;
            int32_t rem = cutoff.ties;
            while (bin > 0 && shared.histogram[bin] < rem)
                rem -= shared.histogram[bin--];
            shared.cutoff = {cutoff.key | (static_cast<uint32_t>(bin) << dshift), rem};
        }
    }
    Cluster::sync();
}
__device__ Cutoff cluster_cutoff(SelectorStorage& shared, const uint32_t (&keys)[sel_items]) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = t / 32;
    const int32_t lane = t % 32;
    Cutoff cutoff{0, sel_top};
    for (int32_t shift = 8; shift >= 0; shift -= 8) {
        const auto dshift = static_cast<uint32_t>(shift);
        for (auto& shard : shared.shards)
            shard[threadIdx.x] = 0;
        __syncthreads();
        const uint32_t mask = shift == 8 ? 0 : 0xff00U;
        auto* hist = shared.shards[warp % sel_shards];
#pragma unroll
        for (uint32_t key : keys) {
            const uint32_t bin =
                key != 0 && (key & mask) == cutoff.key ? (key >> dshift) & 255U : 256U;
            const uint32_t m = __match_any_sync(full_warp, bin);
            if (bin != 256U && lane == __ffs(static_cast<int32_t>(m)) - 1)
                atomicAdd(hist + bin, __popc(m));
        }
        __syncthreads();
        cluster_reduce_cutoff(shared, cutoff, dshift);
        cutoff = *Cluster::map_shared_rank(&shared.cutoff, 0);
    }
    return cutoff;
}
__global__ void __attribute__((cluster_dims(sel_blocks, 1, 1)))
select_restricted_cluster(IndexPlan plan, Work work) {
    __shared__ SelectorStorage shared;
    const auto block = static_cast<int32_t>(Cluster::block_rank());
    const auto row_id = static_cast<int64_t>(blockIdx.x / sel_blocks);
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = t / 32;
    const int32_t lane = t % 32;
    const auto* scores = work.scores + (row_id * width);
    const auto* cands = plan.candidates + (row_id * candidates);
    const auto count = static_cast<int32_t>(work.lengths[row_id]);
    const int32_t visible = plan.spans[row_id].global_visible;
    auto* out = plan.selected + (row_id * sel_top);
    if (block < sel_top / threads)
        out[(block * threads) + t] = -1;
    if (count <= 0 || visible <= 0)
        return;
    const int32_t vtail = visible % candidate_block_width;
    const int32_t tblock = visible / candidate_block_width;
    const int32_t first = (block * sel_seg) + (warp * sel_wspan) + lane;
    uint32_t keys[sel_items];
#pragma unroll
    for (int32_t i = 0; i < sel_items; ++i) {
        const int32_t pos = first + (i * 32);
        const bool ok = pos < count && (vtail == 0 || pos % candidate_block_width < vtail ||
                                        cands[pos / candidate_block_width] < tblock);
        keys[i] = ok ? valid_score_key(scores[pos]) : 0;
    }
    const Cutoff cutoff = cluster_cutoff(shared, keys);
    EmitCounts counts{};
#pragma unroll
    for (uint32_t key : keys) {
        counts.greater += __popc(__ballot_sync(full_warp, static_cast<int>(key > cutoff.key)));
        counts.ties +=
            __popc(__ballot_sync(full_warp, static_cast<int>(key != 0 && key == cutoff.key)));
    }
    if (lane == 0)
        shared.warp_counts[warp] = counts;
    __syncthreads();
    if (t == 0) {
        EmitCounts tot{};
        for (const auto& p : shared.warp_counts) {
            tot.greater += p.greater;
            tot.ties += p.ties;
        }
        shared.total = tot;
    }
    Cluster::sync();
    int32_t written = 0;
    int32_t ties = 0;
    for (int32_t b = 0; b < block; ++b) {
        const auto p = *Cluster::map_shared_rank(&shared.total, b);
        written += p.greater;
        ties += p.ties;
    }
    for (int32_t w = 0; w < warp; ++w) {
        written += shared.warp_counts[w].greater;
        ties += shared.warp_counts[w].ties;
    }
    written += min(ties, cutoff.ties);
    const uint32_t prev = (1U << static_cast<uint32_t>(lane)) - 1U;
    for (int32_t i = 0; i < sel_items && written < sel_top; ++i) {
        const uint32_t key = keys[i];
        const bool eq = key != 0 && key == cutoff.key;
        const uint32_t eq_lanes = __ballot_sync(full_warp, static_cast<int>(eq));
        const bool chosen =
            key > cutoff.key || (eq && ties + __popc(eq_lanes & prev) < cutoff.ties);
        const uint32_t sel = __ballot_sync(full_warp, static_cast<int>(chosen));
        if (chosen) {
            const int32_t pos = first + (i * 32);
            out[written + __popc(sel & prev)] = (cands[pos / 8] * 8) + (pos % 8);
        }
        ties += __popc(eq_lanes);
        written += __popc(sel);
    }
    Cluster::sync();
}
__global__ void prepare_paged_queries(const uint32_t* packed, const __nv_bfloat16* weights,
                                      const QuerySpan* spans, PagedWork work) {
    const auto row = blockIdx.x;
    const auto q = threadIdx.x % 4;
    const auto rec = (row * heads) + (threadIdx.x / 4);
    const auto* src = packed + (static_cast<size_t>(rec) * (rec_bytes / sizeof(uint32_t))) +
                      (static_cast<size_t>(q) * 4);
    work.queries[(4 * rec) + q] = make_uint4(src[0], src[1], src[2], src[3]);
    if (q == 0) {
        work.scales[rec] = src[16];
        work.weights[rec] = __bfloat162float(weights[rec]);
    }
    if (threadIdx.x == 0) {
        work.starts[row] = 0;
        work.ends[row] = static_cast<uint32_t>(spans[row].global_visible);
    }
}
__global__ void prepare_subpages(const int32_t* pages, uint32_t per_page, uint32_t* out,
                                 uint32_t count) {
    const auto i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i < count)
        out[i] = (static_cast<uint32_t>(pages[i / per_page]) * per_page) + (i % per_page);
}
}
size_t restricted_index_workspace(int32_t rows) {
    Arena a{0};
    allocate(a, static_cast<size_t>(rows));
    return a.next + alignment - 1;
}
bool restricted_index_supported() {
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr)
        return false;
    thread_local CUcontext cached = nullptr;
    thread_local bool ok = false;
    if (ctx != cached) {
        ok = sm100_supported(static_cast<int32_t>(sizeof(ComputeStorage)));
        cached = ctx;
    }
    return ok;
}
cudaError_t launch_restricted_index(const uint8_t* queries, const void* weights, IndexPlan plan,
                                    cudaStream_t stream) {
    const auto base = reinterpret_cast<uintptr_t>(plan.scores);
    Arena a{(base + alignment - 1) & ~(alignment - 1)};
    const auto rows = static_cast<uint64_t>(plan.rows);
    const Work work = allocate(a, rows);
    CUtensorMap q{};
    CUtensorMap scales{};
    CUtensorMap gates{};
    if (!encode_2d(q, work.queries,
                   {
                       128,
                       heads * rows,
                       64,
                       128,
                       2 * heads,
                       CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B,
                       CU_TENSOR_MAP_SWIZZLE_64B,
                   }) ||
        !encode_2d(scales, work.scales,
                   {
                       heads,
                       rows,
                       128,
                       heads,
                       2,
                       CU_TENSOR_MAP_DATA_TYPE_INT32,
                       CU_TENSOR_MAP_SWIZZLE_NONE,
                   }) ||
        !encode_2d(gates, work.weights,
                   {
                       heads,
                       rows,
                       64,
                       heads,
                       2,
                       CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                       CU_TENSOR_MAP_SWIZZLE_NONE,
                   }))
        return cudaErrorInvalidValue;
    const auto kernel =
        deep_gemm::sm100_paged_sparse_mqa_logits<heads, 64, 8, 2, 5, 5, 5, sms, 2, true>;
    if (const auto st = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             sizeof(ComputeStorage));
        st != cudaSuccess)
        return st;
    if (const auto st = cudaMemsetAsync(work.state, 0, state_bytes(rows), stream);
        st != cudaSuccess)
        return st;
    prepare_restricted<<<rows, 128, 0, stream>>>(reinterpret_cast<const uint32_t*>(queries),
                                                 static_cast<const __nv_bfloat16*>(weights), plan,
                                                 work);
    constexpr size_t meta_shared = (sizeof(MetaSmem) + 127) / 128 * 128;
    const ScheduleInput sched{
        static_cast<uint32_t>(plan.rows),
        static_cast<uint32_t>(plan.page_rows),
        work.lengths,
        work.offsets,
        reinterpret_cast<const uint32_t*>(plan.candidates),
        plan.pages,
    };
    metadata_kernel<<<plan.rows, threads, meta_shared, stream>>>(sched,
                                                                 {work.metadata, work.state});
    if (const auto st = cudaGetLastError(); st != cudaSuccess)
        return st;
    kernel<<<sms, get_num_threads(5), sizeof(ComputeStorage), stream>>>(
        width, kv_page_bytes, reinterpret_cast<nv_bfloat16*>(work.scores), plan.keys, work.metadata,
        q, scales, gates);
    select_restricted_cluster<<<rows * sel_blocks, threads, 0, stream>>>(plan, work);
    return cudaGetLastError();
}
size_t paged_index_score_scratch_bytes(int32_t rows, int32_t w) {
    Arena a{0};
    allocate_paged(a, static_cast<size_t>(rows), static_cast<size_t>(subpages_for(w)));
    return a.next + alignment - 1;
}
bool paged_index_score_supported() {
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr)
        return false;
    thread_local CUcontext cached = nullptr;
    thread_local bool ok = false;
    if (ctx != cached) {
        ok = sm100_supported(paged_smem);
        cached = ctx;
    }
    return ok;
}
cudaError_t launch_paged_index_score(const uint8_t* queries, const void* weights, IndexPlan plan,
                                     float weight_scale, cudaStream_t stream) {
    const auto base = reinterpret_cast<uintptr_t>(plan.selection_scratch);
    Arena a{(base + alignment - 1) & ~(alignment - 1)};
    const auto rows = static_cast<uint32_t>(plan.rows);
    const auto subpages = static_cast<uint32_t>(subpages_for(plan.score_stride));
    const auto work = allocate_paged(a, rows, subpages);
    constexpr auto fp4 = CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B;
    constexpr auto i32 = CU_TENSOR_MAP_DATA_TYPE_INT32;
    constexpr auto swz = CU_TENSOR_MAP_SWIZZLE_64B;
    constexpr auto none = CU_TENSOR_MAP_SWIZZLE_NONE;
    const auto phys =
        static_cast<uint64_t>(plan.physical_page_count) * (plan.page_rows / subpage_rows);
    const cuuint64_t k_shape[]{128, subpage_rows, phys};
    const cuuint64_t k_str[]{val_bytes, subpage_bytes};
    const cuuint32_t k_tile[]{128, subpage_rows, 1};
    constexpr cuuint32_t k_step[]{1, 1, 1};
    CUtensorMap mq{};
    CUtensorMap mqs{};
    CUtensorMap mk{};
    CUtensorMap mks{};
    CUtensorMap mw{};
    if (!encode_2d(mq, work.queries,
                   {128, uint64_t{heads} * rows, val_bytes, 128, heads * paged_q, fp4, swz}) ||
        !encode_2d(mqs, work.scales, {heads, rows, 128, heads, paged_q, i32, none}) ||
        !encode_2d(mw, work.weights,
                   {heads, rows, 128, heads, paged_q, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, none}) ||
        cuTensorMapEncodeTiled(&mk, fp4, 3, tma_address(plan.keys), k_shape, k_str, k_tile, k_step,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS ||
        !encode_2d(mks, plan.keys + (subpage_rows * int64_t{val_bytes}),
                   {subpage_rows, phys, subpage_bytes, subpage_rows, 1, i32, none}))
        return cudaErrorInvalidValue;
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr)
        return cudaErrorInvalidDevice;
    thread_local CUcontext configured = nullptr;
    if (ctx != configured) {
        if (const auto st = cudaFuncSetAttribute(
                paged_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, paged_smem);
            st != cudaSuccess)
            return st;
        configured = ctx;
    }
    prepare_paged_queries<<<rows, 128, 0, stream>>>(reinterpret_cast<const uint32_t*>(queries),
                                                    static_cast<const __nv_bfloat16*>(weights),
                                                    plan.spans, work);
    const auto per_page = static_cast<uint32_t>(plan.page_rows / subpage_rows);
    prepare_subpages<<<(subpages + 255) / 256, 256, 0, stream>>>(
        plan.pages + plan.physical_map_offset, per_page, work.subpages, subpages);
    deep_gemm::sched::sm100_paged_mqa_logits_metadata<paged_split, sms, paged_q, 256>
        <<<1, 256, ((2 * rows) + 9) * sizeof(uint32_t), stream>>>(rows, work.ends, work.starts,
                                                                  work.schedule);
    using Desc = cute::TmaDescriptor;
    paged_kernel<<<sms, 512, paged_smem, stream>>>(
        rows, static_cast<uint32_t>(plan.score_stride), subpages, work.ends, plan.scores,
        work.subpages, work.starts, work.schedule, weight_scale, std::bit_cast<Desc>(mq),
        std::bit_cast<Desc>(mqs), std::bit_cast<Desc>(mk), std::bit_cast<Desc>(mks),
        std::bit_cast<Desc>(mw));
    return cudaGetLastError();
}
}
