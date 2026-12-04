#include "sglang/ops/detail/index_restricted.h"

#include <cutlass/arch/memory_sm80.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/layout/sparse_mqa_logits.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm::sched::sparse_mqa_logits {
namespace {

using namespace layout::sparse_mqa_logits;

template <uint32_t BLOCK_Q, uint32_t NUM_MAX_SPARSE_BLOCKS, uint32_t kNumKVBlocksPerSplit,
          uint32_t kNumKVSplitsPerEntry, uint32_t kNumThreads>
struct SharedStorage {
    static constexpr uint32_t kNumMaxMergedKVBlocks = BLOCK_Q * NUM_MAX_SPARSE_BLOCKS;
    static constexpr uint32_t kNumMaxKVSplits =
        math::constexpr_ceil_div(kNumMaxMergedKVBlocks, kNumKVBlocksPerSplit);
    static constexpr uint32_t kNumWarps = kNumThreads / 32;

    uint32_t logical_kv_block_indices[BLOCK_Q][NUM_MAX_SPARSE_BLOCKS];
    uint32_t packed_slots_by_merged_kv_block[kNumMaxMergedKVBlocks];
    uint32_t packed_slot_bases_by_kv_split[kNumMaxKVSplits];
    uint32_t warp_sums[kNumWarps];
    uint32_t num_waves;
    uint32_t kv_split_histograms[kNumWarps][kNumKVSplitsPerEntry + 1];
    struct alignas(16) {
        uint32_t q_token_base;
        uint32_t num_q_tokens;
        uint32_t num_kv_blocks[BLOCK_Q];
        uint32_t kv_split_base;
    } q_block;
    uint32_t is_last_cta;
};

template <uint32_t kNumSMs, uint32_t kNumKVSplitsPerEntry, typename smem_t>
__device__ __forceinline__ void balance_wave_entries(ScheduleEntry* schedule_entries,
                                                     const uint32_t num_waves, smem_t& smem) {
    __syncthreads();
    if (num_waves == 1)
        return;
    const uint32_t lane_idx = ptx::get_lane_idx();
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();

    for (uint32_t wave_idx = warp_idx; wave_idx < num_waves; wave_idx += smem_t::kNumWarps) {
        constexpr uint32_t kNumEntriesPerLane = math::constexpr_ceil_div(kNumSMs, 32U);
        auto* const histogram = smem.kv_split_histograms[warp_idx];
        auto* const wave_entries = schedule_entries + (static_cast<size_t>(wave_idx) * kNumSMs);
        ScheduleEntry entries[kNumEntriesPerLane];
        uint32_t ranks[kNumEntriesPerLane];

#pragma unroll
        for (uint32_t sm_idx = lane_idx, entry_idx = 0; sm_idx < kNumSMs; sm_idx += 32, ++entry_idx)
            entries[entry_idx] = wave_entries[sm_idx];
        for (uint32_t num_kv_splits = lane_idx; num_kv_splits <= kNumKVSplitsPerEntry;
             num_kv_splits += 32)
            histogram[num_kv_splits] = 0;
        __syncwarp();

#pragma unroll
        for (uint32_t sm_idx = lane_idx, entry_idx = 0; sm_idx < kNumSMs; sm_idx += 32, ++entry_idx)
            ranks[entry_idx] = atomicAdd(histogram + entries[entry_idx].kv_split_end -
                                             entries[entry_idx].kv_split_begin,
                                         1U);
        __syncwarp();

        if (cute::elect_one_sync()) {
            uint32_t rank_begin = 0;
            for (uint32_t num_kv_splits = 0; num_kv_splits <= kNumKVSplitsPerEntry;
                 ++num_kv_splits) {
                const uint32_t frequency = histogram[num_kv_splits];
                histogram[num_kv_splits] = rank_begin;
                rank_begin += frequency;
            }
        }
        __syncwarp();

#pragma unroll
        for (uint32_t sm_idx = lane_idx, entry_idx = 0; sm_idx < kNumSMs;
             sm_idx += 32, ++entry_idx) {
            const uint32_t rank =
                histogram[entries[entry_idx].kv_split_end - entries[entry_idx].kv_split_begin] +
                ranks[entry_idx];

            const uint32_t dst_sm_idx =
                num_waves == 2 and wave_idx == 1
                    ? kNumSMs - 1 - rank
                    : (rank + kNumSMs - ((wave_idx * kNumSMs) / num_waves)) % kNumSMs;
            wave_entries[dst_sm_idx] = entries[entry_idx];
        }
    }
}

template <uint32_t BLOCK_Q, uint32_t kNumKVSplitsPerEntry, uint32_t kNumSMs, uint32_t kNumThreads,
          typename smem_t>
__device__ __forceinline__ uint32_t build_paged_schedule(ScheduleEntry* schedule_entries,
                                                         const QBlockInfo* q_block_infos,
                                                         const uint32_t num_q_tokens,
                                                         const uint32_t* indices, smem_t& smem) {
    uint32_t num_entries = 0;
    for (uint32_t q_token_begin = 0; q_token_begin < num_q_tokens; q_token_begin += kNumThreads) {
        const uint32_t q_token_idx = q_token_begin + threadIdx.x;
        const auto q_block_info =
            q_token_idx < num_q_tokens ? q_block_infos[q_token_idx] : QBlockInfo(0, 0);
        const uint32_t num_kv_splits = q_block_info.num_kv_splits;
        const uint32_t num_q_entries = math::ceil_div(num_kv_splits, kNumKVSplitsPerEntry);
        uint32_t num_batch_entries = 0;
        const uint32_t entry_begin =
            num_entries +
            math::cta_exclusive_sum<kNumThreads>(num_q_entries, smem.warp_sums, num_batch_entries);

        const uint32_t kv_splits_per_entry = num_q_entries == 0 ? 0 : num_kv_splits / num_q_entries;
        const uint32_t num_larger_entries = num_q_entries == 0 ? 0 : num_kv_splits % num_q_entries;
        const uint32_t num_q_block_tokens =
            q_token_idx + 1 < num_q_tokens and indices[q_token_idx + 1] == indices[q_token_idx]
                ? BLOCK_Q
                : 1;
        uint32_t kv_split_begin = q_block_info.kv_split_base;
        for (uint32_t q_entry_idx = 0; q_entry_idx < num_q_entries; ++q_entry_idx) {
            const uint32_t kv_split_end =
                kv_split_begin + kv_splits_per_entry + (q_entry_idx < num_larger_entries);
            schedule_entries[entry_begin + q_entry_idx] =
                ScheduleEntry(kv_split_begin, kv_split_end, q_token_idx, num_q_block_tokens);
            kv_split_begin = kv_split_end;
        }
        num_entries += num_batch_entries;
        __syncthreads();
    }

    const uint32_t num_waves = cute::max(1U, math::ceil_div(num_entries, kNumSMs));
    for (uint32_t entry_idx = num_entries + threadIdx.x; entry_idx < num_waves * kNumSMs;
         entry_idx += kNumThreads)
        schedule_entries[entry_idx] = ScheduleEntry(0, 0, 0, 0);

    balance_wave_entries<kNumSMs, kNumKVSplitsPerEntry>(schedule_entries, num_waves, smem);
    return num_waves;
}

constexpr uint32_t BLOCK_Q = 2;
constexpr uint32_t SPARSE_BLOCK_KV = 8;
constexpr uint32_t NUM_MAX_SPARSE_BLOCKS = 2048;
constexpr uint32_t kNumKVBlocksPerSplit = 80;
constexpr uint32_t kNumKVSplitsPerEntry = 8;
constexpr uint32_t kNumSMs = 148;
constexpr uint32_t kNumThreads = 256;
constexpr uint32_t kPresentBit = 1U << (kNumSparseSlotBits - 1);
constexpr uint32_t kSlotIndexMask = kPresentBit - 1;
using smem_t = SharedStorage<BLOCK_Q, NUM_MAX_SPARSE_BLOCKS, kNumKVBlocksPerSplit,
                             kNumKVSplitsPerEntry, kNumThreads>;
constexpr uint32_t kNumKVBlocksPerThread =
    math::constexpr_ceil_div(smem_t::kNumMaxMergedKVBlocks, kNumThreads);
using Split = KVSplit<kNumKVBlocksPerSplit>;

struct ScheduleInput {
    uint32_t num_q_tokens;
    uint32_t native_page_rows;
    const uint32_t* context_lens;
    const int32_t* block_table;
    const uint32_t* indices;
    const uint32_t* rosters;
};

struct ScheduleOutput {
    uint8_t* metadata;
    uint8_t* workspace;
};

struct QueryBlock {
    uint32_t base;
    uint32_t tokens;
    uint32_t lengths[BLOCK_Q];
};

struct SplitRange {
    uint32_t begin;
    uint32_t size;
};

__device__ __forceinline__ void collect_queries(smem_t& smem, WorkspaceState* workspace_state,
                                                uint32_t& q_token_idx, ScheduleInput input,
                                                uint32_t thread_idx) {
    const auto num_q_tokens = input.num_q_tokens;
    const auto* indices = input.indices;
    if (thread_idx == 0) {
        smem.q_block.num_q_tokens = 0;
        while (q_token_idx < num_q_tokens) {
            const uint32_t request_idx = indices[q_token_idx];

            uint32_t request_q_token_base = q_token_idx;
            while (request_q_token_base > 0 and indices[request_q_token_base - 1] == request_idx)
                --request_q_token_base;
            if ((q_token_idx - request_q_token_base) % BLOCK_Q != 0) {
                q_token_idx = gridDim.x + ptx::atomic_add(&workspace_state->next_q_offset, 1U);
                continue;
            }
            const uint32_t num_q_block_tokens =
                q_token_idx + 1 < num_q_tokens and indices[q_token_idx + 1] == request_idx ? BLOCK_Q
                                                                                           : 1;
            const auto get_num_kv_blocks = [&](uint32_t row) {
                return cute::min(
                    uint32_t{NUM_MAX_SPARSE_BLOCKS},
                    math::ceil_div(input.context_lens[row], uint32_t{SPARSE_BLOCK_KV}));
            };
            smem.q_block.q_token_base = q_token_idx;
            smem.q_block.num_q_tokens = num_q_block_tokens;
            smem.q_block.num_kv_blocks[0] = get_num_kv_blocks(q_token_idx);
            smem.q_block.num_kv_blocks[1] =
                num_q_block_tokens == BLOCK_Q ? get_num_kv_blocks(q_token_idx + 1) : 0;
            break;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void load_rosters(smem_t& smem, const uint32_t* sparse_kv_block_indices,
                                             QueryBlock query, uint32_t thread_idx) {
#pragma unroll
    for (uint32_t q_token_offset = 0; q_token_offset < BLOCK_Q; ++q_token_offset) {
        const auto row = static_cast<uint64_t>(query.base) + q_token_offset;
        const auto* const src = sparse_kv_block_indices + (row * NUM_MAX_SPARSE_BLOCKS);
        auto* const dst = smem.logical_kv_block_indices[q_token_offset];
        const uint32_t num_kv_blocks = query.lengths[q_token_offset];
        for (uint32_t q_slot_idx = thread_idx * 4; q_slot_idx < num_kv_blocks;
             q_slot_idx += kNumThreads * 4)
            ptx::cp_async_cg<256>(reinterpret_cast<const uint4*>(src + q_slot_idx),
                                  reinterpret_cast<uint4*>(dst + q_slot_idx));
    }
    cutlass::arch::cp_async_fence();
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();
}

__device__ __forceinline__ void
merge_rosters(smem_t& smem, QueryBlock query, uint32_t thread_idx,
              uint32_t (&packed_slots_in_thread)[kNumKVBlocksPerThread],
              uint32_t& num_merged_kv_blocks_in_thread) {
    const uint32_t num_kv_blocks_in_q0 = query.lengths[0];
    const uint32_t num_kv_blocks_in_q1 = query.lengths[1];
    const uint32_t num_input_kv_blocks = num_kv_blocks_in_q0 + num_kv_blocks_in_q1;
    const uint32_t merge_begin = thread_idx * num_input_kv_blocks / kNumThreads;
    const uint32_t merge_end = (thread_idx + 1) * num_input_kv_blocks / kNumThreads;
    uint32_t lo = cute::max(merge_begin, num_kv_blocks_in_q1) - num_kv_blocks_in_q1;
    uint32_t hi = cute::min(merge_begin, num_kv_blocks_in_q0);
    while (lo < hi) {
        const uint32_t q0_slot_idx = (lo + hi) / 2;
        const uint32_t q1_slot_idx = merge_begin - q0_slot_idx;
        if (q1_slot_idx > 0 and q0_slot_idx < num_kv_blocks_in_q0 and
            ptx::ld_shared(smem.logical_kv_block_indices[1] + q1_slot_idx - 1) >=
                ptx::ld_shared(smem.logical_kv_block_indices[0] + q0_slot_idx))
            lo = q0_slot_idx + 1;
        else
            hi = q0_slot_idx;
    }
    uint32_t q0_slot_idx = lo;
    uint32_t q1_slot_idx = merge_begin - lo;
    uint32_t num_remaining_inputs = merge_end - merge_begin;
    num_merged_kv_blocks_in_thread = 0;

    if (num_remaining_inputs > 0 and q0_slot_idx > 0 and q1_slot_idx < num_kv_blocks_in_q1 and
        ptx::ld_shared(smem.logical_kv_block_indices[0] + q0_slot_idx - 1) ==
            ptx::ld_shared(smem.logical_kv_block_indices[1] + q1_slot_idx)) {
        ++q1_slot_idx;
        --num_remaining_inputs;
    }

    const auto pack_slot = [](const uint32_t q_slot_idx, const bool is_present) {
        return q_slot_idx | (is_present ? kPresentBit : 0U);
    };
#pragma unroll
    for (auto& packed_slot : packed_slots_in_thread) {
        if (num_remaining_inputs == 0)
            continue;
        const uint32_t q0_logical_kv_block_idx =
            q0_slot_idx < num_kv_blocks_in_q0
                ? ptx::ld_shared(smem.logical_kv_block_indices[0] + q0_slot_idx)
                : ~0U;
        const uint32_t q1_logical_kv_block_idx =
            q1_slot_idx < num_kv_blocks_in_q1
                ? ptx::ld_shared(smem.logical_kv_block_indices[1] + q1_slot_idx)
                : ~0U;
        const bool in_q0 = q0_logical_kv_block_idx <= q1_logical_kv_block_idx;
        const bool in_q1 = q1_logical_kv_block_idx <= q0_logical_kv_block_idx;

        const auto q0_count = in_q0 ? 1U : 0U;
        const auto q1_count = (in_q1 && num_remaining_inputs > q0_count) ? 1U : 0U;
        packed_slot =
            pack_slot(q0_slot_idx, in_q0) | (pack_slot(q1_slot_idx, in_q1) << kNumSparseSlotBits);
        ++num_merged_kv_blocks_in_thread;
        q0_slot_idx += q0_count;
        q1_slot_idx += q1_count;
        num_remaining_inputs -= q0_count + q1_count;
    }
    DG_DEVICE_ASSERT(num_remaining_inputs == 0);
}

__device__ __forceinline__ void
publish_split_bases(smem_t& smem, SplitRange merged,
                    const uint32_t (&slots)[kNumKVBlocksPerThread]) {
#pragma unroll
    for (uint32_t i = 0; i < kNumKVBlocksPerThread; ++i) {
        if (i >= merged.size)
            continue;
        const uint32_t index = merged.begin + i;
        if (index % kNumKVBlocksPerSplit == 0) {
            smem.packed_slot_bases_by_kv_split[index / kNumKVBlocksPerSplit] =
                slots[i] & (kSlotIndexMask | (kSlotIndexMask << kNumSparseSlotBits));
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void publish_query_split(smem_t& smem, WorkspaceState* workspace_state,
                                                    QBlockInfo* q_block_infos, QueryBlock query,
                                                    uint32_t split_count) {
    if (threadIdx.x == 0) {
        smem.q_block.kv_split_base =
            split_count == 0 ? 0 : ptx::atomic_add(&workspace_state->num_kv_splits, split_count);
        q_block_infos[query.base] = QBlockInfo(smem.q_block.kv_split_base, split_count);
        if (query.tokens == BLOCK_Q)
            q_block_infos[query.base + 1] = QBlockInfo(0, 0);
    }
}

__device__ __forceinline__ uint32_t split_slot_offset(uint32_t slot, SplitRange range) {
    if (range.size == 0U) {
        return kInvalidSparseSlot;
    }
    const uint32_t offset = slot - range.begin;
    DG_DEVICE_ASSERT(offset < kInvalidSparseSlot);
    return offset;
}

__device__ __forceinline__ void
emit_splits(smem_t& smem, WorkspaceState* workspace_state, QBlockInfo* q_block_infos,
            Split* kv_splits, ScheduleInput input, QueryBlock query, uint32_t thread_idx,
            const uint32_t (&packed_slots_in_thread)[kNumKVBlocksPerThread],
            uint32_t num_merged_kv_blocks_in_thread) {
    uint32_t num_merged_kv_blocks = 0;
    const uint32_t merged_kv_block_base = math::cta_exclusive_sum<kNumThreads>(
        num_merged_kv_blocks_in_thread, smem.warp_sums, num_merged_kv_blocks);
    const uint32_t num_kv_splits_in_q_block =
        math::ceil_div(num_merged_kv_blocks, kNumKVBlocksPerSplit);
    publish_query_split(smem, workspace_state, q_block_infos, query, num_kv_splits_in_q_block);
    publish_split_bases(smem, {merged_kv_block_base, num_merged_kv_blocks_in_thread},
                        packed_slots_in_thread);

    const uint32_t kv_split_base = smem.q_block.kv_split_base;
    const auto write_merged_kv_block = [&](const uint32_t merged_kv_block_idx,
                                           const uint32_t packed_slots) {
        const uint32_t kv_split_offset = merged_kv_block_idx / kNumKVBlocksPerSplit;
        const uint32_t kv_split_idx = kv_split_base + kv_split_offset;
        const uint32_t kv_block_idx_in_split = merged_kv_block_idx % kNumKVBlocksPerSplit;

        const auto packed_slot_bases =
            ptx::ld_shared(smem.packed_slot_bases_by_kv_split + kv_split_offset);
        const uint32_t q0_slot_idx = packed_slots & kSlotIndexMask;
        const uint32_t q1_slot_idx = (packed_slots >> kNumSparseSlotBits) & kSlotIndexMask;
        const uint32_t q0_slot_base = packed_slot_bases & kSlotIndexMask;
        const uint32_t q1_slot_base = (packed_slot_bases >> kNumSparseSlotBits) & kSlotIndexMask;
        const bool in_q0 = (packed_slots & kPresentBit) != 0;
        const bool in_q1 = ((packed_slots >> kNumSparseSlotBits) & kPresentBit) != 0;
        const uint32_t logical_kv_block_idx =
            in_q0 ? ptx::ld_shared(smem.logical_kv_block_indices[0] + q0_slot_idx)
                  : ptx::ld_shared(smem.logical_kv_block_indices[1] + q1_slot_idx);
        const uint32_t kNumKVBlocksPerPage = input.native_page_rows / SPARSE_BLOCK_KV;
        const uint32_t logical_page_idx = logical_kv_block_idx / kNumKVBlocksPerPage;
        const uint64_t block_table_idx = input.indices[query.base] + logical_page_idx;
        const auto page = static_cast<uint32_t>(input.block_table[block_table_idx]);
        const uint32_t physical_kv_block_idx =
            (page * kNumKVBlocksPerPage) + (logical_kv_block_idx % kNumKVBlocksPerPage);
        const uint32_t q0_slot_offset =
            split_slot_offset(q0_slot_idx, {q0_slot_base, in_q0 ? 1U : 0U});
        const uint32_t q1_slot_offset =
            split_slot_offset(q1_slot_idx, {q1_slot_base, in_q1 ? 1U : 0U});
        if (kv_block_idx_in_split == 0) {
            const uint32_t count = cute::min(uint32_t{kNumKVBlocksPerSplit},
                                             num_merged_kv_blocks - merged_kv_block_idx);
            kv_splits[kv_split_idx].header =
                KVSplitHeader(query.base, count, false, false, q0_slot_base,
                              query.tokens == BLOCK_Q ? q1_slot_base : ~0U);
        }
        kv_splits[kv_split_idx].kv_block_infos[kv_block_idx_in_split] =
            KVBlockInfo(physical_kv_block_idx, q0_slot_offset, q1_slot_offset);
    };

#pragma unroll
    for (uint32_t merged_kv_block_offset_in_thread = 0;
         merged_kv_block_offset_in_thread < kNumKVBlocksPerThread;
         ++merged_kv_block_offset_in_thread) {
        if (merged_kv_block_offset_in_thread >= num_merged_kv_blocks_in_thread)
            continue;
        const uint32_t merged_kv_block_idx =
            merged_kv_block_base + merged_kv_block_offset_in_thread;
        write_merged_kv_block(merged_kv_block_idx,
                              packed_slots_in_thread[merged_kv_block_offset_in_thread]);
    }

    for (uint32_t padded_kv_block_slot_idx = num_merged_kv_blocks + thread_idx;
         padded_kv_block_slot_idx < num_kv_splits_in_q_block * kNumKVBlocksPerSplit;
         padded_kv_block_slot_idx += kNumThreads) {
        kv_splits[kv_split_base + (padded_kv_block_slot_idx / kNumKVBlocksPerSplit)]
            .kv_block_infos[padded_kv_block_slot_idx % kNumKVBlocksPerSplit] =
            KVBlockInfo(0, kInvalidSparseSlot, kInvalidSparseSlot);
    }
}

__device__ __forceinline__ void publish_schedule(smem_t& smem, WorkspaceState* workspace_state,
                                                 const QBlockInfo* q_block_infos, Split* kv_splits,
                                                 uint8_t* metadata, uint32_t num_q_tokens,
                                                 const uint32_t* indices, uint32_t thread_idx) {
    if (thread_idx == 0) {
        smem.is_last_cta =
            (ptx::atomic_add_rel(&workspace_state->num_finished_ctas, 1U) + 1 == gridDim.x) ? 1U
                                                                                            : 0U;
        if (smem.is_last_cta != 0)
            ptx::ld_acq(&workspace_state->num_finished_ctas);
    }
    __syncthreads();
    if (smem.is_last_cta == 0)
        return;

    const uint32_t total_kv_splits = workspace_state->num_kv_splits;
    auto* const schedule_entries = reinterpret_cast<ScheduleEntry*>(kv_splits + total_kv_splits);
    const uint32_t num_waves =
        build_paged_schedule<BLOCK_Q, kNumKVSplitsPerEntry, kNumSMs, kNumThreads>(
            schedule_entries, q_block_infos, num_q_tokens, indices, smem);
    if (thread_idx == 0) {
        auto* const header = reinterpret_cast<MetadataHeader*>(metadata);
        header->num_kv_splits = total_kv_splits;
        header->num_waves = num_waves;
        header->use_unaligned_ks = 0U;
        header->num_sms = kNumSMs;
        workspace_state->num_kv_splits = 0;
        workspace_state->next_q_offset = 0;
        workspace_state->num_finished_ctas = 0;
    }
}

__global__ __launch_bounds__(kNumThreads,
                             4) void sm100_sparse_mqa_logits_metadata(ScheduleInput input,
                                                                      ScheduleOutput output) {
    const uint32_t thread_idx = threadIdx.x;
    cudaGridDependencySynchronize();
    auto* workspace_state = reinterpret_cast<WorkspaceState*>(output.workspace);
    auto* q_block_infos = reinterpret_cast<QBlockInfo*>(output.workspace + sizeof(WorkspaceState));
    auto* kv_splits = reinterpret_cast<Split*>(output.metadata + sizeof(MetadataHeader));
    alignas(16) extern __shared__ uint8_t storage[];
    auto& smem = *reinterpret_cast<smem_t*>(storage);
    uint32_t q_token_idx = blockIdx.x;
    while (true) {
        collect_queries(smem, workspace_state, q_token_idx, input, thread_idx);
        if (smem.q_block.num_q_tokens == 0)
            break;
        const QueryBlock query{
            smem.q_block.q_token_base,
            smem.q_block.num_q_tokens,
            {smem.q_block.num_kv_blocks[0], smem.q_block.num_kv_blocks[1]},
        };
        load_rosters(smem, input.rosters, query, thread_idx);
        uint32_t packed_slots_in_thread[kNumKVBlocksPerThread];
        uint32_t num_merged_kv_blocks_in_thread = 0;
        merge_rosters(smem, query, thread_idx, packed_slots_in_thread,
                      num_merged_kv_blocks_in_thread);
        emit_splits(smem, workspace_state, q_block_infos, kv_splits, input, query, thread_idx,
                    packed_slots_in_thread, num_merged_kv_blocks_in_thread);
        if (thread_idx == 0)
            q_token_idx = gridDim.x + ptx::atomic_add(&workspace_state->next_q_offset, 1U);
    }
    publish_schedule(smem, workspace_state, q_block_infos, kv_splits, output.metadata,
                     input.num_q_tokens, input.indices, thread_idx);
}

}
}

namespace sglang::deepseek_v41::detail {

cudaError_t schedule_restricted(IndexPlan plan, const uint32_t* lengths, const uint32_t* offsets,
                                uint8_t* metadata, uint8_t* state, cudaStream_t stream) {
    using namespace deep_gemm::sched::sparse_mqa_logits;
    using Storage = deep_gemm::sched::sparse_mqa_logits::SharedStorage<2, 2048, 80, 8, 256>;
    constexpr size_t shared = (sizeof(Storage) + 127) / 128 * 128;
    sm100_sparse_mqa_logits_metadata<<<plan.rows, 256, shared, stream>>>(
        {
            static_cast<uint32_t>(plan.rows),
            static_cast<uint32_t>(plan.page_rows),
            lengths,
            plan.pages,
            offsets,
            reinterpret_cast<const uint32_t*>(plan.candidates),
        },
        {
            metadata,
            state,
        });
    return cudaGetLastError();
}

}
