#include <cooperative_groups.h>

namespace sglang::deepseek_v41 {
namespace {
namespace cg = cooperative_groups;

constexpr int cluster_blocks = 8;
constexpr int cluster_threads = 256;
constexpr int cluster_warps = cluster_threads / 32;
constexpr int rows_per_block = 24576;
constexpr int cluster_capacity = cluster_blocks * rows_per_block;
constexpr uint32_t masked_key = 0x007fffffU;
constexpr uint32_t positive_inf_key = 0xff800000U;
constexpr uint32_t full_warp = 0xffffffffU;
constexpr unsigned no_digit = 256;

struct ClusterSelection {
    int32_t shards[cluster_warps][cluster_threads];
    int32_t histogram[cluster_threads];
    SegmentPrefix warps[cluster_warps];
    SegmentPrefix total;
    RadixState cutoff;
};

__device__ uint32_t digit_for(uint32_t key, RadixState cutoff, int shift) {
    const uint32_t mask = shift == 24 ? 0 : full_warp << (shift + 8);
    return (key & mask) == cutoff.threshold ? (key >> shift) & 255U : no_digit;
}

__device__ bool native_valid_key(uint32_t key) {
    return key > masked_key && key <= positive_inf_key;
}

__device__ RadixState pick_cutoff(ClusterSelection& shared, RadixState cutoff, int shift) {
    int32_t bucket = 255;
    while (bucket > 0 && cutoff.ties > shared.histogram[bucket]) {
        cutoff.ties -= shared.histogram[bucket--];
    }
    cutoff.threshold |= static_cast<uint32_t>(bucket) << shift;
    return cutoff;
}

__device__ __forceinline__ RadixState cluster_cutoff(ClusterSelection& shared,
                                                     const uint32_t* cached_keys, int32_t local,
                                                     int32_t keep) {
    const auto cluster = cg::this_cluster();
    const auto block = static_cast<int32_t>(cluster.block_rank());
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = t % 32;
    const int32_t warp = t / 32;
    RadixState cutoff{0, keep};
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (auto& shard : shared.shards) {
            shard[t] = 0;
        }
        __syncthreads();
        for (int32_t base = 0; base < local; base += cluster_threads) {
            const int32_t i = base + t;
            const uint32_t digit = i < local ? digit_for(cached_keys[i], cutoff, shift) : no_digit;
            const uint32_t match = __match_any_sync(full_warp, digit);
            if (digit != no_digit && lane == __ffs(static_cast<int32_t>(match)) - 1) {
                atomicAdd(shared.shards[warp] + digit, __popc(match));
            }
        }
        __syncthreads();
        int32_t sum = 0;
        for (const auto& shard : shared.shards) {
            sum += shard[t];
        }
        shared.histogram[t] = sum;
        cluster.sync();
        if (block == 0) {
            for (int32_t other = 1; other < cluster_blocks; ++other) {
                sum += *cluster.map_shared_rank(shared.histogram + t, other);
            }
            shared.histogram[t] = sum;
            __syncthreads();
            if (t == 0) {
                shared.cutoff = pick_cutoff(shared, cutoff, shift);
            }
        }
        cluster.sync();
        cutoff = *cluster.map_shared_rank(&shared.cutoff, 0);
        cluster.sync();
    }
    return cutoff;
}

__global__ void __attribute__((cluster_dims(cluster_blocks, 1, 1)))
select_index_cluster(IndexPlan plan, bool blocks) {
    __shared__ ClusterSelection shared;
    extern __shared__ uint32_t cached_keys[];
    const auto cluster = cg::this_cluster();
    const auto block = static_cast<int32_t>(cluster.block_rank());
    const auto row = static_cast<int32_t>(blockIdx.x / cluster_blocks);
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = t % 32;
    const int32_t warp = t / 32;
    const int32_t width = selection_width(plan, row);
    const int32_t count = max(0, selection_count(width, blocks));
    const int32_t keep = blocks ? plan.candidate_count : plan.top_k;
    auto* output =
        (blocks ? plan.candidate_output : plan.selected) + (static_cast<int64_t>(row) * keep);
    if (block == 0) {
        for (int32_t i = t; i < keep; i += cluster_threads) {
            output[i] = -1;
        }
    }
    if (count == 0) {
        return;
    }
    if (count > cluster_capacity) {
        asm volatile("trap;");
        return;
    }
    const int32_t warp_stride = ((count + (cluster_blocks * cluster_warps * 32) - 1) /
                                 (cluster_blocks * cluster_warps * 32)) *
                                32;
    const int32_t chunk = warp_stride * cluster_warps;
    const int32_t first = block * chunk;
    const int32_t local = max(0, min(chunk, count - first));
    const SelectionScores scores{
        .data = plan.scores + (static_cast<int64_t>(row) * plan.score_stride),
        .width = width,
        .select_blocks = blocks,
    };
    for (int32_t i = t; i < local; i += cluster_threads) {
        cached_keys[i] = ordered_key(selection_score(scores, first + i));
    }
    __syncthreads();

    RadixState cutoff{masked_key, 0};
    if (count > keep) {
        cutoff = cluster_cutoff(shared, cached_keys, local, keep);
    }
    const int32_t warp_begin = warp * warp_stride;
    const int32_t warp_end = min(warp_begin + warp_stride, local);
    SegmentPrefix counts{};
    for (int32_t base = warp_begin; base < warp_end; base += 32) {
        const int32_t i = base + lane;
        const uint32_t key = i < warp_end ? cached_keys[i] : masked_key;
        const bool valid = native_valid_key(key);
        counts.chosen += __popc(__ballot_sync(full_warp, valid && key > cutoff.threshold));
        counts.ties += __popc(__ballot_sync(full_warp, valid && key == cutoff.threshold));
    }
    if (lane == 0) {
        shared.warps[warp] = counts;
    }
    __syncthreads();
    if (t == 0) {
        SegmentPrefix total{};
        for (const auto& part : shared.warps) {
            total.chosen += part.chosen;
            total.ties += part.ties;
        }
        shared.total = total;
    }
    cluster.sync();
    SegmentPrefix offset{};
    for (int32_t other = 0; other < block; ++other) {
        const auto part = *cluster.map_shared_rank(&shared.total, other);
        offset.chosen += part.chosen;
        offset.ties += part.ties;
    }
    for (int32_t other = 0; other < warp; ++other) {
        const auto part = shared.warps[other];
        offset.chosen += part.chosen;
        offset.ties += part.ties;
    }
    int32_t written = offset.chosen + min(offset.ties, cutoff.ties);
    const uint32_t earlier = (1U << lane) - 1U;
    for (int32_t base = warp_begin; base < warp_end && written < keep; base += 32) {
        const int32_t i = base + lane;
        const uint32_t key = i < warp_end ? cached_keys[i] : masked_key;
        const bool valid = native_valid_key(key);
        const bool equal = valid && key == cutoff.threshold;
        const uint32_t equals = __ballot_sync(full_warp, equal);
        const bool chosen = (valid && key > cutoff.threshold) ||
                            (equal && offset.ties + __popc(equals & earlier) < cutoff.ties);
        const uint32_t selected = __ballot_sync(full_warp, chosen);
        if (chosen) {
            output[written + __popc(selected & earlier)] = first + i;
        }
        offset.ties += __popc(equals);
        written += __popc(selected);
    }
    cluster.sync();
}

void launch_cluster_selection(IndexPlan plan, bool blocks, cudaStream_t stream) {
    const size_t local_keys = rows_per_block / (blocks ? candidate_block_width : 1);
    select_index_cluster<<<plan.rows * cluster_blocks, cluster_threads,
                           local_keys * sizeof(uint32_t), stream>>>(plan, blocks);
}

__global__ void choose_index_selector(cudaGraphConditionalHandle route, const QuerySpan* spans,
                                      int32_t rows, int32_t stride) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    int32_t length = 0;
    for (int32_t row = t; row < rows; row += cluster_threads) {
        length = max(length, min(spans[row].global_visible, stride));
    }
    using Reduce = cub::BlockReduce<int32_t, cluster_threads>;
    __shared__ Reduce::TempStorage scratch;
    const int32_t peak = Reduce(scratch).Reduce(length, cuda::maximum<int32_t>{});
    if (t == 0) {
        cudaGraphSetConditional(route, peak <= cluster_capacity ? 0U : 1U);
    }
}

}
}
