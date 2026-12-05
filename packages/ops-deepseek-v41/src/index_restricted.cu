#include "sglang/ops/detail/index_restricted.h"

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>
#include <deep_gemm/impls/sm100_sparse_mqa_logits.cuh>

namespace sglang::deepseek_v41::detail {
namespace {

using namespace deep_gemm::layout::sparse_mqa_logits;

constexpr int32_t width = 16384;
constexpr int32_t heads = 32;
constexpr int32_t sms = 148;
constexpr int32_t candidates = 2048;
constexpr int32_t threads = 256;
constexpr int32_t split_blocks = 80;
constexpr int32_t kv_page_bytes = 64 * 68;
constexpr size_t alignment = 256;
using ComputeStorage = SharedStorage<2, 8, 640, 2, 5, 5, cutlass::float_e2m1_t>;

struct Arena {
    uintptr_t next;

    template <typename T> T* take(size_t count) {
        auto* result = reinterpret_cast<T*>(next);
        next += ((count * sizeof(T)) + alignment - 1) & ~(alignment - 1);
        return result;
    }
};

struct Work {
    uint4* queries;
    uint32_t* scales;
    __nv_bfloat16* weights;
    uint32_t* lengths;
    uint32_t* offsets;
    __nv_bfloat16* scores;
    uint8_t* metadata;
    uint8_t* state;
};

size_t state_bytes(size_t rows) {
    return sizeof(WorkspaceState) + (rows * sizeof(QBlockInfo));
}

Work allocate(Arena& arena, size_t rows) {
    const size_t splits = rows * ((candidates + split_blocks - 1) / split_blocks);
    const size_t schedule = ((splits + sms - 1) / sms) * sms;
    const size_t metadata = sizeof(MetadataHeader) + (splits * sizeof(KVSplit<split_blocks>)) +
                            (schedule * sizeof(ScheduleEntry));
    return {
        arena.take<uint4>(rows * heads * 4),
        arena.take<uint32_t>(rows * heads),
        arena.take<__nv_bfloat16>(rows * heads),
        arena.take<uint32_t>(rows),
        arena.take<uint32_t>(rows),
        arena.take<__nv_bfloat16>((rows + (rows % 2)) * width),
        arena.take<uint8_t>(metadata),
        arena.take<uint8_t>(state_bytes(rows)),
    };
}

__global__ void prepare_restricted(const uint32_t* queries, const __nv_bfloat16* weights,
                                   IndexPlan plan, Work work) {
    using Reduce = cub::BlockReduce<int32_t, 128>;
    __shared__ Reduce::TempStorage reduction;
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto column = static_cast<int32_t>(threadIdx.x);
    const auto record = (static_cast<int64_t>(row) * heads) + (column / 4);
    const auto offset = (column % 4) * 4;
    const auto* input = queries + (record * 17) + offset;
    work.queries[(record * 4) + (column % 4)] = make_uint4(input[0], input[1], input[2], input[3]);
    if (offset == 0) {
        work.scales[record] = input[16];
        work.weights[record] = __hmul(weights[record], __float2bfloat16_rn(1.0F / 64.0F));
    }
    const auto span = plan.spans[row];
    const auto* roster = plan.candidates + (static_cast<int64_t>(row) * candidates);
    int32_t count = min(candidates, (span.global_visible + 7) / 8);
    for (int32_t i = column; i < count; i += static_cast<int32_t>(blockDim.x)) {
        if (roster[i] < 0 || roster[i] * 8 >= span.global_visible) {
            count = i;
        }
    }
    count = Reduce(reduction).Reduce(count, cuda::minimum<>());
    if (column == 0) {
        work.lengths[row] = static_cast<uint32_t>(count * 8);
        work.offsets[row] = static_cast<uint32_t>(span.page_offset);
    }
}

struct Map {
    void* data = nullptr;
    uint64_t x = 0;
    uint64_t y = 0;
    uint64_t stride = 0;
    uint32_t tile_y = 0;
    CUtensorMapDataType type = CU_TENSOR_MAP_DATA_TYPE_UINT8;
    CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE;
};

bool encode(CUtensorMap& output, Map map) {
    const cuuint64_t shape[]{map.x, map.y};
    const cuuint64_t stride[]{map.stride};
    const cuuint32_t tile[]{static_cast<uint32_t>(map.x), map.tile_y};
    constexpr cuuint32_t step[]{1, 1};
    return cuTensorMapEncodeTiled(&output, map.type, 2, map.data, shape, stride, tile, step,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, map.swizzle,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

__device__ uint32_t score_key(__nv_bfloat16 value) {
    uint32_t bits = __bfloat16_as_ushort(value);
    if ((bits & 0x7fffU) == 0) {
        bits = 0;
    }
    return bits ^ ((bits & 0x8000U) != 0 ? 0xffffU : 0x8000U);
}

struct Row {
    const __nv_bfloat16* scores;
    const int32_t* candidates;
    int32_t count;
    int32_t visible;
};

struct Cutoff {
    uint32_t key;
    int32_t ties;
};

struct EmitCounts {
    int32_t greater;
    int32_t ties;
};

constexpr int32_t selector_blocks = 4;
constexpr int32_t selector_warps = threads / 32;
constexpr int32_t selector_segment = width / selector_blocks;
constexpr int32_t selector_warp_span = selector_segment / selector_warps;
constexpr int32_t selector_items = selector_warp_span / 32;
constexpr int32_t selector_shards = 4;
constexpr int32_t selector_top = 512;
constexpr uint32_t selector_full_warp = 0xffffffffU;
constexpr uint32_t selector_invalid_key = 0;
constexpr uint32_t selector_unused_bin = 256;

struct SelectorStorage {
    int32_t shards[selector_shards][256];
    int32_t histogram[256];
    Cutoff cutoff;
    EmitCounts warp_counts[selector_warps];
    EmitCounts total;
};

__device__ uint32_t valid_score_key(__nv_bfloat16 value) {
    const uint32_t bits = __bfloat16_as_ushort(value);
    const uint32_t magnitude = bits & 0x7fffU;
    if (magnitude > 0x7f80U || bits == 0xff80U) {
        return selector_invalid_key;
    }
    return score_key(value);
}

using Cluster = cooperative_groups::cluster_group;

__device__ __forceinline__ Cutoff choose_histogram_cutoff(SelectorStorage& shared, Cutoff cutoff,
                                                          uint32_t shift) {
    int32_t bin = 255;
    int32_t remaining = cutoff.ties;
    while (bin > 0 && shared.histogram[bin] < remaining) {
        remaining -= shared.histogram[bin--];
    }
    return {cutoff.key | (static_cast<uint32_t>(bin) << shift), remaining};
}

__device__ Cutoff cluster_cutoff(SelectorStorage& shared, const uint32_t (&keys)[selector_items]) {
    const auto thread = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = thread / 32;
    const int32_t lane = thread % 32;
    Cutoff cutoff{0, selector_top};
    for (int32_t shift = 8; shift >= 0; shift -= 8) {
        const auto digit_shift = static_cast<uint32_t>(shift);
        for (auto& shard : shared.shards) {
            shard[threadIdx.x] = 0;
        }
        __syncthreads();
        const uint32_t mask = shift == 8 ? 0 : 0xff00U;
        auto* histogram = shared.shards[warp % selector_shards];
#pragma unroll
        for (uint32_t key : keys) {
            const uint32_t bin = key != selector_invalid_key && (key & mask) == cutoff.key
                                     ? (key >> digit_shift) & 255U
                                     : selector_unused_bin;
            const uint32_t matches = __match_any_sync(selector_full_warp, bin);
            if (bin != selector_unused_bin && lane == __ffs(static_cast<int32_t>(matches)) - 1) {
                atomicAdd(histogram + bin, __popc(matches));
            }
        }
        __syncthreads();
        int32_t sum = 0;
        for (const auto& shard : shared.shards) {
            sum += shard[threadIdx.x];
        }
        shared.histogram[threadIdx.x] = sum;
        Cluster::sync();
        if (Cluster::block_rank() == 0) {
            for (int32_t block = 1; block < selector_blocks; ++block) {
                sum += *Cluster::map_shared_rank(shared.histogram + threadIdx.x, block);
            }
            shared.histogram[threadIdx.x] = sum;
            __syncthreads();
            if (threadIdx.x == 0) {
                shared.cutoff = choose_histogram_cutoff(shared, cutoff, digit_shift);
            }
        }
        Cluster::sync();
        cutoff = *Cluster::map_shared_rank(&shared.cutoff, 0);
    }
    return cutoff;
}

__global__ void __attribute__((cluster_dims(selector_blocks, 1, 1)))
select_restricted_cluster(IndexPlan plan, Work work) {
    __shared__ SelectorStorage shared;
    const auto block = static_cast<int32_t>(Cluster::block_rank());
    const auto row_id = static_cast<int64_t>(blockIdx.x / selector_blocks);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = thread / 32;
    const int32_t lane = thread % 32;
    const Row row{
        work.scores + (row_id * width),
        plan.candidates + (row_id * candidates),
        static_cast<int32_t>(work.lengths[row_id]),
        plan.spans[row_id].global_visible,
    };
    const int32_t visible_tail = row.visible % candidate_block_width;
    const int32_t tail_block = row.visible / candidate_block_width;
    auto* out = plan.selected + (row_id * selector_top);
    if (row.count <= 0 || row.visible <= 0) {
        if (block < selector_top / threads) {
            out[(block * threads) + thread] = -1;
        }
        return;
    }
    if (block < selector_top / threads) {
        out[(block * threads) + thread] = -1;
    }
    const int32_t first = (block * selector_segment) + (warp * selector_warp_span) + lane;
    uint32_t keys[selector_items];
#pragma unroll
    for (int32_t i = 0; i < selector_items; ++i) {
        const int32_t position = first + (i * 32);
        const bool valid = position < row.count &&
                           (visible_tail == 0 || position % candidate_block_width < visible_tail ||
                            row.candidates[position / candidate_block_width] < tail_block);
        keys[i] = valid ? valid_score_key(row.scores[position]) : selector_invalid_key;
    }
    const Cutoff cutoff = cluster_cutoff(shared, keys);
    EmitCounts counts{};
#pragma unroll
    for (uint32_t key : keys) {
        counts.greater +=
            __popc(__ballot_sync(selector_full_warp, static_cast<int>(key > cutoff.key)));
        const bool equal = key != selector_invalid_key && key == cutoff.key;
        counts.ties += __popc(__ballot_sync(selector_full_warp, static_cast<int>(equal)));
    }
    if (lane == 0) {
        shared.warp_counts[warp] = counts;
    }
    __syncthreads();
    if (thread == 0) {
        EmitCounts total{};
        for (const auto& part : shared.warp_counts) {
            total.greater += part.greater;
            total.ties += part.ties;
        }
        shared.total = total;
    }
    Cluster::sync();
    int32_t written = 0;
    int32_t ties = 0;
    for (int32_t previous = 0; previous < block; ++previous) {
        const EmitCounts part = *Cluster::map_shared_rank(&shared.total, previous);
        written += part.greater;
        ties += part.ties;
    }
    for (int32_t previous = 0; previous < warp; ++previous) {
        written += shared.warp_counts[previous].greater;
        ties += shared.warp_counts[previous].ties;
    }
    written += min(ties, cutoff.ties);
    const uint32_t previous_lanes = (1U << static_cast<uint32_t>(lane)) - 1U;
    for (int32_t i = 0; i < selector_items && written < selector_top; ++i) {
        const uint32_t key = keys[i];
        const bool equal = key != selector_invalid_key && key == cutoff.key;
        const uint32_t equal_lanes = __ballot_sync(selector_full_warp, static_cast<int>(equal));
        const bool chosen = key > cutoff.key ||
                            (equal && ties + __popc(equal_lanes & previous_lanes) < cutoff.ties);
        const uint32_t selected_lanes = __ballot_sync(selector_full_warp, static_cast<int>(chosen));
        if (chosen) {
            const int32_t position = first + (i * 32);
            out[written + __popc(selected_lanes & previous_lanes)] =
                (row.candidates[position / 8] * 8) + (position % 8);
        }
        ties += __popc(equal_lanes);
        written += __popc(selected_lanes);
    }
    Cluster::sync();
}
}

size_t restricted_index_workspace(int32_t rows) {
    Arena arena{0};
    allocate(arena, static_cast<size_t>(rows));
    return arena.next + alignment - 1;
}

bool restricted_index_supported() {
    CUcontext context = nullptr;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) {
        return false;
    }
    thread_local CUcontext cached_context = nullptr;
    thread_local bool supported = false;
    if (context != cached_context) {
        CUdevice device = 0;
        int32_t count = 0;
        int32_t shared = 0;
        supported =
            cuCtxGetDevice(&device) == CUDA_SUCCESS &&
            cuDeviceGetAttribute(&count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device) ==
                CUDA_SUCCESS &&
            count == sms &&
            cuDeviceGetAttribute(&shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                                 device) == CUDA_SUCCESS &&
            shared >= static_cast<int32_t>(sizeof(ComputeStorage));
        cached_context = context;
    }
    return supported;
}

cudaError_t launch_restricted_index(const uint8_t* queries, const void* weights, IndexPlan plan,
                                    cudaStream_t stream) {
    const auto base = reinterpret_cast<uintptr_t>(plan.scores);
    Arena arena{(base + alignment - 1) & ~(alignment - 1)};
    const auto rows = static_cast<uint64_t>(plan.rows);
    const Work work = allocate(arena, rows);
    CUtensorMap q{};
    CUtensorMap scales{};
    CUtensorMap gates{};
    if (!encode(q,
                {
                    work.queries,
                    128,
                    heads * rows,
                    64,
                    2 * heads,
                    CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B,
                    CU_TENSOR_MAP_SWIZZLE_64B,
                }) ||
        !encode(scales, {work.scales, heads, rows, 128, 2, CU_TENSOR_MAP_DATA_TYPE_INT32}) ||
        !encode(gates, {work.weights, heads, rows, 64, 2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16})) {
        return cudaErrorInvalidValue;
    }
    const auto kernel =
        deep_gemm::sm100_paged_sparse_mqa_logits<heads, 64, 8, 2, 5, 5, 5, sms, 2, true>;
    auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       sizeof(ComputeStorage));
    if (status != cudaSuccess) {
        return status;
    }
    status = cudaMemsetAsync(work.state, 0, state_bytes(rows), stream);
    if (status != cudaSuccess) {
        return status;
    }
    prepare_restricted<<<rows, 128, 0, stream>>>(reinterpret_cast<const uint32_t*>(queries),
                                                 static_cast<const __nv_bfloat16*>(weights), plan,
                                                 work);
    status =
        schedule_restricted(plan, work.lengths, work.offsets, work.metadata, work.state, stream);
    if (status != cudaSuccess) {
        return status;
    }
    kernel<<<sms, get_num_threads(5), sizeof(ComputeStorage), stream>>>(
        width, kv_page_bytes, reinterpret_cast<nv_bfloat16*>(work.scores), plan.keys, work.metadata,
        q, scales, gates);
    select_restricted_cluster<<<rows * selector_blocks, threads, 0, stream>>>(plan, work);
    return cudaGetLastError();
}

}
