#include "sglang/ops/detail/index_restricted.h"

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

__device__ int32_t valid_position(Row row, int32_t i) {
    if (i >= row.count) {
        return -1;
    }
    const int32_t logical = (row.candidates[i / 8] * 8) + (i % 8);
    return logical < row.visible && __bfloat162float(row.scores[i]) > -CUDART_INF_F ? logical : -1;
}

struct Cutoff {
    uint32_t key;
    int32_t ties;
};

__device__ Cutoff find_cutoff(Row row, int32_t* histogram) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    uint32_t prefix = 0;
    int32_t remaining = 512;
    __shared__ Cutoff result;
    for (int32_t shift = 8; shift >= 0; shift -= 8) {
        const auto shift_bits = static_cast<uint32_t>(shift);
        histogram[t] = 0;
        __syncthreads();
        for (int32_t i = t; i < width; i += threads) {
            uint32_t bin = 256;
            if (valid_position(row, i) >= 0) {
                const uint32_t key = score_key(row.scores[i]);
                if (shift == 8 || (key & 0xff00U) == prefix) {
                    bin = (key >> shift_bits) & 255U;
                }
            }
            const uint32_t matches = __match_any_sync(0xffffffffU, bin);
            if (bin < 256 && t % 32 == __ffs(static_cast<int32_t>(matches)) - 1) {
                atomicAdd(histogram + bin, static_cast<int32_t>(__popc(matches)));
            }
        }
        __syncthreads();
        if (t == 0) {
            int32_t bin = 255;
            while (bin > 0 && histogram[bin] < remaining) {
                remaining -= histogram[bin--];
            }
            result = {prefix | (static_cast<uint32_t>(bin) << shift_bits), remaining};
        }
        __syncthreads();
        prefix = result.key;
        remaining = result.ties;
        __syncthreads();
    }
    return {prefix, remaining};
}

struct EmitCounts {
    int32_t greater;
    int32_t ties;
};

__device__ EmitCounts warp_counts(Row row, Cutoff cutoff, int32_t begin, int32_t lane) {
    EmitCounts counts{};
    for (int32_t i = begin + lane; i < begin + (width / 8); i += 32) {
        const bool valid = valid_position(row, i) >= 0;
        const uint32_t key = valid ? score_key(row.scores[i]) : 0;
        counts.greater += __popc(__ballot_sync(0xffffffffU, (valid && key > cutoff.key) ? 1 : 0));
        counts.ties += __popc(__ballot_sync(0xffffffffU, (valid && key == cutoff.key) ? 1 : 0));
    }
    return counts;
}

__global__ void select_restricted(IndexPlan plan, Work work) {
    __shared__ int32_t histogram[threads];
    __shared__ EmitCounts prefix[8];
    const auto row_id = static_cast<int64_t>(blockIdx.x);
    const auto t = static_cast<int32_t>(threadIdx.x);
    const auto warp = t / 32;
    const auto lane = t % 32;
    const Row row{
        work.scores + (row_id * width),
        plan.candidates + (row_id * candidates),
        static_cast<int32_t>(work.lengths[row_id]),
        plan.spans[row_id].global_visible,
    };
    auto* out = plan.selected + (row_id * 512);
    out[t] = -1;
    out[t + threads] = -1;
    const Cutoff cutoff = find_cutoff(row, histogram);
    const int32_t begin = warp * (width / 8);
    const auto counts = warp_counts(row, cutoff, begin, lane);
    if (lane == 0) {
        prefix[warp] = counts;
    }
    __syncthreads();
    int32_t ties = 0;
    int32_t written = 0;
    for (int32_t i = 0; i < warp; ++i) {
        written += prefix[i].greater;
        ties += prefix[i].ties;
    }
    written += min(ties, cutoff.ties);
    const uint32_t previous_lanes = (1U << static_cast<uint32_t>(lane)) - 1U;
    for (int32_t i = begin + lane; i < begin + (width / 8) && written < 512; i += 32) {
        const int32_t logical = valid_position(row, i);
        const bool valid = logical >= 0;
        const uint32_t key = valid ? score_key(row.scores[i]) : 0;
        const uint32_t equal = __ballot_sync(0xffffffffU, (valid && key == cutoff.key) ? 1 : 0);
        const bool chosen =
            valid && (key > cutoff.key ||
                      (key == cutoff.key && ties + __popc(equal & previous_lanes) < cutoff.ties));
        const uint32_t selected = __ballot_sync(0xffffffffU, chosen ? 1 : 0);
        if (chosen) {
            out[written + __popc(selected & previous_lanes)] = logical;
        }
        ties += __popc(equal);
        written += __popc(selected);
    }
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
    select_restricted<<<rows, threads, 0, stream>>>(plan, work);
    return cudaGetLastError();
}

}
