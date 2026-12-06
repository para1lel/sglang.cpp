#include "sglang/ops/detail/index_paged_score.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "sglang/ops/detail/index_paged_device.cuh"
namespace sglang::deepseek_v41::detail {
namespace {

constexpr int32_t sms = 148;
constexpr int32_t heads = 32;
constexpr int32_t block_queries = 4;
constexpr int32_t subpage_rows = 64;
constexpr int32_t value_bytes = 64;
constexpr int32_t record_bytes = 68;
constexpr int32_t subpage_bytes = subpage_rows * record_bytes;
constexpr size_t alignment = 256;
constexpr auto shared_bytes = 227840;
int32_t subpages_for(int32_t width) {
    return (width + subpage_rows - 1) / subpage_rows;
}

struct Arena {
    uintptr_t cursor;

    template <typename Item> Item* take(size_t count) {
        auto* item = reinterpret_cast<Item*>(cursor);
        cursor += ((count * sizeof(Item)) + alignment - 1) & ~(alignment - 1);
        return item;
    }
};

struct Work {
    uint4* queries;
    uint32_t* scales;
    float* weights;
    uint32_t* starts;
    uint32_t* ends;
    uint32_t* subpages;
    uint32_t* schedule;
};

Work allocate_work(Arena& arena, size_t rows, size_t subpages) {
    const auto records = rows * heads;
    return {
        arena.take<uint4>(records * (value_bytes / sizeof(uint4))),
        arena.take<uint32_t>(records),
        arena.take<float>(records),
        arena.take<uint32_t>(rows),
        arena.take<uint32_t>(rows),
        arena.take<uint32_t>(subpages),
        arena.take<uint32_t>(size_t{2} * (sms + 1)),
    };
}

struct TensorMap2D {
    const void* data = nullptr;
    uint64_t x = 0;
    uint64_t y = 0;
    uint32_t tile_x = 0;
    uint32_t tile_y = 0;
    uint64_t stride = 0;
    CUtensorMapDataType type = CU_TENSOR_MAP_DATA_TYPE_INT32;
    CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE;
};

CUresult encode(CUtensorMap& result, TensorMap2D map) {
    const cuuint64_t extents[] = {map.x, map.y};
    const cuuint64_t strides[] = {map.stride};
    const cuuint32_t box[] = {map.tile_x, map.tile_y};
    const cuuint32_t steps[] = {1, 1};
    const auto address = reinterpret_cast<CUdeviceptr>(map.data);
    return cuTensorMapEncodeTiled(&result, map.type, 2, reinterpret_cast<void*>(address), extents,
                                  strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, map.swizzle,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

bool encode_maps(PagedScoreMaps& maps, const Work& work, IndexPlan plan) {
    constexpr auto fp4 = CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B;
    constexpr auto i32 = CU_TENSOR_MAP_DATA_TYPE_INT32;
    constexpr auto swizzle = CU_TENSOR_MAP_SWIZZLE_64B;
    const auto rows = static_cast<uint64_t>(plan.rows);
    const auto physical_subpages =
        static_cast<uint64_t>(plan.physical_page_count) * (plan.page_rows / subpage_rows);
    const cuuint64_t key_shape[] = {128, subpage_rows, physical_subpages};
    const cuuint64_t key_strides[] = {value_bytes, subpage_bytes};
    const cuuint32_t key_tile[] = {128, subpage_rows, 1};
    const cuuint32_t key_steps[] = {1, 1, 1};
    const auto address = reinterpret_cast<CUdeviceptr>(plan.keys);
    const auto* scales = plan.keys + (subpage_rows * int64_t{value_bytes});
    return encode(maps.q,
                  {
                      work.queries,
                      128,
                      heads * rows,
                      128,
                      heads * block_queries,
                      value_bytes,
                      fp4,
                      swizzle,
                  }) == CUDA_SUCCESS &&
           encode(maps.q_scales,
                  {
                      work.scales,
                      heads,
                      rows,
                      heads,
                      block_queries,
                      128,
                      i32,
                  }) == CUDA_SUCCESS &&
           encode(maps.weights,
                  {
                      work.weights,
                      heads,
                      rows,
                      heads,
                      block_queries,
                      128,
                      CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
                  }) == CUDA_SUCCESS &&
           cuTensorMapEncodeTiled(&maps.k, fp4, 3, reinterpret_cast<void*>(address), key_shape,
                                  key_strides, key_tile, key_steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                  swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS &&
           encode(maps.k_scales, {
                                     scales,
                                     subpage_rows,
                                     physical_subpages,
                                     subpage_rows,
                                     1,
                                     subpage_bytes,
                                     i32,
                                 }) == CUDA_SUCCESS;
}

__global__ void prepare_queries(const uint32_t* packed, const __nv_bfloat16* weights,
                                const QuerySpan* spans, Work work) {
    const auto row = blockIdx.x;
    const auto quarter = threadIdx.x % 4;
    const auto record = (row * heads) + (threadIdx.x / 4);
    const auto* source = packed + (record * (record_bytes / sizeof(uint32_t)));
    const auto offset = quarter * 4;
    work.queries[(4 * record) + quarter] =
        make_uint4(source[offset], source[offset + 1], source[offset + 2], source[offset + 3]);
    if (quarter == 0) {
        work.scales[record] = source[16];
        work.weights[record] = __bfloat162float(weights[record]);
    }
    if (threadIdx.x == 0) {
        work.starts[row] = 0;
        work.ends[row] = static_cast<uint32_t>(spans[row].global_visible);
    }
}

struct SubpageShape {
    uint32_t per_page;
    uint32_t count;
};

__global__ void prepare_subpages(const int32_t* pages, SubpageShape shape, uint32_t* out) {
    const auto index = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (index < shape.count) {
        const auto page = static_cast<uint32_t>(pages[index / shape.per_page]);
        out[index] = (page * shape.per_page) + (index % shape.per_page);
    }
}

}

size_t paged_index_score_scratch_bytes(int32_t rows, int32_t width) {
    Arena arena{0};
    allocate_work(arena, static_cast<size_t>(rows), static_cast<size_t>(subpages_for(width)));
    return arena.cursor + alignment - 1;
}

bool paged_index_score_supported() {
    CUcontext context = nullptr;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) {
        return false;
    }
    thread_local CUcontext last_context = nullptr;
    thread_local bool supported = false;
    if (context != last_context) {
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
            shared >= shared_bytes;
        last_context = context;
    }
    return supported;
}

cudaError_t launch_paged_index_score(const uint8_t* queries, const void* weights, IndexPlan plan,
                                     float weight_scale, cudaStream_t stream) {
    const auto base = reinterpret_cast<uintptr_t>(plan.selection_scratch);
    Arena arena{(base + alignment - 1) & ~(alignment - 1)};
    const auto rows = static_cast<uint32_t>(plan.rows);
    const auto subpages = static_cast<uint32_t>(subpages_for(plan.score_stride));
    const auto work = allocate_work(arena, rows, subpages);
    PagedScoreMaps maps{};
    if (!encode_maps(maps, work, plan)) {
        return cudaErrorInvalidValue;
    }
    CUcontext context = nullptr;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) {
        return cudaErrorInvalidDevice;
    }
    thread_local CUcontext configured_context = nullptr;
    if (context != configured_context) {
        const auto status = configure_paged_scores();
        if (status != cudaSuccess) {
            return status;
        }
        configured_context = context;
    }
    prepare_queries<<<rows, 128, 0, stream>>>(reinterpret_cast<const uint32_t*>(queries),
                                              static_cast<const __nv_bfloat16*>(weights),
                                              plan.spans, work);
    const auto per_page = static_cast<uint32_t>(plan.page_rows / subpage_rows);
    prepare_subpages<<<(subpages + 255) / 256, 256, 0, stream>>>(
        plan.pages + plan.physical_map_offset, {per_page, subpages}, work.subpages);
    compute_paged_scores(
        {
            rows,
            static_cast<uint32_t>(plan.score_stride),
            subpages,
            work.ends,
            plan.scores,
            work.subpages,
            work.starts,
            work.schedule,
            weight_scale,
        },
        maps, stream);
    return cudaGetLastError();
}

}
