#include "sglang/ops/deepseek_v41_paged_index.h"
#include "sglang/ops/detail/paged_index_launch.h"

#include <algorithm>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int32_t heads = 32;
constexpr int32_t value_bytes = index_width / 2;
constexpr int32_t value_words = value_bytes / 4;
constexpr int32_t candidate_width = max_candidate_blocks * candidate_block_width;
constexpr int32_t score_alignment = 768;
constexpr int32_t threads = 256;
constexpr int32_t max_rows = 256;
constexpr int32_t max_context = 1048576;
constexpr size_t score_budget = size_t{256} * 1024U * 1024U;

int32_t round_up(int32_t n, int32_t alignment) {
    return (n + alignment - 1) / alignment * alignment;
}

struct Arena {
    uint8_t* base = nullptr;
    size_t size = 0;

    template <class T> T* take(size_t count) {
        auto* result = base == nullptr ? nullptr : reinterpret_cast<T*>(base + size);
        size += ((count * sizeof(T)) + 255U) & ~size_t{255};
        return result;
    }
};

struct Extent {
    int32_t rows;
    int32_t visible;
};

struct Shape {
    int32_t rows;
    int32_t score_stride;
    int32_t batch;
    bool restricted;
};

Shape shape_for(Extent extent, bool restricted) {
    const auto stride = round_up(extent.visible, score_alignment);
    const auto available = static_cast<int32_t>(score_budget / (sizeof(float) * stride));
    const auto batch = restricted ? extent.rows : std::min(extent.rows, available / 4 * 4);
    return {extent.rows, stride, batch, restricted};
}

struct QueryBuffer {
    uint8_t* values;
    uint32_t* scales;
    float* dense_weights;
    __nv_bfloat16* sparse_weights;
    uint32_t* ends;
    uint32_t* lanes;
};

struct DenseBuffer {
    float* scores;
    void* selection;
    uint32_t* schedule;
    float* candidate_scores;
    int32_t* candidate_ends;
};

struct SparseBuffer {
    __nv_bfloat16* logits;
    uint8_t* metadata;
    uint8_t* work;
    int32_t* ends;
    uint32_t* blocks;
};

struct Buffers {
    QueryBuffer query;
    DenseBuffer dense;
    SparseBuffer sparse;
    uint32_t* page_table;
};

int32_t block_stride(Shape shape) {
    return round_up(shape.score_stride / candidate_block_width, 256);
}

Buffers layout(Arena& arena, Shape shape) {
    const auto query_elements = static_cast<size_t>(shape.rows) * heads;
    Buffers result{};
    result.query = {
        arena.take<uint8_t>(query_elements * value_bytes),
        arena.take<uint32_t>(query_elements),
        shape.restricted ? nullptr : arena.take<float>(query_elements),
        shape.restricted ? arena.take<__nv_bfloat16>(query_elements) : nullptr,
        arena.take<uint32_t>(shape.rows),
        arena.take<uint32_t>(shape.rows),
    };
    result.page_table = arena.take<uint32_t>(shape.score_stride / index_subpage_rows);
    if (shape.restricted) {
        result.sparse = {
            arena.take<__nv_bfloat16>(static_cast<size_t>(round_up(shape.batch, 2)) *
                                      candidate_width),
            arena.take<uint8_t>(detail::aot_sparse_metadata_bytes(shape.batch)),
            arena.take<uint8_t>(detail::aot_sparse_work_bytes(shape.batch)),
            arena.take<int32_t>(shape.batch),
            arena.take<uint32_t>(static_cast<size_t>(shape.batch) * max_candidate_blocks),
        };
    } else {
        result.dense = {
            arena.take<float>(static_cast<size_t>(round_up(shape.batch, 4)) * shape.score_stride),
            arena.take<uint8_t>(
                index_selection_scratch_bytes(shape.batch, shape.batch * shape.score_stride)),
            arena.take<uint32_t>(detail::aot_paged_schedule_bytes() / sizeof(uint32_t)),
            arena.take<float>(static_cast<size_t>(shape.batch) * block_stride(shape)),
            arena.take<int32_t>(shape.batch),
        };
    }
    return result;
}

__global__ void pack_queries(const uint8_t* input, const __nv_bfloat16* weights, IndexPlan plan,
                             QueryBuffer output, float scale) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    for (auto i = static_cast<int32_t>(threadIdx.x); i < value_words * heads; i += threads) {
        const auto head = i / value_words;
        const auto lane = i % value_words;
        const auto index = (row * heads) + head;
        const auto* record = reinterpret_cast<const uint32_t*>(
            input + (static_cast<int64_t>(index) * index_row_bytes));
        reinterpret_cast<uint32_t*>(output.values)[(index * value_words) + lane] = record[lane];
        if (lane == 0) {
            output.scales[index] = record[value_words];
            const float weight = __bfloat162float(weights[index]) * scale;
            if (output.dense_weights != nullptr) {
                output.dense_weights[index] = weight;
            } else {
                output.sparse_weights[index] = __float2bfloat16_rn(weight);
            }
        }
    }
    if (threadIdx.x == 0) {
        output.ends[row] = static_cast<uint32_t>(plan.spans[row].global_visible);
        output.lanes[row] = 0;
    }
}

__device__ int32_t map_page(IndexPlan plan, int32_t position) {
    return plan.pages[plan.physical_map_offset + (position / plan.page_rows)];
}

__global__ void map_subpages(IndexPlan plan, uint32_t* table, int32_t count) {
    const auto index = static_cast<int32_t>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (index >= count) {
        return;
    }
    const auto position = index * index_subpage_rows;
    const auto page = position < plan.max_visible ? map_page(plan, position) : -1;
    table[index] =
        page < 0 ? 0U
                 : static_cast<uint32_t>(((page * plan.page_rows) + (position % plan.page_rows)) /
                                         index_subpage_rows);
}

__global__ void mask_scores(IndexPlan plan) {
    const auto column = static_cast<int32_t>((blockIdx.x * blockDim.x) + threadIdx.x);
    const auto row = static_cast<int32_t>(blockIdx.y);
    if (column < plan.spans[row].global_visible && map_page(plan, column) < 0) {
        plan.scores[(static_cast<int64_t>(row) * plan.score_stride) + column] = -CUDART_INF_F;
    }
}

__global__ void score_candidates(IndexPlan plan, DenseBuffer work, int32_t stride) {
    const auto row = static_cast<int32_t>(blockIdx.y);
    const auto block = static_cast<int32_t>((blockIdx.x * blockDim.x) + threadIdx.x);
    const auto visible = plan.spans[row].global_visible;
    const auto count = (visible + candidate_block_width - 1) / candidate_block_width;
    if (block == 0) {
        work.candidate_ends[row] = count;
    }
    if (block >= count) {
        return;
    }
    const auto first = block * candidate_block_width;
    auto* scores = plan.scores + (static_cast<int64_t>(row) * plan.score_stride);
    float maximum = -CUDART_INF_F;
    if (map_page(plan, first) < 0) {
        for (int32_t column = first; column < min(first + candidate_block_width, visible);
             ++column) {
            scores[column] = -CUDART_INF_F;
        }
    } else {
        for (int32_t column = first; column < min(first + candidate_block_width, visible);
             ++column) {
            maximum = fmaxf(maximum, scores[column]);
        }
        if (block == count - 1) {
            maximum = CUDART_INF_F;
        }
    }
    work.candidate_scores[(static_cast<int64_t>(row) * stride) + block] = maximum;
}

__global__ void order_candidates(IndexPlan plan, DenseBuffer work, int32_t stride) {
    constexpr int32_t items = max_candidate_blocks / threads;
    using Sort = cub::BlockRadixSort<int32_t, threads, items>;
    __shared__ Sort::TempStorage storage;
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto lane = static_cast<int32_t>(threadIdx.x);
    auto* output = plan.candidate_output + (static_cast<int64_t>(row) * max_candidate_blocks);
    int32_t ids[items];
    for (int32_t i = 0; i < items; ++i) {
        const auto id = output[(lane * items) + i];
        const auto* scores = work.candidate_scores + (static_cast<int64_t>(row) * stride);
        ids[i] =
            id >= 0 && id < work.candidate_ends[row] && scores[id] > -CUDART_INF_F ? id : INT32_MAX;
    }
    Sort(storage).Sort(ids);
    for (int32_t i = 0; i < items; ++i) {
        output[(lane * items) + i] = ids[i] == INT32_MAX ? -1 : ids[i];
    }
}

__global__ void expand_candidates(IndexPlan plan, SparseBuffer work) {
    using Scan = cub::BlockScan<int32_t, threads>;
    __shared__ Scan::TempStorage temp;
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto lane = static_cast<int32_t>(threadIdx.x);
    const auto visible = plan.spans[row].global_visible;
    auto* output = work.blocks + (static_cast<int64_t>(row) * max_candidate_blocks);
    int32_t written = 0;
    for (int32_t base = 0; base < max_candidate_blocks; base += threads) {
        const auto logical =
            plan.candidates[(static_cast<int64_t>(row) * max_candidate_blocks) + base + lane];
        const auto position = logical * candidate_block_width;
        const bool valid = logical >= 0 && position < visible && map_page(plan, position) >= 0;
        int32_t offset = 0;
        int32_t count = 0;
        Scan(temp).ExclusiveSum(static_cast<int32_t>(valid), offset, count);
        if (valid) {
            output[written + offset] = static_cast<uint32_t>(logical);
        }
        written += count;
        __syncthreads();
    }
    if (lane == 0) {
        const auto last = written != 0 ? static_cast<int32_t>(output[written - 1]) : 0;
        const auto tail = min(visible - (last * candidate_block_width), candidate_block_width);
        work.ends[row] = written != 0 ? ((written - 1) * candidate_block_width) + tail : 0;
    }
}

__global__ void remap_sparse(IndexPlan plan, SparseBuffer work) {
    constexpr int32_t items = max_index_topk / threads;
    using Sort = cub::BlockRadixSort<int32_t, threads, items>;
    __shared__ Sort::TempStorage storage;
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto lane = static_cast<int32_t>(threadIdx.x);
    auto* output = plan.selected + (static_cast<int64_t>(row) * max_index_topk);
    int32_t ids[items];
    for (int32_t i = 0; i < items; ++i) {
        const auto col = output[(lane * items) + i];
        const auto* blocks = work.blocks + (static_cast<int64_t>(row) * max_candidate_blocks);
        ids[i] = col >= 0 && col < work.ends[row]
                     ? (static_cast<int32_t>(blocks[col / candidate_block_width]) *
                        candidate_block_width) +
                           (col % candidate_block_width)
                     : INT32_MAX;
    }
    Sort(storage).Sort(ids);
    for (int32_t i = 0; i < items; ++i) {
        output[(lane * items) + i] = ids[i] == INT32_MAX ? -1 : ids[i];
    }
}

IndexPlan segment(IndexPlan plan, DenseBuffer work, int32_t first, Shape shape) {
    plan.spans += first;
    plan.selected += static_cast<int64_t>(first) * max_index_topk;
    if (plan.candidate_output != nullptr) {
        plan.candidate_output += static_cast<int64_t>(first) * max_candidate_blocks;
    }
    plan.rows = std::min(shape.batch, plan.rows - first);
    plan.score_stride = shape.score_stride;
    plan.scores = work.scores;
    plan.selection_scratch = work.selection;
    return plan;
}

cudaError_t select_dense_candidates(IndexPlan plan, DenseBuffer work, int32_t stride,
                                    cudaStream_t stream) {
    const auto width = (plan.max_visible + candidate_block_width - 1) / candidate_block_width;
    const dim3 grid((width + threads - 1) / threads, plan.rows);
    score_candidates<<<grid, threads, 0, stream>>>(plan, work, stride);
    const detail::SelectLaunchShape shape{
        static_cast<unsigned>(plan.rows),
        static_cast<unsigned>(width),
        static_cast<unsigned>(stride),
        max_candidate_blocks,
    };
    auto status = detail::aot_deepselect_candidates(work.candidate_scores, work.candidate_ends,
                                                    plan.candidate_output, shape, stream);
    if (status == cudaSuccess) {
        order_candidates<<<plan.rows, threads, 0, stream>>>(plan, work, stride);
        status = cudaGetLastError();
    }
    return status;
}

cudaError_t dense_selection(IndexPlan plan, Shape shape, Buffers work, cudaStream_t stream) {
    const auto physical_subpages = plan.physical_page_count * (plan.page_rows / index_subpage_rows);
    for (int32_t first = 0; first < plan.rows; first += shape.batch) {
        const auto tile = segment(plan, work.dense, first, shape);
        const auto* queries =
            work.query.values + (static_cast<size_t>(first) * heads * value_bytes);
        const auto offset = first * heads;
        const detail::PagedLaunchShape launch{
            static_cast<unsigned>(tile.rows),
            static_cast<unsigned>(physical_subpages),
            static_cast<unsigned>(shape.score_stride),
        };
        auto status = detail::aot_paged(queries, work.query.scales + offset, plan.keys,
                                        work.query.dense_weights + offset, work.query.ends + first,
                                        work.page_table, work.query.lanes, work.dense.schedule,
                                        work.dense.scores, launch, stream);
        if (status != cudaSuccess) {
            return status;
        }
        if (tile.candidate_output != nullptr) {
            status = select_dense_candidates(tile, work.dense, block_stride(shape), stream);
            if (status != cudaSuccess) {
                return status;
            }
        } else {
            const dim3 grid((shape.score_stride + threads - 1) / threads, tile.rows);
            mask_scores<<<grid, threads, 0, stream>>>(tile);
        }
        status = detail::select_paged_index_scores(tile, stream);
        if (status != cudaSuccess) {
            return status;
        }
    }
    return cudaSuccess;
}

cudaError_t sparse_selection(IndexPlan plan, Shape shape, Buffers work, cudaStream_t stream) {
    expand_candidates<<<plan.rows, threads, 0, stream>>>(plan, work.sparse);
    const auto rows = static_cast<unsigned>(plan.rows);
    const auto pages = static_cast<unsigned>(shape.score_stride / index_subpage_rows);
    const detail::PagedLaunchShape launch{rows, pages, candidate_width};
    auto status = detail::aot_sparse_paged(
        work.query.values, work.query.scales, plan.keys, work.query.sparse_weights,
        reinterpret_cast<const uint32_t*>(work.sparse.ends), work.page_table, work.query.lanes,
        work.sparse.blocks, work.sparse.logits, work.sparse.metadata, work.sparse.work, launch,
        stream);
    if (status != cudaSuccess) {
        return status;
    }
    const detail::SelectLaunchShape selection{
        rows,
        candidate_width,
        candidate_width,
        max_index_topk,
    };
    status = detail::aot_deepselect_bf16(work.sparse.logits, work.sparse.ends, plan.selected,
                                         selection, stream);
    if (status != cudaSuccess) {
        return status;
    }
    remap_sparse<<<plan.rows, threads, 0, stream>>>(plan, work.sparse);
    return cudaGetLastError();
}

}

size_t paged_index_workspace(int32_t rows, int32_t max_visible, bool restricted) {
    if (rows <= 0 || rows > max_rows || max_visible <= 0 || max_visible > max_context) {
        return 0;
    }
    Arena arena{nullptr};
    layout(arena, shape_for({.rows = rows, .visible = max_visible}, restricted));
    return arena.size;
}

size_t paged_index_workspace_bound(int32_t rows, int32_t max_visible, bool restricted) {
    auto bytes = paged_index_workspace(rows, max_visible, restricted);
    if (bytes == 0 || restricted) {
        return bytes;
    }
    auto shape = shape_for({.rows = rows, .visible = max_visible}, false);
    while (shape.batch < rows) {
        const auto next_batch = static_cast<size_t>(shape.batch) + 4U;
        const auto stride_units = score_budget / (4U * next_batch * score_alignment);
        const auto stride = static_cast<int32_t>(stride_units) * score_alignment;
        shape = shape_for({.rows = rows, .visible = stride}, false);
        Arena arena{nullptr};
        layout(arena, shape);
        bytes = std::max(bytes, arena.size);
    }
    return bytes;
}

cudaError_t paged_index_select(const uint8_t* queries, const void* weights, IndexPlan plan,
                               float weight_scale, void* workspace, cudaStream_t stream) {
    const bool restricted = plan.candidates != nullptr;
    const bool candidate_output = plan.candidate_output != nullptr;
    if (paged_index_workspace(plan.rows, plan.max_visible, restricted) == 0 || queries == nullptr ||
        weights == nullptr || workspace == nullptr || plan.keys == nullptr ||
        plan.pages == nullptr || plan.spans == nullptr || plan.selected == nullptr ||
        !plan.paged64_keys || plan.physical_page_count <= 0 || plan.physical_map_offset < 0 ||
        plan.page_rows <= 0 || plan.page_rows % index_subpage_rows != 0 || plan.heads != heads ||
        plan.top_k != max_index_topk || !(weight_scale > 0.0F) ||
        (restricted && candidate_output) ||
        ((restricted || candidate_output) && plan.candidate_count != max_candidate_blocks) ||
        (candidate_output && plan.max_visible < candidate_width)) {
        return cudaErrorInvalidValue;
    }
    const auto shape = shape_for({.rows = plan.rows, .visible = plan.max_visible}, restricted);
    Arena arena{static_cast<uint8_t*>(workspace)};
    const auto work = layout(arena, shape);
    const auto subpages = shape.score_stride / index_subpage_rows;
    map_subpages<<<(subpages + threads - 1) / threads, threads, 0, stream>>>(plan, work.page_table,
                                                                             subpages);
    pack_queries<<<plan.rows, threads, 0, stream>>>(
        queries, static_cast<const __nv_bfloat16*>(weights), plan, work.query, weight_scale);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }
    return restricted ? sparse_selection(plan, shape, work, stream)
                      : dense_selection(plan, shape, work, stream);
}

}
