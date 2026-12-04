#include <cuda_runtime.h>
#include <cstdint>

#include "sglang/ops/detail/retained_sparse.h"
#include "sglang/ops/detail/retained_sparse/kernel.cuh"

namespace sglang::deepseek_v41 {
namespace {

namespace mla = sglang::deepseek_v41::retained_sparse::core;
using Span = SglangDeepSeekV41QuerySpanV1;
using Cache = SglangDeepSeekV41CacheViewV1;

constexpr int32_t heads = 64;
constexpr int32_t head_width = 512;
constexpr int32_t query_elements = heads * head_width;
constexpr int32_t scale_words = query_elements / (32 * 4);
constexpr int32_t query_block = 256;
constexpr int32_t query_blocks = query_elements / (8 * query_block);
constexpr int32_t window = 128;
constexpr int32_t top = 512;
constexpr int32_t lane_rows = 6;
constexpr int32_t lane_records = 136;
constexpr int32_t swa_bytes = 528;
constexpr int32_t global_bytes = 288;
constexpr int32_t window_tile = 4;
constexpr int32_t window_blocks = lane_records / window_tile;
constexpr float log2_e = 1.4426950408889634074F;

struct Scratch {
    uint4* query;
    uint8_t* window_records;
    int32_t* window_ids;
    int32_t* global_ids;
    int64_t* rotary_rows;
    uint32_t* scales;
};

struct Grid {
    int32_t rows;
    int32_t physical_pages;
};

__device__ __forceinline__ int32_t physical_row(Cache cache, Span span, int32_t index,
                                                int32_t physical_pages) {
    if (index < 0 || index >= span.global_visible)
        return -1;
    const int32_t page = cache.pages[span.page_offset + (index / cache.page_rows)];
    return page >= 0 && page < physical_pages ? (page * cache.page_rows) + (index % cache.page_rows)
                                              : -1;
}

bool supported(int32_t rows) {
    return rows == 6 || rows == 12 || rows == 48 || rows == 64 || rows == 72 || rows == 96;
}

size_t scratch_bytes(int32_t rows) {
    return (static_cast<size_t>(rows) *
            ((query_elements * sizeof(uint16_t)) + ((window + top) * sizeof(int32_t)) +
             sizeof(int64_t) + (scale_words * sizeof(uint32_t)))) +
           (static_cast<size_t>(rows / lane_rows) * lane_records * swa_bytes);
}

Scratch scratch_at(void* workspace, int32_t rows) {
    auto* base = static_cast<uint8_t*>(workspace);
    auto* staged_query = reinterpret_cast<uint4*>(base);
    auto* staged_window = base + (static_cast<int64_t>(rows) * query_elements * sizeof(uint16_t));
    auto* window_ids = reinterpret_cast<int32_t*>(
        staged_window + (static_cast<int64_t>(rows / lane_rows) * lane_records * swa_bytes));
    auto* global_ids = window_ids + (static_cast<int64_t>(rows) * window);
    auto* rotary_rows = reinterpret_cast<int64_t*>(global_ids + (static_cast<int64_t>(rows) * top));
    auto* scales = reinterpret_cast<uint32_t*>(rotary_rows + rows);
    return {staged_query, staged_window, window_ids, global_ids, rotary_rows, scales};
}

__device__ __forceinline__ void prepare_query(const uint4* query, const Span* spans,
                                              const int32_t* selected, Cache cache, int32_t pages,
                                              Scratch scratch, int32_t thread) {
    const auto block = static_cast<int32_t>(blockIdx.x);
    constexpr int32_t vectors_per_head = head_width / 8;
    constexpr int32_t vectors_per_row = query_elements / 8;
    const int32_t row = block / query_blocks;
    const int32_t tile = block % query_blocks;
    const int32_t dst = (tile * query_block) + thread;
    const int32_t head = (dst / 2) % heads;
    const int32_t column = ((dst / (2 * heads)) * 2) + (dst % 2);
    const auto offset = static_cast<int64_t>(row) * vectors_per_row;
    const auto span = spans[row];
    const bool active = span.attention_phase == SGLANG_DEEPSEEK_V41_ATTENTION_DECODE;
    scratch.query[offset + dst] =
        active ? query[offset + (int64_t{head} * vectors_per_head) + column] : uint4{};

    if (tile >= top / query_block)
        return;
    const auto i = (tile * query_block) + thread;
    const auto id = (static_cast<int64_t>(row) * top) + i;
    scratch.global_ids[id] = active ? physical_row(cache, span, selected[id], pages) : -1;
    if (tile == 0 && thread < window) {
        int32_t index = -1;
        if (active) {
            const int32_t lane = row / lane_rows;
            const int32_t position = span.swa_first + thread;
            const int32_t slot = position - spans[int64_t{lane} * lane_rows].swa_first;
            if (position < span.swa_end && slot >= 0 && slot < lane_records)
                index = (lane * lane_records) + slot;
        }
        scratch.window_ids[(static_cast<int64_t>(row) * window) + thread] = index;
    }
    if (tile == 0 && thread == 0)
        scratch.rotary_rows[row] = active ? row : 0;
}

__global__ void prepare(const uint4* __restrict__ query, const Span* __restrict__ spans,
                        const int32_t* __restrict__ selected, Cache cache, Grid grid,
                        Scratch scratch) {
    const auto block = static_cast<int32_t>(blockIdx.x);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    if (block < grid.rows * query_blocks) {
        prepare_query(query, spans, selected, cache, grid.physical_pages, scratch, thread);
        return;
    }
    const int32_t window_block = block - (grid.rows * query_blocks);
    const int32_t lane = window_block / window_blocks;
    const int32_t first_row = lane * lane_rows;
    const auto first = spans[first_row];
    if (first.attention_phase != SGLANG_DEEPSEEK_V41_ATTENTION_DECODE)
        return;
    const auto last = spans[first_row + lane_rows - 1];
    constexpr int32_t vectors_per_record = swa_bytes / sizeof(uint4);
    constexpr int32_t vectors_per_tile = vectors_per_record * window_tile;
    const int32_t tile_start = (window_block % window_blocks) * window_tile;
    if (thread >= vectors_per_tile) {
        return;
    }
    const int32_t slot = tile_start + (thread / vectors_per_record);
    const int32_t position = first.swa_first + slot;
    if (position < last.swa_end) {
        const bool ring = position < first.swa_chunk_first;
        const uint8_t* src = ring ? cache.swa_ring : cache.swa_chunk;
        const int64_t record = ring ? first.swa_ring_base + (position % first.swa_ring_rows)
                                    : first.swa_chunk_base + position - first.swa_chunk_first;
        const int64_t index = (static_cast<int64_t>(lane) * lane_records) + slot;
        const int32_t col = thread % vectors_per_record;
        reinterpret_cast<uint4*>(scratch.window_records)[(index * vectors_per_record) + col] =
            reinterpret_cast<const uint4*>(src)[(record * vectors_per_record) + col];
    }
}

__global__ void scatter_scales(const uint32_t* __restrict__ source, uint32_t* __restrict__ output,
                               int32_t rows) {
    __shared__ uint32_t tile[32][33];
    const auto x = static_cast<int32_t>(threadIdx.x);
    const auto y = static_cast<int32_t>(threadIdx.y);
    const int32_t row = (static_cast<int32_t>(blockIdx.x) * 32) + x;
    const int32_t word = (static_cast<int32_t>(blockIdx.y) * 32) + y;
    for (int32_t i = 0; i < 32; i += 8) {
        if (row < rows) {
            tile[y + i][x] = source[(static_cast<int64_t>(word + i) * rows) + row];
        }
    }
    __syncthreads();
    const int32_t transposed_word = (static_cast<int32_t>(blockIdx.y) * 32) + x;
    const int32_t transposed_row = (static_cast<int32_t>(blockIdx.x) * 32) + y;
    for (int32_t i = 0; i < 32 && transposed_row + i < rows; i += 8) {
        output[(static_cast<int64_t>(transposed_row + i) * scale_words) + transposed_word] =
            tile[x][y + i];
    }
}

cudaError_t direct_decode_prepare(const void* query, const Span* spans, const int32_t* selected,
                                  const Cache* cache, int32_t rows, int32_t physical_pages,
                                  void* workspace, cudaStream_t stream) {
    if (!supported(rows) || physical_pages <= 0 ||
        (cache->page_rows != 128 && cache->page_rows != 256) ||
        physical_pages > INT32_MAX / cache->page_rows) {
        return cudaErrorInvalidValue;
    }
    const int32_t blocks = (rows * query_blocks) + ((rows / lane_rows) * window_blocks);
    prepare<<<blocks, query_block, 0, stream>>>(static_cast<const uint4*>(query), spans, selected,
                                                *cache, {rows, physical_pages},
                                                scratch_at(workspace, rows));
    return cudaPeekAtLastError();
}

cudaError_t direct_decode_core(const SglangDeepSeekV41RetainedBatchV1& batch, float* lse,
                               cudaStream_t stream) {
    const auto rows = batch.plan.rows;
    const auto& cache = batch.plan.cache;
    const auto scratch = scratch_at(batch.workspace, rows);
    mla::Params params{};
    params.s_q = rows;
    params.num_blocks = rows / lane_rows;
    params.extra_num_blocks = batch.physical_pages;
    params.page_block_size = lane_records;
    params.extra_page_block_size = cache.page_rows;
    params.topk = window;
    params.sm_scale_div_log2 = batch.plan.scale * log2_e;
    params.q = reinterpret_cast<const mla::bf16*>(scratch.query);
    params.kv = reinterpret_cast<const mla::bf16*>(scratch.window_records);
    params.extra_kv = reinterpret_cast<const mla::bf16*>(cache.global);
    params.indices = scratch.window_ids;
    params.extra_indices = scratch.global_ids;
    params.attn_sink = batch.sink;
    params.token_positions = scratch.rotary_rows;
    params.cos_sin_cache = batch.rotary;
    params.lse = lse;
    params.out_fp8 = reinterpret_cast<mla::fp8_e4m3*>(batch.output.values);
    params.out_sf = scratch.scales;
    params.stride_q_s_q = query_elements;
    params.stride_kv_block = lane_records * swa_bytes;
    params.stride_kv_row = swa_bytes;
    params.stride_extra_kv_block = cache.page_rows * global_bytes;
    params.stride_extra_kv_row = global_bytes;
    params.stride_indices_s_q = window;
    params.stride_extra_indices_s_q = top;
    params.stride_lse_s_q = heads;
    params.stride_out_sf_wv_group = rows * (scale_words / 8);
    params.stride_out_sf_head_dim = rows;
    params.stream = stream;
    return mla::run_retained_kernel(params);
}

cudaError_t direct_decode_scales(const SglangDeepSeekV41RetainedBatchV1& batch,
                                 cudaStream_t stream) {
    const auto rows = batch.plan.rows;
    const auto scratch = scratch_at(batch.workspace, rows);
    scatter_scales<<<dim3((rows + 31) / 32, scale_words / 32), dim3(32, 8), 0, stream>>>(
        scratch.scales, reinterpret_cast<uint32_t*>(batch.output.scales), rows);
    return cudaPeekAtLastError();
}

}

uint64_t retained_sparse_workspace(int32_t rows) {
    return supported(rows)
               ? scratch_bytes(rows) + (static_cast<size_t>(rows) * heads * sizeof(float))
               : 0;
}

cudaError_t retained_sparse_attention(SglangDeepSeekV41RetainedBatchV1 batch, cudaStream_t stream) {
    if (batch.plan.top_k != top)
        return cudaErrorInvalidValue;
    const auto rows = batch.plan.rows;
    const auto& cache = batch.plan.cache;
    auto status = direct_decode_prepare(batch.query, batch.spans, batch.selected, &cache, rows,
                                        batch.physical_pages, batch.workspace, stream);
    if (status != cudaSuccess)
        return status;
    auto* lse =
        reinterpret_cast<float*>(static_cast<uint8_t*>(batch.workspace) + scratch_bytes(rows));
    status = direct_decode_core(batch, lse, stream);
    if (status != cudaSuccess)
        return status;
    return direct_decode_scales(batch, stream);
}

}
