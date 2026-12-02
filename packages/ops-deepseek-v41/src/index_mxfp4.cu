#include "sglang/ops/deepseek_v41.h"

#include <algorithm>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int tile_keys = 128;
constexpr int query_heads = 32;
constexpr int queries_per_tile = 4;
constexpr int packed_words = index_width / 8;
constexpr int rows_per_warp = 32;
constexpr int scale_columns = tile_keys / rows_per_warp;
constexpr int wide_key_workers = 592;

struct alignas(512) IndexOperands {
    unsigned keys[tile_keys][packed_words];
    unsigned queries[queries_per_tile * query_heads][packed_words];
    unsigned key_scales[rows_per_warp][scale_columns];
    unsigned query_scales[rows_per_warp][queries_per_tile];
    const unsigned* records[tile_keys];
};

struct ScoreTile {
    int32_t first_query;
    int32_t query_count;
    int32_t first_key;
    int32_t width;
};

struct MultiplyBarrier {
    uint32_t address;
    uint32_t phase;
};

__device__ uint32_t swizzled_word(uint32_t row, uint32_t word) {
    return word ^ (((row >> 1U) & 3U) * 4U);
}

__device__ int32_t logical_key(IndexPlan plan, int32_t query, int32_t key) {
    if (plan.candidates == nullptr) {
        return key;
    }
    const int32_t block = plan.candidates[(static_cast<int64_t>(query) * plan.candidate_count) +
                                          (key / candidate_block_width)];
    return block < 0 ? -1 : (block * candidate_block_width) + (key % candidate_block_width);
}

struct PackedKey {
    const unsigned* values;
    unsigned scale;
};

__device__ PackedKey packed_key(IndexPlan plan, QuerySpan span, int32_t key) {
    if (key < 0 || key >= span.global_visible) {
        return {nullptr, 0x7f7f7f7fU};
    }
    const auto page_offset = static_cast<int64_t>(span.page_offset) + (key / plan.page_rows);
    const int32_t page = plan.pages[page_offset];
    if (page < 0 || (plan.physical_page_count > 0 && page >= plan.physical_page_count)) {
        return {nullptr, 0x7f7f7f7fU};
    }
    const int64_t slot = (static_cast<int64_t>(page) * plan.page_rows) + (key % plan.page_rows);
    if (plan.paged64_keys == 0) {
        const auto* record =
            reinterpret_cast<const unsigned*>(plan.keys + (slot * index_row_bytes));
        return {record, record[packed_words]};
    }
    const auto block_offset = (slot / index_subpage_rows) * index_subpage_rows * index_row_bytes;
    const auto* block = reinterpret_cast<const unsigned*>(plan.keys + block_offset);
    const auto local = slot % index_subpage_rows;
    constexpr int64_t subpage_words = index_subpage_rows * int64_t{packed_words};
    return {block + (local * packed_words), block[subpage_words + local]};
}

__device__ void stage_keys(IndexOperands& tiles, IndexPlan plan, QuerySpan span, ScoreTile tile) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t key = tile.first_key + t;
    const auto packed = key < tile.width
                            ? packed_key(plan, span, logical_key(plan, tile.first_query, key))
                            : PackedKey{nullptr, 0x7f7f7f7fU};
    tiles.records[t] = packed.values;
    tiles.key_scales[t % rows_per_warp][t / rows_per_warp] = packed.scale;
    __syncthreads();
    for (int32_t row = t / packed_words; row < tile_keys; row += tile_keys / packed_words) {
        const int32_t word = t % packed_words;
        const auto* record = tiles.records[row];
        tiles.keys[row][swizzled_word(static_cast<uint32_t>(row), static_cast<uint32_t>(word))] =
            record == nullptr ? 0 : record[word];
    }
}

__device__ bool stage_dense_paged_keys(IndexOperands& tiles, IndexPlan plan, QuerySpan span,
                                       ScoreTile tile) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t page = plan.pages[span.page_offset + (tile.first_key / plan.page_rows)];
    const bool page_valid =
        page >= 0 && (plan.physical_page_count <= 0 || page < plan.physical_page_count);
    const auto first_slot = (static_cast<int64_t>(page_valid ? page : 0) * plan.page_rows) +
                            (tile.first_key % plan.page_rows);
    constexpr auto word_bytes = static_cast<int32_t>(sizeof(unsigned));
    constexpr int32_t subpage_bytes = index_subpage_rows * index_row_bytes;
    constexpr int32_t subpage_value_bytes = index_subpage_rows * packed_words * word_bytes;
    const auto* first = plan.keys + ((first_slot / index_subpage_rows) * subpage_bytes);
    const auto scale_offset = ((t / index_subpage_rows) * subpage_bytes) + subpage_value_bytes +
                              ((t % index_subpage_rows) * word_bytes);
    const bool valid = page_valid && tile.first_key + t < tile.width;
    tiles.key_scales[t % rows_per_warp][t / rows_per_warp] =
        valid ? *reinterpret_cast<const unsigned*>(first + scale_offset) : 0x7f7f7f7fU;

    constexpr int32_t vectors_per_row = packed_words / 4;
    const auto vector = t % vectors_per_row;
    for (int32_t row = t / vectors_per_row; row < tile_keys; row += tile_keys / vectors_per_row) {
        auto* dest = tiles.keys[row] + swizzled_word(static_cast<uint32_t>(row), vector * 4U);
        const auto row_words = ((row % index_subpage_rows) * packed_words) + (vector * 4);
        const auto offset = ((row / index_subpage_rows) * subpage_bytes) + (row_words * word_bytes);
        const int32_t bytes = page_valid && tile.first_key + row < tile.width ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(
                         static_cast<unsigned>(__cvta_generic_to_shared(dest))),
                     "l"(first + offset), "r"(bytes)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    return valid;
}

__device__ void stage_queries(IndexOperands& tiles, const unsigned* queries, int32_t first,
                              int32_t count) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t query_columns = count * query_heads;
    if (t < query_columns) {
        tiles.query_scales[t % rows_per_warp][t / rows_per_warp] =
            queries[(static_cast<int64_t>((first * query_heads) + t) * (packed_words + 1)) +
                    packed_words];
    }
    for (int32_t row = t / packed_words; row < query_columns; row += tile_keys / packed_words) {
        const int32_t word = t % packed_words;
        const auto offset = static_cast<int64_t>((first * query_heads) + row) * (packed_words + 1);
        tiles.queries[row][swizzled_word(static_cast<uint32_t>(row), static_cast<uint32_t>(word))] =
            queries[offset + word];
    }
}

__device__ uint64_t matrix_descriptor(const unsigned* address) {
    constexpr uint64_t swizzle64 = 4ULL << 61;
    constexpr uint64_t version = 1ULL << 46;
    constexpr uint64_t stride = ((8ULL * packed_words * sizeof(unsigned)) / 16ULL) << 32;
    constexpr uint64_t leading = 1ULL << 16;
    return swizzle64 | version | stride | leading | (__cvta_generic_to_shared(address) >> 4);
}

__device__ void copy_scales(unsigned destination, const void* source) {
    constexpr uint64_t version = 1ULL << 46;
    constexpr uint64_t stride = 8ULL << 32;
    const uint64_t descriptor = version | stride | (__cvta_generic_to_shared(source) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(destination),
                 "l"(descriptor)
                 : "memory");
}

__device__ void multiply(IndexOperands& tiles, unsigned tmem, MultiplyBarrier barrier,
                         int32_t count) {
    constexpr uint32_t fp4_ue8m0 = (1U << 27) | (1U << 23) | (1U << 10) | (1U << 7);
    const uint32_t descriptor = fp4_ue8m0 | (static_cast<uint32_t>(count * query_heads / 8) << 17);
    const unsigned scale_a = tmem + (queries_per_tile * query_heads);
    const unsigned scale_b = scale_a + scale_columns;
    copy_scales(scale_a, tiles.key_scales);
    copy_scales(scale_b, tiles.query_scales);
#pragma unroll
    for (uint32_t part = 0; part < 2; ++part) {
        const uint32_t word = (part * packed_words) / 2;
        const auto a = matrix_descriptor(tiles.keys[0] + word);
        const auto b = matrix_descriptor(tiles.queries[0] + word);
        const auto instruction = descriptor | (part << 30) | (part << 5);
        asm volatile("{ .reg .pred accumulate;\n"
                     "setp.ne.u32 accumulate, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X "
                     "[%0], %1, %2, %3, [%4], [%5], accumulate; }" ::"r"(tmem),
                     "l"(a), "l"(b), "r"(instruction), "r"(scale_a), "r"(scale_b), "r"(part)
                     : "memory");
    }
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(barrier.address)
        : "memory");
}

__device__ void wait_for_multiply(MultiplyBarrier barrier) {
    asm volatile("{ .reg .pred ready;\n"
                 "WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 ready, [%0], %1;\n"
                 "@!ready bra.uni WAIT; }" ::"r"(barrier.address),
                 "r"(barrier.phase)
                 : "memory");
    cuda::ptx::tcgen05_fence_after_thread_sync();
}

__device__ float restricted_score(const unsigned* dots, const __nv_bfloat16* weights, float scale) {
    __nv_bfloat162 even_pairs{};
    __nv_bfloat162 odd_pairs{};
    const auto packed_scale = __float2bfloat162_rn(scale);
    const auto* weight_pairs = reinterpret_cast<const __nv_bfloat162*>(weights);
#pragma unroll
    for (int32_t head = 0; head < query_heads; head += 4) {
        const auto first = __floats2bfloat162_rn(fmaxf(__uint_as_float(dots[head]), 0.0F),
                                                 fmaxf(__uint_as_float(dots[head + 1]), 0.0F));
        const auto second = __floats2bfloat162_rn(fmaxf(__uint_as_float(dots[head + 2]), 0.0F),
                                                  fmaxf(__uint_as_float(dots[head + 3]), 0.0F));
        even_pairs = __hfma2(first, __hmul2(weight_pairs[head / 2], packed_scale), even_pairs);
        odd_pairs = __hfma2(second, __hmul2(weight_pairs[(head / 2) + 1], packed_scale), odd_pairs);
    }
    const auto partials = __hadd2_rn(even_pairs, odd_pairs);
    return __bfloat162float(__hadd_rn(partials.x, partials.y));
}

__device__ void store_scores(const __nv_bfloat16* weights, IndexPlan plan, unsigned tmem,
                             ScoreTile tile, float scale, bool restricted, bool valid_key) {
    const int32_t key = tile.first_key + static_cast<int32_t>(threadIdx.x);
    const unsigned lane_base = tmem + ((threadIdx.x / rows_per_warp) << 21);
    for (int32_t q = 0; q < tile.query_count; ++q) {
        const int32_t row = tile.first_query + q;
        const int32_t visible = plan.spans[row].global_visible;
        const int32_t width = restricted && visible > 0
                                  ? plan.candidate_count * candidate_block_width
                                  : min(visible, plan.score_stride);
        unsigned dots[query_heads];
        cuda::ptx::tcgen05_ld_32x32b(dots, lane_base + (q * query_heads));
        cuda::ptx::tcgen05_wait_ld();
        if (key < width) {
            float score = -CUDART_INF_F;
            if (valid_key) {
                const auto* row_weights = weights + (static_cast<int64_t>(row) * query_heads);
                if (restricted) {
                    score = restricted_score(dots, row_weights, scale);
                } else {
                    score = 0.0F;
#pragma unroll
                    for (int32_t head = 0; head < query_heads; ++head) {
                        score = fmaf(fmaxf(__uint_as_float(dots[head]), 0.0F),
                                     __bfloat162float(row_weights[head]), score);
                    }
                    score *= scale;
                }
            }
            plan.scores[(static_cast<int64_t>(row) * plan.score_stride) + key] = score;
        }
    }
}

struct ScoreOperands {
    const unsigned* queries;
    const __nv_bfloat16* weights;
    IndexPlan plan;
    float scale;
};

template <bool Restricted>
__device__ void score_tile_range(IndexOperands& tiles, const ScoreOperands& input, QuerySpan span,
                                 ScoreTile tile, unsigned tmem, MultiplyBarrier& barrier) {
    stage_queries(tiles, input.queries, tile.first_query, tile.query_count);
    const auto stride = static_cast<int32_t>(gridDim.x) * tile_keys;
    for (; tile.first_key < tile.width; tile.first_key += stride) {
        bool valid = false;
        if (!Restricted && input.plan.paged64_keys != 0 &&
            (input.plan.page_rows == tile_keys || input.plan.page_rows == 2 * tile_keys)) {
            valid = stage_dense_paged_keys(tiles, input.plan, span, tile);
        } else {
            stage_keys(tiles, input.plan, span, tile);
            valid = tiles.records[threadIdx.x] != nullptr;
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (threadIdx.x == 0) {
            multiply(tiles, tmem, barrier, tile.query_count);
        }
        wait_for_multiply(barrier);
        store_scores(input.weights, input.plan, tmem, tile, input.scale, Restricted, valid);
        __syncthreads();
        barrier.phase ^= 1U;
    }
}

template <bool Restricted>
__global__ __launch_bounds__(tile_keys) void packed_score_kernel(const unsigned* queries,
                                                                 const __nv_bfloat16* weights,
                                                                 IndexPlan plan, float scale) {
    constexpr int32_t query_tile = Restricted ? 1 : queries_per_tile;
    constexpr int32_t tmem_columns = 256;
    __shared__ IndexOperands tiles;
    __shared__ unsigned long long barrier;
    __shared__ unsigned tmem;
    const int32_t begin = static_cast<int32_t>(blockIdx.y) * query_tile;
    const int32_t end = min(plan.rows, begin + query_tile);
    const int32_t first_key = static_cast<int32_t>(blockIdx.x) * tile_keys;
    int32_t visible = 0;
    for (int32_t row = begin; row < end; ++row) {
        visible = max(visible, plan.spans[row].global_visible);
    }
    if (visible == 0 || (!Restricted && first_key >= min(visible, plan.score_stride))) {
        return;
    }
    const unsigned barrier_address = __cvta_generic_to_shared(&barrier);
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(barrier_address) : "memory");
    }
    if (threadIdx.x < rows_per_warp) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &tmem, tmem_columns);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    __syncthreads();
    MultiplyBarrier completion{.address = barrier_address, .phase = 0};
    const ScoreOperands input{queries, weights, plan, scale};
    for (int32_t first = begin; first < end;) {
        QuerySpan span = plan.spans[first];
        int32_t next = first + 1;
        if constexpr (!Restricted) {
            while (next < end && plan.spans[next].page_offset == span.page_offset) {
                span.global_visible = max(span.global_visible, plan.spans[next++].global_visible);
            }
        }
        const int32_t width = Restricted ? plan.candidate_count * candidate_block_width
                                         : min(span.global_visible, plan.score_stride);
        if (first_key < width) {
            const ScoreTile tile{
                .first_query = first,
                .query_count = next - first,
                .first_key = first_key,
                .width = width,
            };
            score_tile_range<Restricted>(tiles, input, span, tile, tmem, completion);
        }
        first = next;
    }
    if (threadIdx.x < rows_per_warp) {
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, tmem, tmem_columns);
    }
}

}

void detail::launch_index_mxfp4(const uint8_t* queries, const void* weights, IndexPlan plan,
                                float scale, cudaStream_t stream) {
    const auto* data = reinterpret_cast<const unsigned*>(queries);
    const auto* head_weights = static_cast<const __nv_bfloat16*>(weights);
    const int32_t key_tiles = (plan.score_stride + tile_keys - 1) / tile_keys;
    if (plan.candidates != nullptr) {
        packed_score_kernel<true>
            <<<dim3(key_tiles, plan.rows), tile_keys, 0, stream>>>(data, head_weights, plan, scale);
    } else {
        const int32_t query_tiles = (plan.rows + queries_per_tile - 1) / queries_per_tile;
        const int32_t workers = std::min(key_tiles, wide_key_workers);
        packed_score_kernel<false>
            <<<dim3(workers, query_tiles), tile_keys, 0, stream>>>(data, head_weights, plan, scale);
    }
}

}
