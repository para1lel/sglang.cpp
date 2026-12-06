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
__device__ uint32_t swizzled_word(uint32_t row, uint32_t word) {
    return word ^ (((row >> 1U) & 3U) * 4U);
}
__device__ void stage_keys(IndexOperands& tiles, IndexPlan plan, QuerySpan span, ScoreTile tile) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t k = tile.first_key + t;
    const unsigned* rec = nullptr;
    unsigned sc = 0x7f7f7f7fU;
    if (k < tile.width) {
        int32_t key = k;
        if (plan.candidates != nullptr) {
            const int32_t blk =
                plan.candidates[(static_cast<int64_t>(tile.first_query) * plan.candidate_count) +
                                (k / candidate_block_width)];
            key = blk < 0 ? -1 : (blk * candidate_block_width) + (k % candidate_block_width);
        }
        if (key >= 0 && key < span.global_visible) {
            const int32_t page =
                plan.pages[static_cast<int64_t>(span.page_offset) + (key / plan.page_rows)];
            if (page >= 0 && (plan.physical_page_count <= 0 || page < plan.physical_page_count)) {
                const int64_t slot =
                    (static_cast<int64_t>(page) * plan.page_rows) + (key % plan.page_rows);
                if (plan.paged64_keys == 0) {
                    rec = reinterpret_cast<const unsigned*>(plan.keys + (slot * index_row_bytes));
                    sc = rec[packed_words];
                } else {
                    const auto* blk = reinterpret_cast<const unsigned*>(
                        plan.keys +
                        ((slot / index_subpage_rows) * index_subpage_rows * index_row_bytes));
                    const auto loc = slot % index_subpage_rows;
                    rec = blk + (loc * packed_words);
                    sc = blk[(index_subpage_rows * int64_t{packed_words}) + loc];
                }
            }
        }
    }
    tiles.records[t] = rec;
    tiles.key_scales[t % rows_per_warp][t / rows_per_warp] = sc;
    __syncthreads();
    for (int32_t row = t / packed_words; row < tile_keys; row += tile_keys / packed_words) {
        const int32_t w = t % packed_words;
        const auto* r = tiles.records[row];
        tiles.keys[row][swizzled_word(static_cast<uint32_t>(row), static_cast<uint32_t>(w))] =
            r == nullptr ? 0 : r[w];
    }
}
__device__ bool stage_dense_paged_keys(IndexOperands& tiles, IndexPlan plan, QuerySpan span,
                                       ScoreTile tile) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t page = plan.pages[span.page_offset + (tile.first_key / plan.page_rows)];
    const bool page_ok =
        page >= 0 && (plan.physical_page_count <= 0 || page < plan.physical_page_count);
    const auto first_slot = (static_cast<int64_t>(page_ok ? page : 0) * plan.page_rows) +
                            (tile.first_key % plan.page_rows);
    constexpr int32_t wb = sizeof(unsigned);
    constexpr int32_t sp_bytes = index_subpage_rows * index_row_bytes;
    constexpr int32_t sp_vbytes = index_subpage_rows * packed_words * wb;
    const auto* first = plan.keys + ((first_slot / index_subpage_rows) * sp_bytes);
    const auto sc_off =
        ((t / index_subpage_rows) * sp_bytes) + sp_vbytes + ((t % index_subpage_rows) * wb);
    const bool valid = page_ok && tile.first_key + t < tile.width;
    tiles.key_scales[t % rows_per_warp][t / rows_per_warp] =
        valid ? *reinterpret_cast<const unsigned*>(first + sc_off) : 0x7f7f7f7fU;
    constexpr int32_t vpr = packed_words / 4;
    const auto vec = t % vpr;
    for (int32_t row = t / vpr; row < tile_keys; row += tile_keys / vpr) {
        auto* dst = tiles.keys[row] + swizzled_word(static_cast<uint32_t>(row), vec * 4U);
        const auto off = ((row / index_subpage_rows) * sp_bytes) +
                         ((((row % index_subpage_rows) * packed_words) + (vec * 4)) * wb);
        const int32_t bytes = page_ok && tile.first_key + row < tile.width ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(
                         static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                     "l"(first + off), "r"(bytes)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    return valid;
}
__device__ void stage_queries(IndexOperands& tiles, const unsigned* queries, int32_t first,
                              int32_t count) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t cols = count * query_heads;
    if (t < cols)
        tiles.query_scales[t % rows_per_warp][t / rows_per_warp] =
            queries[(static_cast<int64_t>((first * query_heads) + t) * (packed_words + 1)) +
                    packed_words];
    for (int32_t row = t / packed_words; row < cols; row += tile_keys / packed_words) {
        const int32_t w = t % packed_words;
        const auto off = static_cast<int64_t>((first * query_heads) + row) * (packed_words + 1);
        tiles.queries[row][swizzled_word(static_cast<uint32_t>(row), static_cast<uint32_t>(w))] =
            queries[off + w];
    }
}
__device__ uint64_t matrix_desc(const unsigned* addr) {
    constexpr uint64_t base = (4ULL << 61) | (1ULL << 46) |
                              (((8ULL * packed_words * sizeof(unsigned)) / 16ULL) << 32) |
                              (1ULL << 16);
    return base | (__cvta_generic_to_shared(addr) >> 4);
}
__device__ void copy_scales(unsigned dst, const void* src) {
    const uint64_t desc = (1ULL << 46) | (8ULL << 32) | (__cvta_generic_to_shared(src) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(dst), "l"(desc)
                 : "memory");
}
struct MmaTile {
    unsigned tmem;
    uint32_t bar;
    int32_t count;
};
__device__ void multiply(IndexOperands& tiles, MmaTile mma) {
    const uint32_t desc = (1U << 27) | (1U << 23) | (1U << 10) | (1U << 7) |
                          (static_cast<uint32_t>(mma.count * query_heads / 8) << 17);
    const unsigned sa = mma.tmem + (queries_per_tile * query_heads);
    const unsigned sb = sa + scale_columns;
    copy_scales(sa, tiles.key_scales);
    copy_scales(sb, tiles.query_scales);
#pragma unroll
    for (uint32_t part = 0; part < 2; ++part) {
        const uint32_t w = (part * packed_words) / 2;
        const auto instr = desc | (part << 30) | (part << 5);
        asm volatile("{ .reg .pred acc;\n"
                     "setp.ne.u32 acc, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X "
                     "[%0], %1, %2, %3, [%4], [%5], acc; }" ::"r"(mma.tmem),
                     "l"(matrix_desc(tiles.keys[0] + w)), "l"(matrix_desc(tiles.queries[0] + w)),
                     "r"(instr), "r"(sa), "r"(sb), "r"(part)
                     : "memory");
    }
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(mma.bar)
                 : "memory");
}
__device__ void store_scores(const __nv_bfloat16* weights, IndexPlan plan, unsigned tmem,
                             ScoreTile tile, float scale, bool restricted, bool valid_key) {
    const int32_t key = tile.first_key + static_cast<int32_t>(threadIdx.x);
    const unsigned lane_base = tmem + ((threadIdx.x / rows_per_warp) << 21);
    for (int32_t q = 0; q < tile.query_count; ++q) {
        const int32_t row = tile.first_query + q;
        const int32_t vis = plan.spans[row].global_visible;
        const int32_t width = restricted && vis > 0 ? plan.candidate_count * candidate_block_width
                                                    : min(vis, plan.score_stride);
        unsigned dots[query_heads];
        cuda::ptx::tcgen05_ld_32x32b(dots, lane_base + (q * query_heads));
        cuda::ptx::tcgen05_wait_ld();
        if (key >= width)
            continue;
        float score = -CUDART_INF_F;
        if (valid_key) {
            const auto* rw = weights + (static_cast<int64_t>(row) * query_heads);
            if (restricted) {
                __nv_bfloat162 ev{};
                __nv_bfloat162 od{};
                const auto ps = __float2bfloat162_rn(scale);
                const auto* wp = reinterpret_cast<const __nv_bfloat162*>(rw);
#pragma unroll
                for (int32_t h = 0; h < query_heads; h += 4) {
                    ev = __hfma2(__floats2bfloat162_rn(fmaxf(__uint_as_float(dots[h]), 0.0F),
                                                       fmaxf(__uint_as_float(dots[h + 1]), 0.0F)),
                                 __hmul2(wp[h / 2], ps), ev);
                    od = __hfma2(__floats2bfloat162_rn(fmaxf(__uint_as_float(dots[h + 2]), 0.0F),
                                                       fmaxf(__uint_as_float(dots[h + 3]), 0.0F)),
                                 __hmul2(wp[(h / 2) + 1], ps), od);
                }
                const auto sum = __hadd2_rn(ev, od);
                score = __bfloat162float(__hadd_rn(sum.x, sum.y));
            } else {
                score = 0.0F;
#pragma unroll
                for (int32_t h = 0; h < query_heads; ++h)
                    score =
                        fmaf(fmaxf(__uint_as_float(dots[h]), 0.0F), __bfloat162float(rw[h]), score);
                score *= scale;
            }
        }
        plan.scores[(static_cast<int64_t>(row) * plan.score_stride) + key] = score;
    }
}
template <bool Restricted>
__device__ void score_tile_keys(IndexOperands& tiles, const __nv_bfloat16* weights, IndexPlan plan,
                                QuerySpan span, ScoreTile tile, MmaTile mma, float scale,
                                uint32_t& phase) {
    const bool dense = !Restricted && plan.paged64_keys != 0 &&
                       (plan.page_rows == tile_keys || plan.page_rows == 2 * tile_keys);
    for (const auto stride = static_cast<int32_t>(gridDim.x) * tile_keys;
         tile.first_key < tile.width; tile.first_key += stride) {
        const bool valid =
            dense ? stage_dense_paged_keys(tiles, plan, span, tile)
                  : (stage_keys(tiles, plan, span, tile), tiles.records[threadIdx.x] != nullptr);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (threadIdx.x == 0)
            multiply(tiles, mma);
        asm volatile("{ .reg .pred ready;\n"
                     "W: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
                     "ready, [%0], %1;\n@!ready bra.uni W; }" ::"r"(mma.bar),
                     "r"(phase)
                     : "memory");
        cuda::ptx::tcgen05_fence_after_thread_sync();
        store_scores(weights, plan, mma.tmem, tile, scale, Restricted, valid);
        __syncthreads();
        phase ^= 1U;
    }
}
template <bool Restricted>
__global__ __launch_bounds__(tile_keys) void packed_score_kernel(const unsigned* queries,
                                                                 const __nv_bfloat16* weights,
                                                                 IndexPlan plan, float scale) {
    constexpr int32_t qtile = Restricted ? 1 : queries_per_tile;
    constexpr int32_t tmem_cols = 256;
    __shared__ IndexOperands tiles;
    __shared__ unsigned long long bar_storage;
    __shared__ unsigned tmem;
    const int32_t begin = static_cast<int32_t>(blockIdx.y) * qtile;
    const int32_t end = min(plan.rows, begin + qtile);
    const int32_t first_key = static_cast<int32_t>(blockIdx.x) * tile_keys;
    int32_t vis = 0;
    for (int32_t r = begin; r < end; ++r)
        vis = max(vis, plan.spans[r].global_visible);
    if (vis == 0 || (!Restricted && first_key >= min(vis, plan.score_stride)))
        return;
    const unsigned bar = __cvta_generic_to_shared(&bar_storage);
    if (threadIdx.x == 0)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
    if (threadIdx.x < rows_per_warp) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &tmem, tmem_cols);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    __syncthreads();
    uint32_t phase = 0;
    for (int32_t first = begin; first < end;) {
        QuerySpan span = plan.spans[first];
        int32_t next = first + 1;
        if constexpr (!Restricted) {
            while (next < end && plan.spans[next].page_offset == span.page_offset)
                span.global_visible = max(span.global_visible, plan.spans[next++].global_visible);
        }
        const int32_t width = Restricted ? plan.candidate_count * candidate_block_width
                                         : min(span.global_visible, plan.score_stride);
        if (first_key < width) {
            ScoreTile tile{first, next - first, first_key, width};
            stage_queries(tiles, queries, tile.first_query, tile.query_count);
            score_tile_keys<Restricted>(tiles, weights, plan, span, tile,
                                        {tmem, bar, tile.query_count}, scale, phase);
        }
        first = next;
    }
    if (threadIdx.x < rows_per_warp)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, tmem, tmem_cols);
}
}
void detail::launch_index_mxfp4(const uint8_t* queries, const void* weights, IndexPlan plan,
                                float scale, cudaStream_t stream) {
    const auto* q = reinterpret_cast<const unsigned*>(queries);
    const auto* w = static_cast<const __nv_bfloat16*>(weights);
    const int32_t ktiles = (plan.score_stride + tile_keys - 1) / tile_keys;
    if (plan.candidates != nullptr) {
        packed_score_kernel<true>
            <<<dim3(ktiles, plan.rows), tile_keys, 0, stream>>>(q, w, plan, scale);
    } else {
        const int32_t qtiles = (plan.rows + queries_per_tile - 1) / queries_per_tile;
        packed_score_kernel<false>
            <<<dim3(std::min(ktiles, wide_key_workers), qtiles), tile_keys, 0, stream>>>(q, w, plan,
                                                                                         scale);
    }
}
}
