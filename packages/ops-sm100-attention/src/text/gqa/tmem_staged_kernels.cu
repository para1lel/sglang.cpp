#include "sglang/text/gqa/tmem_ops.cuh"
#include <climits>
#include <cute/arch/mma_sm100_umma.hpp>
namespace sglang::gqa_prefill::tmem {
template <int Count> __device__ int StagedRequests<Count>::lane() const {
    if constexpr (Count == 1)
        return 0;
    return static_cast<int>(blockIdx.z);
}
namespace {
using u16 = std::uint16_t;
using sz = std::size_t;
constexpr int P = mxfp8_page_size, FK = flash_keys, FQ = flash_queries, FR = flash_rows;
constexpr int OH = ordered_heads, SW = tmem_swizzle, SP = staged_planes, SPK = staged_page_keys;
struct TileVis {
    int full_end, end;
};
struct DecCoords {
    int token, plane;
};
struct PageHeads {
    int base, stride, index;
};
__device__ void expect_copy(const CUtensorMap* m, void* dst, Word bar, DecCoords c, Word bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%2], [%3, {0, %4, %5}], [%0];" ::"r"(bar),
                 "r"(bytes), "r"(tmem_smem(dst)), "l"(m), "r"(c.token), "r"(c.plane)
                 : "memory");
}
template <bool Pair> __device__ void dealloc_tmem(Word tmem) {
    if constexpr (Pair)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tmem),
                     "r"(tmem_cols)
                     : "memory");
    else
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem),
                     "r"(tmem_cols)
                     : "memory");
}
__device__ void alloc_tmem_cta1(Word& tmem) {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(tmem_smem(&tmem)),
        "r"(tmem_cols)
        : "memory");
}
__device__ Word staged_page_score(Word c) {
    return tmem_scores + (((c >> 1) & 1) * SPK) + ((c & 1) * FK);
}
template <bool Page, class Tile>
__device__ void staged_softmax_loop(Tile& tile, const Attention& r, TmemRows rows, Word chunks) {
    const int pos = r.position + rows.row;
    const int mem = static_cast<int>(threadIdx.x);
    const Word ra = tile.tmem + (((threadIdx.x / 32) * 32) << 16);
    FlashSoftmax st{-CUDART_INF_F, 0.0F};
    for (Word c = 0; c < chunks; ++c) {
        const Word sg = c & 1;
        const Word ph = (c >> 1) & 1;
        Word sc = 0;
        Word pr = 0;
        if constexpr (Page) {
            if (sg == 0)
                tmem_mma_wait({tmem_smem(&tile.scores_ready[ph]), (c >> 2) & 1});
            sc = pr = staged_page_score(c);
        } else {
            const Word sl = c % 3;
            tmem_mma_wait({tmem_smem(&tile.scores_ready[sl]), (c / 3) & 1});
            if (c >= 2)
                tmem_mma_wait({tmem_smem(&tile.output_ready[sg]), ph ^ 1});
            sc = tmem_scores + (sl * FK);
            pr = staged_single_probability + (sg * (FK / 2));
        }
        const int first = static_cast<int>(c) * FK;
        const TmemScore in{ra, mem, pos + (mem / OH) - first + 1, sc, pr};
        const float h = first + FK <= pos + 1
                            ? tmem_probabilities<true, true, true>(tile.tmem, in, st)
                            : tmem_probabilities<false, true, true>(tile.tmem, in, st);
        if (c != 0) {
            tmem_mma_wait({tmem_smem(&tile.output_ready[1 - sg]), ((c - 1) >> 1) & 1});
            tmem_correct_output({ra, h});
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if ((threadIdx.x & 31) == 0)
            asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(
                             tmem_smem(&tile.probability_ready[sg]))
                         : "memory");
    }
    const Word fc = chunks - 1;
    tmem_mma_wait({tmem_smem(&tile.output_ready[fc & 1]), (fc >> 1) & 1});
    tmem_store_output<true>(ra, st, r, rows);
}
}
template <bool Key>
static __device__ void pair_stage_tail(StagedPairTile& tile, int first, int rank,
                                       const Attention& r, int kvh, int end, Word sg) {
    constexpr int vec = 16;
    constexpr int w = Key ? channels : pair_value_channels;
    constexpr int rc = Key ? pair_key_rows : FK;
    constexpr int lanes = w / vec;
    constexpr int prod = tmem_producers / 2;
    const int pr = (static_cast<int>(threadIdx.x) - FQ) % prod;
    const int ch = (pr % lanes) * vec;
    const int sch = ch + (Key ? 0 : rank * pair_value_channels);
    const int pg = r.pages[first / P];
    for (int i = pr / lanes; i < rc; i += prod / lanes) {
        const int col = ch % SW;
        const int log = first + i + (Key ? rank * pair_key_rows : 0);
        bool bad = false;
        uint4 pk[2]{};
        if (log < end)
            pair_decode_tail<Key>(reinterpret_cast<u16*>(pk), r.cache, pg, log % P, kvh, sch, bad);
        auto* dst = Key ? tile.key[sg][ch / SW] : tile.value[sg][ch / SW];
        *reinterpret_cast<uint4*>(dst[i] + tmem_swizzled(i, col)) = pk[0];
        *reinterpret_cast<uint4*>(dst[i] + tmem_swizzled(i, col + 8)) = pk[1];
        if (bad)
            atomicMin(&tile.bad_key, log);
    }
}
template <int Count, bool Partial>
__global__ void pair_predecode(const __grid_constant__ StagedRequests<Count> reqs,
                               StagedPlanes pl) {
    constexpr int vec = 16;
    constexpr int vecs = channels / vec;
    const int lane = reqs.lane();
    const int lp = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const Attention r = reqs.items[lane];
    const int vis = r.position + reqs.rows[lane];
    int pbase = lane * static_cast<int>(gridDim.x);
    if constexpr (Partial) {
        if (lp >= (vis + P - 1) / P)
            return;
        pbase = reqs.page_base[lane];
    }
    const int pg = r.pages[lp];
    const int ph = ((pbase + lp) * r.cache.kv_heads) + kvh;
    const auto base = static_cast<sz>(ph) * staged_head_elements;
    const int th = static_cast<int>(threadIdx.x);
    const int ch = (th % vecs) * vec;
    const int prow = (ch / SW) * P;
    __shared__ int earliest;
    if (threadIdx.x == 0)
        earliest = INT_MAX;
    __syncthreads();
    for (int tok = th / vecs; tok < P; tok += static_cast<int>(blockDim.x) / vecs) {
        const auto off = base + static_cast<sz>(((prow + tok) * SW) + (ch % SW));
        const int log = (lp * P) + tok;
        if constexpr (Partial)
            if (log >= vis) {
                auto* k = reinterpret_cast<uint4*>(pl.keys + off);
                auto* v = reinterpret_cast<uint4*>(pl.values + off);
                k[0] = k[1] = v[0] = v[1] = uint4{};
                continue;
            }
        bool bk = false;
        bool bv = false;
        pair_decode_tail<true>(pl.keys + off, r.cache, pg, tok, kvh, ch, bk);
        pair_decode_tail<false>(pl.values + off, r.cache, pg, tok, kvh, ch, bv);
        if (bk || bv)
            atomicMin(&earliest, log);
    }
    __syncthreads();
    if (threadIdx.x == 0)
        pl.invalid[ph] = earliest;
}
template <bool Key, bool PartialPage, bool Compact>
static __device__ void pair_stage_decoded(StagedPairTile& tile, Attention r,
                                          const StagedPairMaps& maps, const int* inv, int pbase,
                                          int first, int kvh, int rank, TileVis vis, Word sg) {
    if (PartialPage && first >= vis.full_end) {
        pair_stage_tail<Key>(tile, first, rank, r, kvh, vis.end, sg);
    } else if (Compact || threadIdx.x == (Key ? FQ : staged_value_leader)) {
        const int ph = ((pbase + (first / P)) * r.cache.kv_heads) + kvh;
        const int tok = (first % P) + (Key ? rank * pair_key_rows : 0);
        const int pl = (ph * SP) + (Key ? 0 : rank * SP / 2);
        const Word bar = tmem_smem(Key ? &tile.copy_ready : &tile.value_copy_ready);
        expect_copy(Key ? &maps.keys : &maps.values,
                    Key ? static_cast<void*>(tile.key[sg]) : tile.value[sg], bar, {tok, pl},
                    Key ? sizeof(tile.key[0]) : sizeof(tile.value[0]));
        if constexpr (Key)
            if (first % P == 0)
                atomicMin(&tile.bad_key, inv[ph]);
        tmem_copy_wait({bar, sg});
    }
}
template <bool Key, bool PartialPage, bool Compact>
static __device__ void pair_stage_chunks(StagedPairTile& tile, Attention r,
                                         const StagedPairMaps& maps, const int* inv, int pbase,
                                         int kvh, int rank, TileVis vis) {
    for (int c = Key ? 1 : 0; c * FK < vis.end; ++c) {
        const Word sg = static_cast<Word>(c) & 1;
        if (c >= 2)
            tmem_mma_wait({
                tmem_smem(Key ? &tile.scores_ready[sg] : &tile.output_ready[sg]),
                (static_cast<Word>(c - 2) >> 1) & 1,
            });
        pair_stage_decoded<Key, PartialPage, Compact>(tile, r, maps, inv, pbase, c * FK, kvh, rank,
                                                      vis, sg);
        if constexpr (Compact) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            pair_arrive(tmem_smem(Key ? &tile.key_ready[sg] : &tile.operands_ready[sg]));
        } else if constexpr (Key) {
            pair_publish<1, staged_producers, FQ>(tmem_smem(&tile.key_ready[sg]));
        } else {
            pair_publish<3, staged_producers, staged_value_leader>(
                tmem_smem(&tile.operands_ready[sg]));
        }
    }
}
template <bool PartialPage, int Count>
__launch_bounds__(Count > 1 ? staged_compact_threads : pair_threads, 1)
    __attribute__((cluster_dims(2, 1, 1)))
    __global__ void tmem_staged_pair_attention(const __grid_constant__ StagedRequests<Count> reqs,
                                               const __grid_constant__ StagedPairMaps maps,
                                               const int* inv) {
    extern __shared__ StagedPairTile sh_pair[];
    auto& tile = sh_pair[0];
    using Cluster = cooperative_groups::cluster_group;
    constexpr bool cmp = Count > 1;
    static_assert(!cmp || !PartialPage);
    const int rank = static_cast<int>(Cluster::block_rank());
    const Attention r = reqs.items[reqs.lane()];
    const int pbase = reqs.lane() * ((r.position + flash_chunk) / P);
    const int row = static_cast<int>(blockIdx.x) * FR;
    const int head = static_cast<int>(blockIdx.y) * OH;
    const int kvh = head / ratio;
    const int pos = r.position + row;
    const int end = pos + ((2 - rank) * FR);
    const int fend = PartialPage ? end - (end % P) : end;
    const int warp = static_cast<int>(threadIdx.x / 32);
    const bool kp =
        cmp ? threadIdx.x == FQ : threadIdx.x >= FQ && threadIdx.x < staged_value_leader;
    const bool vp = cmp ? threadIdx.x == staged_compact_value_leader
                        : threadIdx.x >= staged_value_leader && threadIdx.x < tmem_threads;
    tmem_initialize<true, true>(tile, warp,
                                {tmem_smem(&tile.copy_ready), tmem_smem(&tile.scores_ready[0])});
    if constexpr (cmp)
        tmem_stage_query<FQ, staged_compact_threads / 32>(tile, r, {row, head});
    else if (threadIdx.x < tmem_threads)
        tmem_stage_query(tile, r, {row, head});
    __syncthreads();
    if (kp)
        pair_stage_decoded<true, PartialPage, cmp>(tile, r, maps, inv, pbase, 0, kvh, rank,
                                                   {fend, end}, 0);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    Cluster::sync();
    if (rank == 0 && threadIdx.x == (cmp ? staged_compact_issuer : tmem_threads))
        pair_issue_mmas<true>(tile, end);
    if (warp < FQ / 32) {
        const Word ra = tile.tmem + ((static_cast<Word>(warp) * 32) << 16);
        FlashSoftmax st{-CUDART_INF_F, 0.0F};
        for (int first = 0, c = 0; first < end; first += FK, ++c) {
            const Word idx = static_cast<Word>(c);
            const Word sg = idx & 1;
            const Word ph = (idx >> 1) & 1;
            tmem_mma_wait({tmem_smem(&tile.scores_ready[sg]), ph});
            if (c >= 2)
                tmem_mma_wait({tmem_smem(&tile.output_ready[sg]), ph ^ 1});
            const float h = tmem_softmax_chunk<true>(tile.probability[sg],
                                                     {ra, pos, first, tmem_scores + (sg * FK)}, st);
            if (c != 0) {
                tmem_mma_wait({tmem_smem(&tile.output_ready[1 - sg]), ((idx - 1) >> 1) & 1});
                tmem_correct_output({ra, h});
            }
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            pair_publish<2, FQ, 0>(tmem_smem(&tile.operands_ready[sg]));
        }
        const auto fc = static_cast<Word>((end - 1) / FK);
        tmem_mma_wait({tmem_smem(&tile.output_ready[fc & 1]), (fc >> 1) & 1});
        tmem_store_output<cmp>(ra, st, r, {row, head});
    }
    if (kp)
        pair_stage_chunks<true, PartialPage, cmp>(tile, r, maps, inv, pbase, kvh, rank,
                                                  {fend, end});
    if (vp)
        pair_stage_chunks<false, PartialPage, cmp>(tile, r, maps, inv, pbase, kvh, rank,
                                                   {fend, end});
    Cluster::sync();
    if (warp == 0)
        dealloc_tmem<true>(tile.tmem);
    pair_repair(tile, r, row, head);
}
template <bool Key, class Tile>
static __device__ void single_stage(Tile& tile, const StagedPairMaps& maps, const int* inv,
                                    int pbase, int kvh, int kvhs, int end) {
    auto& dst = [&] -> auto& {
        if constexpr (Key)
            return tile.key;
        else
            return tile.value;
    }();
    auto& rdy = Key ? tile.key_ready : tile.value_ready;
    for (int c = 0; c * FK < end; ++c) {
        const Word sg = static_cast<Word>(c) & 1;
        if (c >= 2) {
            const auto old = static_cast<Word>(c - 2);
            const Word ret =
                Key ? tmem_smem(&tile.scores_ready[old % 3]) : tmem_smem(&tile.output_ready[sg]);
            tmem_copy_wait({ret, Key ? (old / 3) & 1 : (old >> 1) & 1});
        }
        const int first = c * FK;
        const int ph = ((pbase + (first / P)) * kvhs) + kvh;
        if constexpr (Key)
            if (sg == 0 && inv[ph] < end)
                atomicMin(&tile.bad_key, inv[ph]);
        expect_copy(Key ? &maps.keys : &maps.values, dst[sg], tmem_smem(&rdy[sg]),
                    {first % P, ph * SP}, sizeof(dst[0]));
    }
}
static __device__ void single_issue_score(StagedSingleTile& tile, int c) {
    const Word idx = static_cast<Word>(c);
    const Word ks = idx & 1;
    const int ss = c % 3;
    tmem_copy_wait({tmem_smem(&tile.key_ready[ks]), (idx >> 1) & 1});
    tmem_query_key<false, true>(tile, {
                                          tmem_smem(&tile.scores_ready[ss]),
                                          tmem_scores + (static_cast<Word>(ss) * FK),
                                          static_cast<int>(ks),
                                      });
}
static __device__ void single_issue_mmas(StagedSingleTile& tile, int end) {
    single_issue_score(tile, 0);
    if (end > FK)
        single_issue_score(tile, 1);
    constexpr Word inst = (Word{FQ / 16} << 24) | (Word{channels / 8} << 17) | (1U << 16) |
                          (1U << 4) | (1U << 7) | (1U << 10);
    for (int c = 0; c * FK < end; ++c) {
        if ((c + 2) * FK < end)
            single_issue_score(tile, c + 2);
        const Word idx = static_cast<Word>(c);
        const Word sg = idx & 1;
        const Word ph = (idx >> 1) & 1;
        tmem_copy_wait({tmem_smem(&tile.value_ready[sg]), ph});
        tmem_mma_wait({tmem_smem(&tile.probability_ready[sg]), ph});
        const Word pr = staged_single_probability + (sg * (FK / 2));
#pragma unroll
        for (int tok = 0; tok < FK; tok += 16) {
            const auto v = tmem_descriptor<true>(&tile.value[sg][0][tok][0]);
            asm volatile("{ .reg .pred accum;\n"
                         "setp.ne.u32 accum, %4, 0;\n"
                         "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, "
                         "{%5,%5,%5,%5}, accum; }" ::"r"(tile.tmem),
                         "r"(tile.tmem + pr + (tok / 2)), "l"(v), "r"(inst),
                         "r"(static_cast<int>(c != 0 || tok != 0)), "r"(0)
                         : "memory");
        }
        tmem_commit(tmem_smem(&tile.output_ready[sg]));
    }
}
template <int Count>
__global__ __launch_bounds__(256, 1) void tmem_staged_single_attention(
    const __grid_constant__ StagedRequests<Count> reqs, const __grid_constant__ StagedPairMaps maps,
    const int* inv) {
    extern __shared__ StagedSingleTile sh_single[];
    auto& tile = sh_single[0];
    const Attention r = reqs.items[reqs.lane()];
    const int row = static_cast<int>(blockIdx.x) * FR;
    const int head = static_cast<int>(blockIdx.y) * OH;
    const int end = r.position + row + FR;
    const int pbase = reqs.lane() * ((r.position + flash_chunk) / P);
    const Word warp = threadIdx.x / 32;
    if (threadIdx.x == 0) {
        tile.bad_key = INT_MAX;
        for (int s = 0; s < 2; ++s) {
            pipeline_init(tile.key_ready[s], 1);
            pipeline_init(tile.value_ready[s], 1);
            pipeline_init(tile.output_ready[s], 1);
            pipeline_init(tile.probability_ready[s], FQ / 32);
        }
        for (auto& b : tile.scores_ready)
            pipeline_init(b, 1);
    }
    if (warp == 0)
        alloc_tmem_cta1(tile.tmem);
    tmem_stage_query<FQ, 8>(tile, r, {row, head, FR});
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x < FQ)
        staged_softmax_loop<false>(tile, r, {row, head, FR},
                                   static_cast<Word>((end + FK - 1) / FK));
    else if (threadIdx.x == 128)
        single_stage<true>(tile, maps, inv, pbase, head / ratio, r.cache.kv_heads, end);
    else if (threadIdx.x == 160)
        single_stage<false>(tile, maps, inv, pbase, head / ratio, r.cache.kv_heads, end);
    else if (threadIdx.x == 192)
        single_issue_mmas(tile, end);
    __syncthreads();
    if (warp == 0)
        dealloc_tmem<false>(tile.tmem);
    tmem_repair_ordered(tile, r, {row, head, FR});
}
static __device__ void stage_page_keys(StagedPageTile& tile, const StagedPairMaps& maps,
                                       const int* inv, PageHeads h, Word pages) {
    for (Word pg = 0; pg < pages; ++pg) {
        if (pg != 0)
            tmem_copy_wait({tmem_smem(&tile.scores_ready[(pg - 1) & 1]), ((pg - 1) >> 1) & 1});
        const int ph = ((h.base + static_cast<int>(pg)) * h.stride) + h.index;
        if (inv[ph] != INT_MAX)
            atomicMin(&tile.bad_key, inv[ph]);
        expect_copy(&maps.keys, tile.key, tmem_smem(&tile.key_ready[pg & 1]), {0, ph * SP},
                    sizeof(tile.key));
    }
}
template <int N, cute::UMMA::Major B> static __device__ __forceinline__ std::uint64_t page_inst() {
    return cute::UMMA::make_runtime_instr_desc<cute::bfloat16_t, cute::bfloat16_t, float, FQ, N,
                                               cute::UMMA::Major::K, B>();
}
static __device__ void issue_page_scores(StagedPageTile& tile, Word pg) {
    using Atom = cute::SM100_MMA_F16BF16_SS<cute::bfloat16_t, cute::bfloat16_t, float, FQ, SPK,
                                            cute::UMMA::Major::K, cute::UMMA::Major::K>;
    const Word sl = pg & 1;
    const Word sc = tile.tmem + tmem_scores + (sl * SPK);
    tmem_copy_wait({tmem_smem(&tile.key_ready[sl]), (pg >> 1) & 1});
#pragma unroll
    for (int d = 0; d < channels; d += 16)
        Atom::fma(tmem_descriptor(&tile.query[d / SW][0][d % SW]),
                  tmem_descriptor(&tile.key[d / SW][0][d % SW]), sc, static_cast<uint32_t>(d != 0),
                  page_inst<SPK, cute::UMMA::Major::K>());
    if (cute::elect_one_sync() != 0U)
        tmem_commit(tmem_smem(&tile.scores_ready[sl]));
}
static __device__ void issue_page_values(StagedPageTile& tile, Word c) {
    using Atom = cute::SM100_MMA_F16BF16_TS<cute::bfloat16_t, cute::bfloat16_t, float, FQ, channels,
                                            cute::UMMA::Major::K, cute::UMMA::Major::MN>;
    const Word pr = staged_page_score(c);
    const Word sg = c & 1;
#pragma unroll
    for (int tok = 0; tok < FK; tok += 16)
        Atom::fma(tile.tmem + pr + (tok / 2), tmem_descriptor<true>(&tile.value[sg][0][tok][0]),
                  tile.tmem, static_cast<uint32_t>(c != 0 || tok != 0),
                  page_inst<channels, cute::UMMA::Major::MN>());
    if (cute::elect_one_sync() != 0U)
        tmem_commit(tmem_smem(&tile.output_ready[sg]));
}
template <bool Look> static __device__ void issue_page_mmas(StagedPageTile& tile, Word chunks) {
    issue_page_scores(tile, 0);
    for (Word c = 0; c < chunks; ++c) {
        const Word sg = c & 1;
        const Word ph = (c >> 1) & 1;
        if constexpr (Look)
            if (sg == 0 && c + 2 < chunks)
                issue_page_scores(tile, (c >> 1) + 1);
        tmem_copy_wait({tmem_smem(&tile.value_ready[sg]), ph});
        tmem_mma_wait({tmem_smem(&tile.probability_ready[sg]), ph});
        issue_page_values(tile, c);
        if constexpr (!Look)
            if (sg == 0 && c + 2 < chunks)
                issue_page_scores(tile, (c >> 1) + 1);
    }
}
template <int Count, bool Look>
__global__ __launch_bounds__(256, 1) void tmem_staged_page_attention(
    const __grid_constant__ StagedRequests<Count> reqs, const __grid_constant__ StagedPairMaps maps,
    const int* inv) {
    extern __shared__ StagedPageTile sh_page[];
    auto& tile = sh_page[0];
    const int lane = reqs.lane();
    const int row = static_cast<int>(blockIdx.x) * FR;
    const int head = static_cast<int>(blockIdx.y) * OH;
    const Attention r = reqs.items[lane];
    const int arows = min(FR, reqs.rows[lane] - row);
    if (arows <= 0)
        return;
    const int end = r.position + row + arows;
    const auto chunks = static_cast<Word>((end + FK - 1) / FK);
    const Word warp = threadIdx.x / 32;
    if (threadIdx.x == 0) {
        tile.bad_key = INT_MAX;
        for (int s = 0; s < 2; ++s) {
            pipeline_init(tile.key_ready[s], 1);
            pipeline_init(tile.value_ready[s], 1);
            pipeline_init(tile.scores_ready[s], 1);
            pipeline_init(tile.output_ready[s], 1);
            pipeline_init(tile.probability_ready[s], FQ / 32);
        }
    }
    if (warp == 0)
        alloc_tmem_cta1(tile.tmem);
    tmem_stage_query<FQ, 8>(tile, r, {row, head, arows});
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x < FQ)
        staged_softmax_loop<true>(tile, r, {row, head, arows}, chunks);
    else if (threadIdx.x == 128)
        stage_page_keys(tile, maps, inv, {reqs.page_base[lane], r.cache.kv_heads, head / ratio},
                        (chunks + 1) / 2);
    else if (threadIdx.x == 160)
        single_stage<false>(tile, maps, inv, reqs.page_base[lane], head / ratio, r.cache.kv_heads,
                            end);
    else if (warp == 6)
        issue_page_mmas<Look>(tile, chunks);
    __syncthreads();
    if (warp == 0)
        dealloc_tmem<false>(tile.tmem);
    tmem_repair_ordered(tile, r, {row, head, arows});
}
#define SGLANG_PREDEC(C, P)                                                                        \
    template __global__ void pair_predecode<C, P>(const __grid_constant__ StagedRequests<C>,       \
                                                  StagedPlanes)
#define SGLANG_SPAIR(P, C)                                                                         \
    template __global__ void tmem_staged_pair_attention<P, C>(                                     \
        const __grid_constant__ StagedRequests<C>, const __grid_constant__ StagedPairMaps,         \
        const int*)
#define SGLANG_SSING(C)                                                                            \
    template __global__ void tmem_staged_single_attention<C>(                                      \
        const __grid_constant__ StagedRequests<C>, const __grid_constant__ StagedPairMaps,         \
        const int*)
#define SGLANG_SPAGE(C, L)                                                                         \
    template __global__ void tmem_staged_page_attention<C, L>(                                     \
        const __grid_constant__ StagedRequests<C>, const __grid_constant__ StagedPairMaps,         \
        const int*)
SGLANG_PREDEC(1, false);
SGLANG_PREDEC(1, true);
SGLANG_PREDEC(2, false);
SGLANG_PREDEC(4, false);
SGLANG_PREDEC(4, true);
SGLANG_SPAIR(false, 1);
SGLANG_SPAIR(true, 1);
SGLANG_SPAIR(false, 2);
SGLANG_SPAIR(false, 4);
SGLANG_SSING(1);
SGLANG_SSING(4);
SGLANG_SPAGE(1, false);
SGLANG_SPAGE(1, true);
SGLANG_SPAGE(2, false);
SGLANG_SPAGE(4, false);
#undef SGLANG_PREDEC
#undef SGLANG_SPAIR
#undef SGLANG_SSING
#undef SGLANG_SPAGE
}
