#include "sglang/ops/cuda_status.h"
#include "sglang/ops/sm100_host.h"
#include "sglang/text/gqa/tmem_ops.cuh"
#include <algorithm>
#include <climits>
#include <cudaTypedefs.h>
namespace sglang {
using namespace gqa_prefill;
using namespace gqa_prefill::tmem;
namespace {
using u16 = std::uint16_t;
constexpr int P = mxfp8_page_size;
constexpr int max_phys_pages = INT_MAX / P + 1;
struct FlashCoords {
    int channel, row;
};
struct KvChunk {
    int first, count;
};
struct RawPrefillPair {
    Attention lanes[2];
    CUtensorMap keys[2]{};
    CUtensorMap values[2]{};
    int rows[2]{};
};
struct PairCoords {
    int channel, token, page;
};
struct PairHead {
    int kv_head, rank;
};
struct PairChunk {
    int first, full_end, end;
};
struct PairVector {
    int half, row, vector, scale_channel, token;
};
struct PairInputLane {
    int row, vector;
};
struct TmemAttentionBatch {
    PagedAttentionBatch tiles;
    CUtensorMap key_maps[paged_batch_sequences]{};
    CUtensorMap value_maps[paged_batch_sequences]{};
};
__device__ void flash_tma_copy(const CUtensorMap* map, void* dst, Word bar, FlashCoords at) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"(tmem_smem(dst)),
                 "l"(map), "r"(at.channel), "r"(at.row), "r"(bar)
                 : "memory");
}
template <int Issuer = 0>
__device__ void flash_tma_prefetch(FlashPayload& raw, Attention req, int first, int kv,
                                   const CUtensorMap* keys, const CUtensorMap* vals, Word bar) {
    if (threadIdx.x != Issuer)
        return;
    const int row = (req.pages[first / P] * P) + (first % P);
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar),
                 "r"(static_cast<Word>(sizeof(FlashPayload)))
                 : "memory");
    flash_tma_copy(keys, raw.key, bar, {kv * channels, row});
    flash_tma_copy(vals, raw.value, bar, {kv * channels, row});
}
template <bool Paired = false> __device__ __forceinline__ void tmem_dealloc(Word tmem) {
    if constexpr (Paired)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tmem),
                     "r"(tmem_cols)
                     : "memory");
    else
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem),
                     "r"(tmem_cols)
                     : "memory");
}
template <bool Key, bool Partial = false, typename Decoded>
__device__ void tmem_stage_kv(Decoded& dec, int& bad_key, const FlashPayload& pay, Attention req,
                              int kv, KvChunk chunk) {
    constexpr int ve = 16;
    constexpr int tl = channels / ve;
    const int prod = static_cast<int>(threadIdx.x) - flash_queries;
    const int vec = prod % tl;
    const int ch = vec * ve;
    const int page = req.pages[chunk.first / P];
    const auto* sc = Key ? req.cache.key_scales : req.cache.value_scales;
    const auto* bytes = Key ? req.cache.key_payload : req.cache.value_payload;
    const auto& raw = Key ? pay.key : pay.value;
    for (int i = prod / tl; i < flash_keys; i += tmem_producers / tl) {
        const int sub = ch / tmem_swizzle;
        const int col = ch % tmem_swizzle;
        const int tok = (chunk.first + i) % P;
        const auto s = scale_offset(req.cache.kv_heads, {page, tok, kv, ch / mxfp8_group_size});
        bool bad = false;
        uint4 packed[2]{};
        if (!Partial || i < chunk.count) {
            const auto d = Partial
                               ? *reinterpret_cast<const uint4*>(
                                     bytes + payload_offset(req.cache.kv_heads, page, tok, kv) + ch)
                               : raw[i][vec];
            tmem_decode(reinterpret_cast<u16*>(packed), d, sc[s], bad);
        }
        *reinterpret_cast<uint4*>(&dec[sub][i][tmem_swizzled(i, col)]) = packed[0];
        *reinterpret_cast<uint4*>(&dec[sub][i][tmem_swizzled(i, col + 8)]) = packed[1];
        const auto inv = __ballot_sync(warp_mask, bad);
        if (ch == 0 && ((inv >> (static_cast<Word>(prod) & 16U)) & 0xffffU) != 0)
            atomicMin(&bad_key, chunk.first + i);
    }
}
struct StageChunk {
    int first, end, kv;
    TmemWait wait;
};
template <bool Key, bool Fence, typename Decoded>
__device__ __forceinline__ void
tmem_stage_chunk(Decoded& dec, int& bad_key, const FlashPayload& raw, Attention req, StageChunk s) {
    if (s.end - s.first < flash_keys) {
        tmem_stage_kv<Key, true>(dec, bad_key, raw, req, s.kv, {s.first, s.end - s.first});
    } else {
        if constexpr (Key)
            tmem_copy_wait(s.wait);
        tmem_stage_kv<Key>(dec, bad_key, raw, req, s.kv, {s.first, flash_keys});
    }
    if constexpr (Fence)
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
template <int Bar, int Cnt, int Leader>
__device__ __forceinline__ void pipeline_publish(unsigned long long& ready) {
    asm volatile("fence.proxy.async.shared::cta;\nbar.sync %0, %1;" ::"n"(Bar), "n"(Cnt)
                 : "memory");
    if (threadIdx.x == Leader)
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(tmem_smem(&ready))
                     : "memory");
}
__device__ void pipeline_issue(TmemPipelineTile& tile, int chunks) {
    for (int c = 0; c < chunks; ++c) {
        const auto idx = static_cast<Word>(c);
        const Word st = idx & 1U;
        const Word ph = (idx >> 1U) & 1U;
        if (c + 1 < chunks) {
            tmem_copy_wait({tmem_smem(&tile.key_ready), st ^ 1U});
            tmem_query_key<false, false, pipeline_members>(
                tile,
                {tmem_smem(&tile.scores_ready[1U - st]), tmem_scores + ((1U - st) * flash_keys)});
        }
        tmem_copy_wait({tmem_smem(&tile.operands_ready[st]), ph});
        tmem_probability_value<false, pipeline_members>(tile.tmem, tile.probability[st],
                                                        tile.value[st],
                                                        tmem_smem(&tile.output_ready[st]), c != 0);
    }
}
__device__ void pipeline_produce(TmemPipelineTile& tile, Attention req, int kv, int end,
                                 const CUtensorMap* keys, const CUtensorMap* vals) {
    const Word copy = tmem_smem(&tile.copy_ready);
    flash_tma_prefetch<flash_queries>(tile.raw[0], req, 0, kv, keys, vals, copy);
    tmem_stage_chunk<true, false>(tile.key, tile.bad_key, tile.raw[0], req,
                                  {0, end, kv, {copy, 0U}});
    pipeline_publish<1, tmem_producers, flash_queries>(tile.key_ready);
    if (2 * flash_keys <= end)
        flash_tma_prefetch<flash_queries>(tile.raw[1], req, flash_keys, kv, keys, vals, copy);
    for (int f = 0, c = 0; f < end; f += flash_keys, ++c) {
        const auto idx = static_cast<Word>(c);
        const Word st = idx & 1U;
        const Word ph = (idx >> 1U) & 1U;
        if (c >= 2)
            tmem_mma_wait({tmem_smem(&tile.output_ready[st]), ph ^ 1});
        tmem_stage_chunk<false, false>(tile.value[st], tile.bad_key, tile.raw[st], req,
                                       {f, end, kv, {copy, st}});
        pipeline_publish<1, tmem_producers, flash_queries>(tile.operands_ready[st]);
        if (f + flash_keys < end) {
            tmem_mma_wait({tmem_smem(&tile.scores_ready[st]), ph});
            tmem_stage_chunk<true, false>(tile.key, tile.bad_key, tile.raw[st ^ 1U], req,
                                          {f + flash_keys, end, kv, {copy, st ^ 1U}});
            pipeline_publish<1, tmem_producers, flash_queries>(tile.key_ready);
            if (f + (3 * flash_keys) <= end)
                flash_tma_prefetch<flash_queries>(tile.raw[st], req, f + (2 * flash_keys), kv, keys,
                                                  vals, copy);
        }
    }
}
template <bool Pipeline, typename Tile>
__device__ __forceinline__ void staged_softmax(Tile& tile, Attention req, TmemRows rows, int end,
                                               Word warp) {
    const int pos = req.position + rows.row;
    const Word addr = tile.tmem + ((warp * 32U) << 16U);
    const int lane = static_cast<int>(threadIdx.x % 32U);
    const int mem = lane < 16 ? (static_cast<int>(warp) * 16) + lane : -1;
    FlashSoftmax state{-CUDART_INF_F, 0.0F};
    for (int f = 0, c = 0; f < end; f += flash_keys, ++c) {
        const auto idx = static_cast<Word>(c);
        const Word st = idx & 1U;
        const Word ph = (idx >> 1U) & 1U;
        tmem_mma_wait({tmem_smem(&tile.scores_ready[st]), ph});
        if (c >= 2)
            tmem_mma_wait({tmem_smem(&tile.output_ready[st]), ph ^ 1});
        const Word sc = tmem_scores + (st * flash_keys);
        const float hist = [&] {
            if constexpr (Pipeline)
                return tmem_softmax_chunk<true>(tile.probability[st], {addr, pos, f, sc, mem},
                                                state);
            return tmem_softmax_chunk<true>(tile.probability[st], {addr, pos, f, sc}, state);
        }();
        if (c != 0) {
            tmem_mma_wait({tmem_smem(&tile.output_ready[1U - st]), ((idx - 1U) >> 1U) & 1U});
            tmem_correct_output({addr, hist});
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        if constexpr (Pipeline)
            pipeline_publish<2, flash_queries, 0>(tile.operands_ready[st]);
        else
            pair_publish<2, flash_queries, 0>(tmem_smem(&tile.operands_ready[st]));
    }
    const auto last = static_cast<Word>((end - 1) / flash_keys);
    tmem_mma_wait({tmem_smem(&tile.output_ready[last & 1U]), (last >> 1U) & 1U});
    if constexpr (Pipeline)
        tmem_store_output(addr, state, req, rows, mem);
    else
        tmem_store_output(addr, state, req, rows);
}
__launch_bounds__(pipeline_threads, 1)
    __global__ void tmem_pipeline_attention(Attention req, const __grid_constant__ CUtensorMap kmap,
                                            const __grid_constant__ CUtensorMap vmap, int rows) {
    extern __shared__ TmemPipelineTile shared_pipeline[];
    auto& tile = shared_pipeline[0];
    const int row = static_cast<int>(blockIdx.x) * pipeline_rows;
    const int head = static_cast<int>(blockIdx.y) * ordered_heads;
    const int act = min(pipeline_rows, rows - row);
    const int end = req.position + row + act;
    const int warp = static_cast<int>(threadIdx.x / 32U);
    tmem_initialize(tile, warp, {tmem_smem(&tile.copy_ready), tmem_smem(&tile.scores_ready[0])});
    if (threadIdx.x == 0) {
        pipeline_init(tile.key_ready, 1);
        pipeline_init(tile.scores_ready[1], 1);
        for (int s = 0; s < 2; ++s) {
            pipeline_init(tile.output_ready[s], 1);
            pipeline_init(tile.operands_ready[s], 2);
        }
    }
    if (threadIdx.x < tmem_threads)
        tmem_stage_query<pipeline_members>(tile, req, {row, head, act});
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x < flash_queries) {
        staged_softmax<true>(tile, req, {row, head, act}, end, static_cast<Word>(warp));
    } else if (threadIdx.x < tmem_threads) {
        pipeline_produce(tile, req, head / ratio, end, &kmap, &vmap);
    } else if (threadIdx.x == tmem_threads) {
        tmem_copy_wait({tmem_smem(&tile.key_ready), 0});
        tmem_query_key<false, false, pipeline_members>(tile, {tmem_smem(&tile.scores_ready[0])});
        pipeline_issue(tile, (end + flash_keys - 1) / flash_keys);
    }
    __syncthreads();
    if (warp == 0)
        tmem_dealloc(tile.tmem);
    tmem_repair_ordered(tile, req, {row, head, act});
}
__device__ __forceinline__ void tmem_flash_tile(TmemFlashTile& tile, Attention req,
                                                const CUtensorMap& kmap, const CUtensorMap& vmap,
                                                int rows, int row) {
    const int act = min(flash_rows, rows - row);
    const int head = static_cast<int>(blockIdx.y) * ordered_heads;
    const int pos = req.position + row;
    const int end = pos + act;
    const int kv = head / ratio;
    const int warp = static_cast<int>(threadIdx.x / 32U);
    const bool smax = warp < flash_queries / 32;
    const Word copy = tmem_smem(&tile.copy_ready);
    const Word mma = tmem_smem(&tile.mma_ready);
    tmem_initialize(tile, warp, {copy, mma});
    tmem_stage_query(tile, req, {row, head, act});
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const Word addr = tile.tmem + ((static_cast<Word>(warp) * 32U) << 16U);
    FlashSoftmax state{-CUDART_INF_F, 0.0F};
    if (end >= flash_keys)
        flash_tma_prefetch(tile.raw[0], req, 0, kv, &kmap, &vmap, copy);
    if (!smax)
        tmem_stage_chunk<true, true>(tile.key, tile.bad_key, tile.raw[0], req,
                                     {0, end, kv, {copy, 0U}});
    __syncthreads();
    for (int f = 0; f < end; f += flash_keys) {
        const int nxt = f + flash_keys;
        const int buf = (f / flash_keys) % 2;
        if (nxt < end && end - nxt >= flash_keys)
            flash_tma_prefetch(tile.raw[1 - buf], req, nxt, kv, &kmap, &vmap, copy);
        if (threadIdx.x == 0)
            tmem_query_key(tile, {mma});
        if (smax) {
            tmem_mma_wait({mma, 0});
            const float hist = tmem_softmax_chunk<true>(tile.probability, {addr, pos, f}, state);
            if (f != 0)
                tmem_correct_output({addr, hist});
            asm volatile("tcgen05.fence::before_thread_sync;\nfence.proxy.async.shared::cta;" ::
                             : "memory");
        } else {
            tmem_stage_chunk<false, true>(tile.value, tile.bad_key, tile.raw[buf], req,
                                          {f, end, kv, {copy, static_cast<Word>(buf)}});
        }
        __syncthreads();
        if (threadIdx.x == 0)
            tmem_probability_value(tile.tmem, tile.probability, tile.value, mma, f != 0);
        if (!smax && nxt < end)
            tmem_stage_chunk<true, true>(tile.key, tile.bad_key, tile.raw[1 - buf], req,
                                         {nxt, end, kv, {copy, static_cast<Word>(1 - buf)}});
        tmem_mma_wait({mma, 1});
        __syncthreads();
    }
    if (smax)
        tmem_store_output(addr, state, req, {row, head, act});
    __syncthreads();
    if (warp == 0)
        tmem_dealloc(tile.tmem);
    tmem_repair_ordered(tile, req, {row, head, act});
}
__launch_bounds__(tmem_threads, 1)
    __global__ void tmem_flash_attention(Attention req, const __grid_constant__ CUtensorMap kmap,
                                         const __grid_constant__ CUtensorMap vmap, int rows) {
    alignas(1024) extern __shared__ unsigned char flash_shared[];
    tmem_flash_tile(*reinterpret_cast<TmemFlashTile*>(flash_shared), req, kmap, vmap, rows,
                    static_cast<int>(blockIdx.x) * flash_rows);
}
__global__
__launch_bounds__(tmem_threads,
                  1) void tmem_flash_attention_pair(const __grid_constant__ RawPrefillPair reqs) {
    alignas(1024) extern __shared__ unsigned char flash_pair_shared[];
    const int lane = static_cast<int>(blockIdx.z);
    const int row = static_cast<int>(blockIdx.x) * flash_rows;
    if (row < reqs.rows[lane])
        tmem_flash_tile(*reinterpret_cast<TmemFlashTile*>(flash_pair_shared), reqs.lanes[lane],
                        reqs.keys[lane], reqs.values[lane], reqs.rows[lane], row);
}
__device__ void pair_copy_payload(const CUtensorMap* map, void* dst, Word bar, PairCoords at) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];" ::"r"(tmem_smem(dst)),
                 "l"(map), "r"(at.channel), "r"(at.token), "r"(at.page * pair_page_halves), "r"(bar)
                 : "memory");
}
template <int Issuer = 0>
__device__ void pair_prefetch(PairPayload& raw, Attention req, const PairMaps& maps, int first,
                              PairHead grp, Word bar) {
    if (threadIdx.x != Issuer)
        return;
    const int page = req.pages[first / P];
    const int head = grp.kv_head * channels;
    const int scales = (page * req.cache.kv_heads) + grp.kv_head;
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar),
                 "r"(static_cast<Word>(sizeof(PairPayload)))
                 : "memory");
    pair_copy_payload(&maps.keys, raw.key, bar, {head, grp.rank * pair_key_rows, page});
    pair_copy_payload(&maps.values, raw.value, bar,
                      {head + (grp.rank * pair_value_channels), 0, page});
    flash_tma_copy(&maps.key_scales, raw.key_scales, bar, {0, scales});
    flash_tma_copy(&maps.value_scales, raw.value_scales, bar, {0, scales});
}
template <bool Key>
__device__ __forceinline__ void pair_decode_payload(u16* out, const PairPayload& pay, PairVector at,
                                                    bool& bad) {
    constexpr int vsw = pair_value_swizzle / sizeof(uint4);
    const auto* sc = Key ? pay.key_scales : pay.value_scales;
    const int s = ((at.token % mxfp8_group_size) * (pair_scale_bytes / mxfp8_group_size)) +
                  ((at.token / mxfp8_group_size) * mxfp8_groups) +
                  (at.scale_channel / mxfp8_group_size);
    const Word vc = static_cast<Word>(at.vector) ^ static_cast<Word>(at.row % vsw);
    const uint4 d = Key ? pay.key[at.half][at.row][at.vector] : pay.value[at.half][at.row][vc];
    tmem_decode(out, d, sc[s], bad);
}
template <bool Key, int TL> __device__ __forceinline__ PairInputLane pair_input_lane(int prod) {
    constexpr int vps = tmem_swizzle / 16;
    const auto row = static_cast<Word>(prod / TL);
    const int vec = prod % TL;
    if constexpr (Key)
        return {static_cast<int>(row), vec};
    constexpr Word prb = static_cast<Word>(vps) | 1U;
    return {
        static_cast<int>(row ^ (static_cast<Word>(vec / vps) * prb)),
        (vec % vps) + (static_cast<int>(row & 1U) * vps),
    };
}
template <bool Key, bool PartialPage>
__device__ void pair_stage_kv(PairTile& tile, const PairPayload& pay, const Attention& req,
                              PairHead grp, PairChunk chunk, Word stage = 0) {
    constexpr int ve = 16;
    constexpr int width = Key ? channels : pair_value_channels;
    constexpr int rows = Key ? pair_key_rows : flash_keys;
    constexpr int tl = width / ve;
    constexpr Word lmask = static_cast<Word>(tl) - 1U;
    const int prod = static_cast<int>(threadIdx.x) - flash_queries;
    const auto [r0, vec] = pair_input_lane<Key, tl>(prod);
    const int ch = vec * ve;
    const int sch = ch + (Key ? 0 : grp.rank * pair_value_channels);
    const int half = (chunk.first / flash_keys) % pair_page_halves;
    const bool tail = PartialPage && chunk.first >= chunk.full_end;
    const int page = tail ? req.pages[chunk.first / P] : 0;
    for (int i = r0; i < rows; i += tmem_producers / tl) {
        const int sub = ch / tmem_swizzle;
        const int col = ch % tmem_swizzle;
        const int lo = tmem_swizzled(i, col);
        const int hi = tmem_swizzled(i, col + 8);
        const int log = chunk.first + i + (Key ? grp.rank * pair_key_rows : 0);
        const int tok = log % P;
        bool bad = false;
        uint4 packed[2]{};
        auto* dec = reinterpret_cast<u16*>(packed);
        if (tail) {
            if (log < chunk.end)
                pair_decode_tail<Key>(dec, req.cache, page, tok, grp.kv_head, sch, bad);
        } else {
            pair_decode_payload<Key>(dec, pay, {half, i, vec, sch, tok}, bad);
        }
        if constexpr (Key) {
            *reinterpret_cast<uint4*>(&tile.key[sub][i][lo]) = packed[0];
            *reinterpret_cast<uint4*>(&tile.key[sub][i][hi]) = packed[1];
            const Word act = __ballot_sync(warp_mask, bad);
            const Word lb = (static_cast<Word>(prod) % 32U) & ~lmask;
            if (vec == 0 && ((act >> lb) & ((1U << static_cast<Word>(tl)) - 1U)) != 0)
                atomicMin(&tile.bad_key, log);
        } else {
            *reinterpret_cast<uint4*>(&tile.value[stage][sub][i][lo]) = packed[0];
            *reinterpret_cast<uint4*>(&tile.value[stage][sub][i][hi]) = packed[1];
            if (bad)
                atomicMin(&tile.bad_key, log);
        }
    }
}
template <bool PartialPage>
__device__ __forceinline__ void pair_produce(PairTile& tile, const Attention& req,
                                             const PairMaps& maps, PairHead grp, PairChunk chunk,
                                             TmemBarriers bars) {
    for (int f = chunk.first, i = 0; f < chunk.end; f += flash_keys, ++i) {
        const auto seq = static_cast<Word>(i);
        const Word st = seq & 1U;
        const Word ph = (seq >> 1U) & 1U;
        const Word buf = static_cast<Word>(f / P) & 1U;
        if (i >= 2)
            tmem_mma_wait({tmem_smem(&tile.output_ready[st]), ph ^ 1U});
        pair_stage_kv<false, PartialPage>(tile, tile.raw[buf], req, grp,
                                          {f, chunk.full_end, chunk.end}, st);
        pair_publish<1, tmem_producers, flash_queries>(tmem_smem(&tile.operands_ready[st]));
        const int nxt = f + flash_keys;
        if (nxt >= chunk.end)
            break;
        const bool np = nxt % P == 0;
        if (np && nxt < chunk.full_end)
            tmem_copy_wait({bars.copy, 1U - buf});
        tmem_mma_wait({tmem_smem(&tile.scores_ready[st]), ph});
        pair_stage_kv<true, PartialPage>(tile, tile.raw[buf ^ static_cast<Word>(np)], req, grp,
                                         {nxt, chunk.full_end, chunk.end});
        pair_publish<1, tmem_producers, flash_queries>(bars.mma);
        if (np && nxt + P < chunk.full_end)
            pair_prefetch<flash_queries>(tile.raw[buf], req, maps, nxt + P, grp, bars.copy);
    }
}
template <bool PartialPage>
__launch_bounds__(pair_threads, 1) __attribute__((cluster_dims(2, 1, 1)))
__global__ void tmem_pair_attention(Attention req, const __grid_constant__ PairMaps maps) {
    extern __shared__ PairTile shared_pair[];
    auto& tile = shared_pair[0];
    using Cluster = cooperative_groups::cluster_group;
    const int rank = static_cast<int>(Cluster::block_rank());
    const int row = static_cast<int>(blockIdx.x) * flash_rows;
    const int head = static_cast<int>(blockIdx.y) * ordered_heads;
    const PairHead grp{head / ratio, rank};
    const int end = req.position + row + ((2 - rank) * flash_rows);
    const int fend = PartialPage ? end - (end % P) : end;
    const int warp = static_cast<int>(threadIdx.x / 32U);
    const bool prod = threadIdx.x >= flash_queries && threadIdx.x < tmem_threads;
    const Word copy = tmem_smem(&tile.copy_ready);
    tmem_initialize<true>(tile, warp, {copy, tmem_smem(&tile.scores_ready[0])});
    if (threadIdx.x < tmem_threads)
        tmem_stage_query(tile, req, {row, head});
    __syncthreads();
    pair_prefetch(tile.raw[0], req, maps, 0, grp, copy);
    if (prod) {
        tmem_copy_wait({copy, 0});
        pair_stage_kv<true, PartialPage>(tile, tile.raw[0], req, grp, {0, fend, end});
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    Cluster::sync();
    if (P < fend)
        pair_prefetch(tile.raw[1], req, maps, P, grp, copy);
    if (rank == 0 && threadIdx.x == tmem_threads)
        pair_issue_mmas(tile, end);
    if (warp < flash_queries / 32)
        staged_softmax<false>(tile, req, {row, head}, end, static_cast<Word>(warp));
    if (prod)
        pair_produce<PartialPage>(tile, req, maps, grp, {0, fend, end},
                                  {copy, tmem_smem(&tile.key_ready)});
    Cluster::sync();
    if (warp == 0)
        tmem_dealloc<true>(tile.tmem);
    pair_repair(tile, req, row, head);
}
__launch_bounds__(tmem_threads, 1) __global__ void batched_ragged_tmem_attention(
    const __grid_constant__ TmemAttentionBatch batch) {
    alignas(1024) extern __shared__ unsigned char batched_flash_shared[];
    const int t = static_cast<int>(blockIdx.x);
    const int i = batch.tiles.locate(t);
    tmem_flash_tile(*reinterpret_cast<TmemFlashTile*>(batched_flash_shared),
                    batch.tiles.requests[i], batch.key_maps[i], batch.value_maps[i],
                    batch.tiles.rows[i], batch.tiles.row(t, i, flash_rows));
}
std::optional<cudaError_t> ragged_device(cudaDeviceProp& prop) {
    int dev = 0;
    if (const auto s = cudaGetDevice(&dev); s != cudaSuccess)
        return s;
    if (const auto s = cudaGetDeviceProperties(&prop, dev); s != cudaSuccess)
        return s;
    return prop.major == 10 && prop.minor == 0 && prop.multiProcessorCount == 148
               ? std::optional{cudaPeekAtLastError()}
               : std::nullopt;
}
bool valid_tmem_pointers(const Attention& req, Mxfp8PageTable pages, int need) {
    const auto& c = req.cache;
    return pages.page_count >= need && c.page_count >= need && (pages.device_pages != nullptr) &&
           (c.key_payload != nullptr) && (c.value_payload != nullptr) &&
           (c.key_scales != nullptr) && (c.value_scales != nullptr) && (req.queries != nullptr) &&
           (req.output != nullptr);
}
}
namespace gqa_prefill::tmem {
std::optional<cudaError_t> prepare_flash_kernel(const void* kernel, std::size_t dyn,
                                                const cudaDeviceProp& prop, bool automatic) {
    cudaFuncAttributes attr{};
    auto s = cudaFuncGetAttributes(&attr, kernel);
    if (s != cudaSuccess)
        return flash_setup_error(s, automatic && paired_kernel_unavailable(s));
    if (prop.sharedMemPerBlockOptin < dyn + attr.sharedSizeBytes)
        return std::nullopt;
    s = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(dyn));
    return s == cudaSuccess ? cudaSuccess
                            : flash_setup_error(s, automatic && (s == cudaErrorInvalidValue ||
                                                                 paired_kernel_unavailable(s)));
}
std::optional<cudaError_t> validate_paired_request(const Attention& req, Mxfp8PageTable pages,
                                                   int rows) {
    if (!valid_tmem_pointers(req, pages, (req.position + rows + P - 1) / P))
        return cudaErrorInvalidValue;
    const auto& c = req.cache;
    const auto al = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16U == 0U; };
    if (c.page_count > INT_MAX / P || !al(c.key_payload) || !al(c.value_payload) ||
        !al(c.key_scales) || !al(c.value_scales))
        return std::nullopt;
    return cudaSuccess;
}
cudaLaunchConfig_t paired_config(std::size_t shared, int head_pairs, cudaStream_t stream) {
    return {
        dim3(flash_chunk / flash_rows, head_pairs), dim3(pair_threads), shared, stream, nullptr, 0,
    };
}
std::optional<cudaError_t> prepare_paired_kernel(const void* kernel,
                                                 const cudaLaunchConfig_t& cfg) {
    int dev = 0;
    if (const auto s = cudaGetDevice(&dev); s != cudaSuccess)
        return s;
    cudaDeviceProp prop{};
    if (const auto s = cudaGetDeviceProperties(&prop, dev); s != cudaSuccess)
        return s;
    if (prop.major != 10 || prop.minor != 0 || prop.clusterLaunch == 0)
        return std::nullopt;
    cudaFuncAttributes attr{};
    if (const auto s = cudaFuncGetAttributes(&attr, kernel); s != cudaSuccess)
        return flash_setup_error(s, paired_kernel_unavailable(s));
    if (prop.sharedMemPerBlockOptin < cfg.dynamicSmemBytes + attr.sharedSizeBytes ||
        attr.maxThreadsPerBlock < static_cast<int>(cfg.blockDim.x) ||
        attr.requiredClusterWidth != 2 || attr.requiredClusterHeight != 1 ||
        attr.requiredClusterDepth != 1)
        return std::nullopt;
    if (const auto s = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(cfg.dynamicSmemBytes));
        s != cudaSuccess)
        return flash_setup_error(s, paired_kernel_unavailable(s) || s == cudaErrorInvalidValue);
    int clusters = 0;
    if (const auto s = cudaOccupancyMaxActiveClusters(&clusters, kernel, &cfg); s != cudaSuccess)
        return flash_setup_error(
            s, paired_kernel_unavailable(s) || s == cudaErrorInvalidClusterSize ||
                   s == cudaErrorInvalidConfiguration || s == cudaErrorInvalidValue);
    return clusters > 0 ? std::optional{cudaSuccess} : std::nullopt;
}
}
std::optional<cudaError_t> launch_tmem_prefill(Mxfp8KvCache cache, Mxfp8PageTable pages, int pos,
                                               const Bf16* queries, Bf16* output, cudaStream_t st,
                                               int rows) {
    constexpr auto dyn = sizeof(TmemFlashTile);
    if (pos < 0 || rows < 1 || rows > flash_chunk || pos > INT_MAX - rows)
        return cudaErrorInvalidValue;
    const int vis = pos + rows;
    const Attention req{cache, pages.device_pages, pos, queries, output};
    if (!valid_tmem_pointers(req, pages, (vis / P) + static_cast<int>(vis % P != 0)))
        return cudaErrorInvalidValue;
    if (cache.page_count > max_phys_pages ||
        reinterpret_cast<std::uintptr_t>(cache.key_payload) % alignof(uint4) != 0U ||
        reinterpret_cast<std::uintptr_t>(cache.value_payload) % alignof(uint4) != 0U)
        return std::nullopt;
    cudaDeviceProp prop{};
    if (const auto s = ragged_device(prop); !s || *s != cudaSuccess)
        return s;
    const bool tune = vis <= max_multirow_visible_tokens;
    const bool bf = tune && raw_pipeline_before_flash(cache, rows, vis);
    const bool one_w = (rows + pipeline_rows - 1) / pipeline_rows * gqa_head_pairs(cache) <=
                       prop.multiProcessorCount;
    bool pipe =
        tune && (bf || rows == pipeline_query_rows ||
                 (rows > pipeline_query_rows && one_w && default_ragged_prefill(cache, pos, rows)));
    const auto* const stock = reinterpret_cast<const void*>(tmem_flash_attention);
    auto ready = prepare_flash_kernel(
        pipe ? reinterpret_cast<const void*>(tmem_pipeline_attention) : stock, dyn, prop, true);
    if (pipe && !ready) {
        if (bf)
            return std::nullopt;
        pipe = false;
        ready = prepare_flash_kernel(stock, dyn, prop, true);
    }
    if (!ready || *ready != cudaSuccess)
        return ready;
    CUtensorMap kmap{};
    CUtensorMap vmap{};
    if (const auto enc = encode_flash_maps(cache, kmap, vmap, true); !enc || *enc != cudaSuccess)
        return enc;
    if (pipe) {
        tmem_pipeline_attention<<<dim3((rows + pipeline_rows - 1) / pipeline_rows,
                                       gqa_head_pairs(cache)),
                                  pipeline_threads, sizeof(TmemPipelineTile), st>>>(req, kmap, vmap,
                                                                                    rows);
        return consume_prefill_submission(cudaGetLastError());
    }
    tmem_flash_attention<<<dim3((rows + flash_rows - 1) / flash_rows, gqa_head_pairs(cache)),
                           tmem_threads, dyn, st>>>(req, kmap, vmap, rows);
    return cudaGetLastError();
}
std::optional<cudaError_t> decoder::try_pair_raw_paged_prefill(const PagedPrefillSequence* seqs,
                                                               cudaStream_t st) {
    if (seqs[0].pages.device_pages == seqs[1].pages.device_pages)
        return std::nullopt;
    for (int l = 0; l < 2; ++l) {
        const auto& s = seqs[l];
        if (s.cache.kv_heads != gqa_rank_geometry.kv_heads ||
            s.position < max_multirow_visible_tokens || s.cache.page_count > max_phys_pages ||
            !valid_paged_prefill_sequence(s, 4 * flash_rows, decoder::staged_serial_max_tokens))
            return std::nullopt;
    }
    const int qt = (std::max(seqs[0].rows, seqs[1].rows) + flash_rows - 1) / flash_rows;
    const int hp = gqa_head_pairs(seqs[0].cache);
    cudaDeviceProp prop{};
    if (const auto s = ragged_device(prop); !s || *s != cudaSuccess)
        return s;
    if (2 * qt * hp > prop.multiProcessorCount)
        return std::nullopt;
    constexpr auto sh = sizeof(TmemFlashTile);
    if (const auto s = prepare_flash_kernel(
            reinterpret_cast<const void*>(tmem_flash_attention_pair), sh, prop, true);
        !s || *s != cudaSuccess)
        return s;
    RawPrefillPair reqs{};
    for (int l = 0; l < 2; ++l) {
        const auto& s = seqs[l];
        reqs.lanes[l] = {s.cache, s.pages.device_pages, s.position, s.queries, s.output};
        reqs.rows[l] = s.rows;
        if (const auto e = encode_flash_maps(s.cache, reqs.keys[l], reqs.values[l], true);
            !e || *e != cudaSuccess)
            return e;
    }
    tmem_flash_attention_pair<<<dim3(qt, hp, 2), tmem_threads, sh, st>>>(reqs);
    return cudaGetLastError();
}
std::optional<cudaError_t> launch_paired_tmem_prefill(Mxfp8KvCache cache, Mxfp8PageTable pages,
                                                      int pos, const Bf16* queries, Bf16* output,
                                                      cudaStream_t st) {
    if (pos < 0 || pos > INT_MAX - flash_chunk - P)
        return std::nullopt;
    const Attention req{cache, pages.device_pages, pos, queries, output};
    if (const auto s = validate_paired_request(req, pages); !s || *s != cudaSuccess)
        return s;
    const auto kernel = (pos % P != 0) ? tmem_pair_attention<true> : tmem_pair_attention<false>;
    const auto cfg = paired_config(sizeof(PairTile), gqa_head_pairs(cache), st);
    if (const auto s = prepare_paired_kernel(reinterpret_cast<const void*>(kernel), cfg);
        !s || *s != cudaSuccess)
        return s;
    PairMaps maps{};
    if (const auto enc = encode_pair_maps(cache, maps); !enc || *enc != cudaSuccess)
        return enc;
    kernel<<<cfg.gridDim, cfg.blockDim, cfg.dynamicSmemBytes, st>>>(req, maps);
    return cudaGetLastError();
}
std::optional<cudaError_t> decoder::launch_batched_ragged_tmem(const PagedPrefillSequence* seqs,
                                                               int count, cudaStream_t st) {
    cudaDeviceProp prop{};
    if (const auto s = ragged_device(prop); !s || *s != cudaSuccess)
        return s;
    constexpr auto dyn = sizeof(TmemFlashTile);
    if (const auto p = prepare_flash_kernel(
            reinterpret_cast<const void*>(batched_ragged_tmem_attention), dyn, prop, true);
        !p || *p != cudaSuccess)
        return p;
    TmemAttentionBatch batch{};
    batch.tiles.count = count;
    const auto& c0 = seqs[0].cache;
    int tiles = 0;
    for (int i = 0; i < count; ++i) {
        const auto& s = seqs[i];
        if (s.cache.kv_heads != c0.kv_heads || s.cache.page_count > max_phys_pages)
            return std::nullopt;
        if (const auto enc =
                encode_flash_maps(s.cache, batch.key_maps[i], batch.value_maps[i], true);
            !enc || *enc != cudaSuccess)
            return enc;
        batch.tiles.requests[i] = {s.cache, s.pages.device_pages, s.position, s.queries, s.output};
        batch.tiles.rows[i] = s.rows;
        tiles += (s.rows + flash_rows - 1) / flash_rows;
        batch.tiles.tile_end[i] = tiles;
    }
    batched_ragged_tmem_attention<<<dim3(tiles, gqa_head_pairs(c0)), tmem_threads, dyn, st>>>(
        batch);
    return cudaGetLastError();
}
}
