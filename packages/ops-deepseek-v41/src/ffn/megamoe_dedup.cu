#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <cuda_bf16.h>
namespace sglang::ops_deepseek_v41 {
namespace {
using namespace sglang::deepseek_v41;
using RankArena = SglangOpsDeepSeekRankArenaV1;
using PeerTable = SglangOpsDeepSeekPeerTableV1;
using SlotMeta = SglangOpsDeepSeekSlotMetaV1;
using BarrierSpec = SglangOpsDeepSeekBarrierSpecV1;
using DispatchConfig = SglangOpsDeepSeekDispatchConfigV1;
using ScatterConfig = SglangOpsDeepSeekScatterConfigV1;
using CombineConfig = SglangOpsDeepSeekCombineConfigV1;
constexpr int max_local_experts = 384;
constexpr int scale_width = 32;
constexpr int scale_rows = 128;
constexpr int scale_tile_cols = 4;
constexpr unsigned dispatch_threads = 1024;
constexpr unsigned gather_v8_blocks = 1184;
constexpr unsigned gather_v8_threads = 160;
constexpr unsigned scatter_dedup_blocks = 592;
constexpr unsigned scatter_dedup_threads = 320;
constexpr int max_dedup_top_k = 6;
constexpr int tok_cache_cap = 4;
struct UniqueTok {
    uint16_t src_rank;
    uint16_t src_row;
    uint8_t count;
    uint8_t src_k[max_dedup_top_k];
    uint8_t pad;
    uint32_t slots[max_dedup_top_k];
};
static_assert(sizeof(UniqueTok) == SGLANG_OPS_DEEPSEEK_UNIQUE_TOK_BYTES);
static_assert(alignof(UniqueTok) == 4);
struct ExpertMap {
    int base_expert, local_experts, owner;
    unsigned mask, shift;
    bool strided;
};
struct ScanOut {
    uint32_t* offsets;
    uint32_t* sf_offs;
    uint32_t* cursors;
};
struct MultiPlanScratch {
    uint32_t* offsets;
    uint32_t* cursors;
    int32_t* rank_n;
};
struct TokPack {
    uint32_t w0;
    uint32_t w1;
    uint32_t w2;
};
struct TokCache {
    TokPack items[tok_cache_cap];
    int count;
    bool overflow;
};
struct TokHits {
    uint16_t le[max_dedup_top_k];
    uint8_t k[max_dedup_top_k];
    int cnt;
};
__device__ size_t scale_offset(size_t r, size_t c, size_t cols) {
    const size_t tile = ((r / scale_rows) * (cols / scale_tile_cols)) + (c / scale_tile_cols);
    return (tile * 512) + ((r % 32) * 16) + (((r % scale_rows) / 32) * 4) + (c % 4);
}
__device__ uint64_t load_acquire_sys(const uint64_t* ptr) {
    uint64_t val = 0;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}
__device__ __forceinline__ uint4 ld_global_nc_256b(const uint4* ptr) {
    uint4 v{};
    asm volatile("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}
__device__ __forceinline__ void ld_global_nc_256b_v8(const uint4* ptr, uint4& a, uint4& b) {
    asm volatile("ld.global.nc.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z),
                   "=r"(b.w)
                 : "l"(ptr));
}
__device__ __forceinline__ void st_global_v8(uint4* ptr, uint4 a, uint4 b) {
    asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :
                 : "l"(ptr), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z),
                   "r"(b.w)
                 : "memory");
}
__device__ __forceinline__ uint32_t ld_global_nc_u32(const uint32_t* ptr) {
    uint32_t v = 0;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}
__device__ __forceinline__ void st_global_wt_v4(uint4* ptr, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}
__device__ __forceinline__ void st_global_wt_v8(uint4* ptr, uint4 a, uint4 b) {
    asm volatile("st.global.wt.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :
                 : "l"(ptr), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z),
                   "r"(b.w)
                 : "memory");
}
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
template <typename Kernel, typename... Args>
cudaError_t launch_pdl(Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}
__device__ __forceinline__ void run_p2p_barrier(const PeerTable& peers, int self,
                                                uint64_t* local_epoch, int32_t* local_rows,
                                                const int32_t* req_rows, int32_t static_rows,
                                                uint64_t& ep) {
    const int peer = static_cast<int>(threadIdx.x);
    if (peer == 0) {
        ep = ++(*local_epoch);
        if (static_rows >= 0)
            *local_rows = static_rows;
        else if (req_rows != nullptr)
            *local_rows = *req_rows;
        __threadfence_system();
    }
    __syncthreads();
    if (peer < peers.ep_ranks) {
        asm volatile("st.release.sys.global.u64 [%0], %1;"
                     :
                     : "l"(peers.barrier_flags[peer] + self), "l"(ep)
                     : "memory");
        while (load_acquire_sys(peers.barrier_flags[self] + peer) < ep) {
        }
    }
}
__device__ __forceinline__ ExpertMap make_expert_map(const DispatchConfig& cfg, int ep_ranks) {
    const int ep = cfg.base_expert < 0 ? -cfg.base_expert : ep_ranks;
    unsigned sh = 1U;
    if (ep == 8)
        sh = 3U;
    else if (ep == 4)
        sh = 2U;
    return {0, cfg.local_experts, cfg.self, static_cast<unsigned>(ep - 1), sh, true};
}
__device__ __forceinline__ int map_local_expert(int ex, ExpertMap m) {
    if (ex < 0)
        return -1;
    const auto ux = static_cast<unsigned>(ex);
    if ((ux & m.mask) != static_cast<unsigned>(m.owner))
        return -1;
    const int le = static_cast<int>(ux >> m.shift);
    return le < m.local_experts ? le : -1;
}
__device__ __forceinline__ MultiPlanScratch plan_scratch(const RankArena& arena) {
    auto* p = reinterpret_cast<uint32_t*>(arena.grouped_act_fp8);
    return {p, p + 512, reinterpret_cast<int32_t*>(p + 1024)};
}
__device__ void scan_experts(int tid, const DispatchConfig& cfg, const uint32_t* counts,
                             ScanOut out, const RankArena& arena) {
    const int local_experts = cfg.local_experts;
    const int routed_inter = cfg.routed_inter;
    __shared__ uint32_t warp_tok[12];
    __shared__ uint32_t warp_sf[12];
    const uint32_t c = tid < local_experts ? counts[tid] : 0U;
    const uint32_t s = (c + scale_rows - 1) / scale_rows;
    uint32_t t_inc = c;
    uint32_t s_inc = s;
    if (tid < max_local_experts) {
        const int lane = tid % 32;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const uint32_t tn = __shfl_up_sync(0xffffffffU, t_inc, d);
            const uint32_t sn = __shfl_up_sync(0xffffffffU, s_inc, d);
            if (lane >= d)
                t_inc += tn, s_inc += sn;
        }
        if (lane == 31)
            warp_tok[tid / 32] = t_inc, warp_sf[tid / 32] = s_inc;
    }
    __syncthreads();
    if (tid < local_experts) {
        const int warp = tid / 32;
        uint32_t t_pre = 0;
        uint32_t s_pre = 0;
        for (int w = 0; w < warp; ++w)
            t_pre += warp_tok[w], s_pre += warp_sf[w];
        const uint32_t tok = t_pre + t_inc - c;
        const uint32_t sf = s_pre + s_inc - s;
        out.offsets[tid] = tok;
        out.sf_offs[tid] = sf;
        out.cursors[tid] = tok;
        arena.tokens_per_expert[tid] = static_cast<int32_t>(c);
        arena.expert_sf_off[tid] = sf;
        arena.ptr_b_l1[tid] = arena.grouped_x_fp8 + (static_cast<size_t>(tok) * hidden_width);
        arena.ptr_sfb_l1[tid] = arena.grouped_x_sf + (static_cast<size_t>(sf) * scale_rows *
                                                      (hidden_width / scale_width));
        arena.ptr_d_l1[tid] = static_cast<__nv_bfloat16*>(arena.grouped_l1_out) +
                              (static_cast<size_t>(tok) * 2 * routed_inter);
        arena.ptr_b_l2[tid] = arena.grouped_act_fp8 + (static_cast<size_t>(tok) * routed_inter);
        arena.ptr_sfb_l2[tid] = arena.grouped_act_sf + (static_cast<size_t>(sf) * scale_rows *
                                                        (routed_inter / scale_width));
        arena.ptr_d_l2[tid] = static_cast<__nv_bfloat16*>(arena.grouped_l2_out) +
                              (static_cast<size_t>(tok) * hidden_width);
        if (tid == local_experts - 1) {
            const uint32_t tot = tok + c;
            const uint32_t tot_sf = sf + s;
            out.offsets[local_experts] = tot;
            out.sf_offs[local_experts] = tot_sf;
            arena.expert_sf_off[local_experts] = tot_sf;
            *arena.total_assigned = tot;
        }
    }
}
__device__ __forceinline__ TokPack pack_tok_hits(int row, const TokHits& h) {
    const uint32_t w0 = (static_cast<uint32_t>(row) & 0xffffU) |
                        ((static_cast<uint32_t>(h.le[0]) & 0x1ffU) << 16U) |
                        ((static_cast<uint32_t>(h.cnt) & 0x7U) << 25U) |
                        ((static_cast<uint32_t>(h.k[0]) & 0x7U) << 28U);
    const uint32_t w1 = (static_cast<uint32_t>(h.le[1]) & 0x1ffU) |
                        ((static_cast<uint32_t>(h.le[2]) & 0x1ffU) << 9U) |
                        ((static_cast<uint32_t>(h.le[3]) & 0x1ffU) << 18U) |
                        ((static_cast<uint32_t>(h.k[1]) & 0x7U) << 27U);
    const uint32_t w2 = (static_cast<uint32_t>(h.le[4]) & 0x1ffU) |
                        ((static_cast<uint32_t>(h.le[5]) & 0x1ffU) << 9U) |
                        ((static_cast<uint32_t>(h.k[2]) & 0x7U) << 18U) |
                        ((static_cast<uint32_t>(h.k[3]) & 0x7U) << 21U) |
                        ((static_cast<uint32_t>(h.k[4]) & 0x7U) << 24U) |
                        ((static_cast<uint32_t>(h.k[5]) & 0x7U) << 27U);
    return {w0, w1, w2};
}
__device__ __forceinline__ int unpack_tok_hits(TokPack p, TokHits& h) {
    h.cnt = static_cast<int>((p.w0 >> 25U) & 0x7U);
    h.le[0] = static_cast<uint16_t>((p.w0 >> 16U) & 0x1ffU);
    h.k[0] = static_cast<uint8_t>((p.w0 >> 28U) & 0x7U);
    h.le[1] = static_cast<uint16_t>(p.w1 & 0x1ffU);
    h.k[1] = static_cast<uint8_t>((p.w1 >> 27U) & 0x7U);
    h.le[2] = static_cast<uint16_t>((p.w1 >> 9U) & 0x1ffU);
    h.k[2] = static_cast<uint8_t>((p.w2 >> 18U) & 0x7U);
    h.le[3] = static_cast<uint16_t>((p.w1 >> 18U) & 0x1ffU);
    h.k[3] = static_cast<uint8_t>((p.w2 >> 21U) & 0x7U);
    h.le[4] = static_cast<uint16_t>(p.w2 & 0x1ffU);
    h.k[4] = static_cast<uint8_t>((p.w2 >> 24U) & 0x7U);
    h.le[5] = static_cast<uint16_t>((p.w2 >> 9U) & 0x1ffU);
    h.k[5] = static_cast<uint8_t>((p.w2 >> 27U) & 0x7U);
    return static_cast<int>(p.w0 & 0xffffU);
}
__device__ __forceinline__ TokHits collect_row_hits(const int32_t* ids, int row, int top_k,
                                                    ExpertMap em) {
    TokHits h{};
    const int32_t* rptr = ids + (static_cast<size_t>(row) * static_cast<size_t>(top_k));
    for (int k = 0; k < top_k; ++k) {
        if (const int le = map_local_expert(__ldg(rptr + k), em); le >= 0) {
            h.le[h.cnt] = static_cast<uint16_t>(le);
            h.k[h.cnt] = static_cast<uint8_t>(k);
            ++h.cnt;
        }
    }
    return h;
}
__device__ __forceinline__ void emit_unique_tok(int pr, int row, const TokHits& h, ScanOut out,
                                                uint32_t* u_cursor, SlotMeta* meta,
                                                UniqueTok* utoks) {
    UniqueTok u{};
    u.src_rank = static_cast<uint16_t>(pr);
    u.src_row = static_cast<uint16_t>(row);
    u.count = static_cast<uint8_t>(h.cnt);
    for (int j = 0; j < h.cnt; ++j) {
        const uint32_t e = h.le[j];
        const uint32_t slot = atomicAdd(&out.cursors[e], 1U);
        u.src_k[j] = h.k[j];
        u.slots[j] = slot;
        meta[slot] = {
            static_cast<uint16_t>(pr), static_cast<uint16_t>(row), static_cast<uint16_t>(h.k[j]),
            static_cast<uint16_t>(e),  slot - out.offsets[e],      out.sf_offs[e],
        };
    }
    utoks[atomicAdd(u_cursor, 1U)] = u;
}
struct RowSlice {
    const int32_t* ids;
    int pr;
    int beg;
    int end;
    int stride;
    int top_k;
};
struct CountOut {
    uint32_t* counts;
    uint32_t* u_cnt;
};
__device__ void count_rows_cache(RowSlice sl, ExpertMap em, CountOut out, TokCache& cache) {
    cache.count = 0;
    cache.overflow = false;
    for (int row = sl.beg; row < sl.end; row += sl.stride) {
        const TokHits h = collect_row_hits(sl.ids, row, sl.top_k, em);
        if (h.cnt == 0)
            continue;
        for (int j = 0; j < h.cnt; ++j)
            atomicAdd(&out.counts[h.le[j]], 1U);
        if (out.u_cnt != nullptr)
            atomicAdd(out.u_cnt, 1U);
        if (cache.count < tok_cache_cap && row < 65536 && em.local_experts <= 512)
            cache.items[cache.count++] = pack_tok_hits(row, h);
        else
            cache.overflow = true;
    }
}
__device__ void assign_rows_cache(RowSlice sl, ExpertMap em, const TokCache& cache, ScanOut out,
                                  uint32_t* u_cursor, SlotMeta* meta, UniqueTok* utoks) {
    if (!cache.overflow) {
        for (int i = 0; i < cache.count; ++i) {
            TokHits h{};
            const int row = unpack_tok_hits(cache.items[i], h);
            emit_unique_tok(sl.pr, row, h, out, u_cursor, meta, utoks);
        }
        return;
    }
    for (int row = sl.beg; row < sl.end; row += sl.stride) {
        const TokHits h = collect_row_hits(sl.ids, row, sl.top_k, em);
        if (h.cnt != 0)
            emit_unique_tok(sl.pr, row, h, out, u_cursor, meta, utoks);
    }
}
__global__ void barrier_plan_routed_dispatch_dedup(PeerTable peers, RankArena arena,
                                                   BarrierSpec bar, DispatchConfig cfg) {
    __shared__ uint64_t ep;
    __shared__ uint32_t counts[max_local_experts];
    __shared__ uint32_t offsets[max_local_experts + 1];
    __shared__ uint32_t sf_offs[max_local_experts + 1];
    __shared__ uint32_t cursors[max_local_experts];
    __shared__ int rank_rows[dep_ranks];
    __shared__ uint32_t u_cursor;
    const int tid = static_cast<int>(threadIdx.x);
    const ExpertMap em = make_expert_map(cfg, peers.ep_ranks);
    run_p2p_barrier(peers, cfg.self, arena.local_epoch, arena.staged_rows,
                    bar.publish_req_rows != 0 ? arena.req_rows : nullptr, bar.static_rows, ep);
    if (tid < cfg.local_experts)
        counts[tid] = 0U;
    if (tid == 0)
        u_cursor = 0U;
    __syncthreads();
    const int ep_ranks = peers.ep_ranks;
    if (tid < ep_ranks)
        rank_rows[tid] = *peers.staged_rows[tid];
    __syncthreads();
    const int stride = static_cast<int>(blockDim.x) / ep_ranks;
    const int pr = ((tid / stride) + cfg.self) % ep_ranks;
    const int ltid = tid % stride;
    const RowSlice sl{peers.topk_idx[pr], pr, ltid, rank_rows[pr], stride, cfg.top_k};
    TokCache cache{};
    count_rows_cache(sl, em, {counts, nullptr}, cache);
    __syncthreads();
    const ScanOut out{offsets, sf_offs, cursors};
    scan_experts(tid, cfg, counts, out, arena);
    __syncthreads();
    assign_rows_cache(sl, em, cache, out, &u_cursor, arena.slot_meta,
                      static_cast<UniqueTok*>(arena.unique_toks));
    __syncthreads();
    if (tid == 0)
        *arena.total_unique = u_cursor;
    __syncthreads();
    pdl_trigger();
}
__global__ void barrier_zero_multi_dedup(PeerTable peers, RankArena arena, BarrierSpec bar,
                                         DispatchConfig cfg) {
    __shared__ uint64_t ep;
    const int tid = static_cast<int>(threadIdx.x);
    run_p2p_barrier(peers, cfg.self, arena.local_epoch, arena.staged_rows,
                    bar.publish_req_rows != 0 ? arena.req_rows : nullptr, bar.static_rows, ep);
    if (tid < cfg.local_experts)
        arena.tokens_per_expert[tid] = 0;
    if (tid == 0)
        *arena.total_unique = 0U;
    const auto sc = plan_scratch(arena);
    if (tid < peers.ep_ranks)
        sc.rank_n[tid] = (*peers.staged_rows[tid]) * cfg.top_k;
    __syncthreads();
    pdl_trigger();
}
__global__ void count_routed_multi_dedup(PeerTable peers, RankArena arena, DispatchConfig cfg) {
    pdl_wait();
    __shared__ uint32_t s_cnt[max_local_experts];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    for (int e = tid; e < cfg.local_experts; e += bdim)
        s_cnt[e] = 0U;
    __syncthreads();
    const ExpertMap em = make_expert_map(cfg, peers.ep_ranks);
    const auto sc = plan_scratch(arena);
    const int ep_ranks = peers.ep_ranks;
    const int nblks = static_cast<int>(gridDim.x) / ep_ranks;
    const int pr = (static_cast<int>(blockIdx.x) + cfg.self) % ep_ranks;
    const int lblk = static_cast<int>(blockIdx.x) / ep_ranks;
    const int n = sc.rank_n[pr];
    const int n4 = n / 4;
    const int chunk4 = (n4 + nblks - 1) / nblks;
    const int beg4 = min(n4, lblk * chunk4);
    const int end4 = min(n4, beg4 + chunk4);
    const int32_t* ids = peers.topk_idx[pr];
    const auto* v4 = reinterpret_cast<const int4*>(ids);
    for (int i = beg4 + tid; i < end4; i += bdim) {
        const int4 v = v4[i];
        if (const int le = map_local_expert(v.x, em); le >= 0)
            atomicAdd(&s_cnt[le], 1U);
        if (const int le = map_local_expert(v.y, em); le >= 0)
            atomicAdd(&s_cnt[le], 1U);
        if (const int le = map_local_expert(v.z, em); le >= 0)
            atomicAdd(&s_cnt[le], 1U);
        if (const int le = map_local_expert(v.w, em); le >= 0)
            atomicAdd(&s_cnt[le], 1U);
    }
    if (lblk == nblks - 1)
        for (int i = (n4 * 4) + tid; i < n; i += bdim)
            if (const int le = map_local_expert(ids[i], em); le >= 0)
                atomicAdd(&s_cnt[le], 1U);
    __syncthreads();
    for (int e = tid; e < cfg.local_experts; e += bdim)
        if (s_cnt[e] != 0U)
            atomicAdd(reinterpret_cast<uint32_t*>(&arena.tokens_per_expert[e]), s_cnt[e]);
    __syncthreads();
    pdl_trigger();
}
__global__ void scan_routed_multi_dedup(RankArena arena, DispatchConfig cfg) {
    pdl_wait();
    __shared__ uint32_t counts[max_local_experts];
    __shared__ uint32_t sf_offs[max_local_experts + 1];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < cfg.local_experts)
        counts[tid] = static_cast<uint32_t>(arena.tokens_per_expert[tid]);
    __syncthreads();
    const auto sc = plan_scratch(arena);
    scan_experts(tid, cfg, counts, {sc.offsets, sf_offs, sc.cursors}, arena);
    __syncthreads();
    pdl_trigger();
}
__global__ void assign_routed_multi_dedup(PeerTable peers, RankArena arena, DispatchConfig cfg) {
    pdl_wait();
    __shared__ uint32_t s_cnt[max_local_experts];
    __shared__ uint32_t s_base[max_local_experts];
    __shared__ uint32_t s_off[max_local_experts];
    __shared__ uint32_t s_sf[max_local_experts];
    __shared__ uint32_t s_u_cnt;
    __shared__ uint32_t s_u_base;
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const auto sc = plan_scratch(arena);
    for (int e = tid; e < cfg.local_experts; e += bdim)
        s_cnt[e] = 0U, s_off[e] = sc.offsets[e], s_sf[e] = arena.expert_sf_off[e];
    if (tid == 0)
        s_u_cnt = 0U;
    __syncthreads();
    const ExpertMap em = make_expert_map(cfg, peers.ep_ranks);
    const int ep_ranks = peers.ep_ranks;
    const int nblks = static_cast<int>(gridDim.x) / ep_ranks;
    const int pr = (static_cast<int>(blockIdx.x) + cfg.self) % ep_ranks;
    const int lblk = static_cast<int>(blockIdx.x) / ep_ranks;
    const int rows = sc.rank_n[pr] / cfg.top_k;
    const int chunk = (rows + nblks - 1) / nblks;
    const int beg = min(rows, lblk * chunk);
    const int end = min(rows, beg + chunk);
    const RowSlice sl{peers.topk_idx[pr], pr, beg + tid, end, bdim, cfg.top_k};
    TokCache cache{};
    count_rows_cache(sl, em, {s_cnt, &s_u_cnt}, cache);
    __syncthreads();
    for (int e = tid; e < cfg.local_experts; e += bdim)
        if (s_cnt[e] != 0U)
            s_base[e] = atomicAdd(&sc.cursors[e], s_cnt[e]);
    if (tid == 0 && s_u_cnt != 0U)
        s_u_base = atomicAdd(arena.total_unique, s_u_cnt);
    __syncthreads();
    const ScanOut out{s_off, s_sf, s_base};
    assign_rows_cache(sl, em, cache, out, &s_u_base, arena.slot_meta,
                      static_cast<UniqueTok*>(arena.unique_toks));
    __syncthreads();
    pdl_trigger();
}
__global__ void gather_dispatched_tokens_dedup(PeerTable peers, RankArena arena) {
    pdl_wait();
    const uint32_t total_u = *arena.total_unique;
    const auto* utoks = static_cast<const UniqueTok*>(arena.unique_toks);
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int vec_cols = hidden_width / 16;
    constexpr int s_cols_l1 = hidden_width / scale_width;
    constexpr int s_vec_l1 = s_cols_l1 / 4;
    const int off = tid * 2;
    for (uint32_t uidx = blockIdx.x; uidx < total_u; uidx += gridDim.x) {
        const UniqueTok u = utoks[uidx];
        const auto* src_v = reinterpret_cast<const uint4*>(peers.x_fp8[u.src_rank]) +
                            (static_cast<size_t>(u.src_row) * vec_cols);
        uint4 a{};
        uint4 b{};
        if ((reinterpret_cast<uintptr_t>(src_v) & 31U) == 0U) {
            ld_global_nc_256b_v8(src_v + off, a, b);
        } else {
            a = ld_global_nc_256b(src_v + off);
            b = ld_global_nc_256b(src_v + off + 1);
        }
        uint32_t sv = 0U;
        if (tid < s_vec_l1) {
            const auto* src_s4 = reinterpret_cast<const uint32_t*>(
                peers.x_sf[u.src_rank] + (static_cast<size_t>(u.src_row) * s_cols_l1));
            sv = ld_global_nc_u32(src_s4 + tid);
        }
        for (uint8_t j = 0; j < u.count; ++j) {
            const uint32_t slot = u.slots[j];
            auto* dst_v = reinterpret_cast<uint4*>(arena.grouped_x_fp8) +
                          (static_cast<size_t>(slot) * vec_cols);
            if ((reinterpret_cast<uintptr_t>(dst_v) & 31U) == 0U) {
                st_global_v8(dst_v + off, a, b);
            } else {
                dst_v[off] = a;
                dst_v[off + 1] = b;
            }
            if (tid < s_vec_l1) {
                const SlotMeta m = arena.slot_meta[slot];
                uint8_t* dst_s = arena.grouped_x_sf +
                                 (static_cast<size_t>(m.sf_blk_off) * scale_rows * s_cols_l1);
                *reinterpret_cast<uint32_t*>(
                    dst_s + scale_offset(m.local_row, static_cast<size_t>(tid) * 4, s_cols_l1)) =
                    sv;
            }
        }
    }
    __syncthreads();
    pdl_trigger();
}
__global__ __launch_bounds__(scatter_dedup_threads,
                             4) void scatter_routed_p2p_dedup(PeerTable peers, RankArena arena,
                                                              ScatterConfig cfg) {
    pdl_wait();
    const uint32_t total_u = *arena.total_unique;
    const auto* utoks = static_cast<const UniqueTok*>(arena.unique_toks);
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int vec_cols = (hidden_width * sizeof(__nv_bfloat16)) / 16;
    const int off = tid * 2;
    for (uint32_t uidx = blockIdx.x; uidx < total_u; uidx += gridDim.x) {
        const UniqueTok* u = utoks + uidx;
        const uint8_t count = u->count;
        const uint16_t src_rank = u->src_rank;
        const uint16_t src_row = u->src_row;
        const float* w_row = peers.topk_w[src_rank] +
                             (static_cast<size_t>(src_row) * static_cast<size_t>(cfg.top_k));
        float acc[16]{};
        for (uint8_t j = 0; j < count; ++j) {
            const auto* src = reinterpret_cast<const uint4*>(arena.grouped_l2_out) +
                              (static_cast<size_t>(u->slots[j]) * vec_cols);
            const float w = __ldg(w_row + u->src_k[j]);
            uint4 a{};
            uint4 b{};
            if ((reinterpret_cast<uintptr_t>(src) & 31U) == 0U) {
                ld_global_nc_256b_v8(src + off, a, b);
            } else {
                a = ld_global_nc_256b(src + off);
                b = ld_global_nc_256b(src + off + 1);
            }
            const uint32_t words[8]{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (size_t i = 0; i < 8; ++i) {
                acc[i * 2] = fmaf(w, __uint_as_float(words[i] << 16U), acc[i * 2]);
                acc[(i * 2) + 1] =
                    fmaf(w, __uint_as_float(words[i] & 0xffff0000U), acc[(i * 2) + 1]);
            }
        }
        uint32_t packed[8];
#pragma unroll
        for (size_t i = 0; i < 8; ++i) {
            const __nv_bfloat162 p = __floats2bfloat162_rn(acc[i * 2], acc[(i * 2) + 1]);
            packed[i] = *reinterpret_cast<const uint32_t*>(&p);
        }
        const uint4 out_a = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        const uint4 out_b = make_uint4(packed[4], packed[5], packed[6], packed[7]);
        const size_t dst_row =
            (static_cast<size_t>(src_row) * static_cast<size_t>(cfg.dedup_ep_ranks)) +
            static_cast<size_t>(cfg.self);
        auto* dst = reinterpret_cast<uint4*>(peers.combine_buf[src_rank]) + (dst_row * vec_cols);
        if ((reinterpret_cast<uintptr_t>(dst) & 31U) == 0U) {
            st_global_wt_v8(dst + off, out_a, out_b);
        } else {
            st_global_wt_v4(dst + off, out_a);
            st_global_wt_v4(dst + off + 1, out_b);
        }
    }
}
__global__ void combine_reduce_dedup(RankArena arena, uint4* out, CombineConfig cfg) {
    constexpr size_t vec_cols = hidden_width / 8;
    const size_t row = blockIdx.x;
    const size_t vcol = threadIdx.x;
    if (vcol >= vec_cols)
        return;
    pdl_wait();
    const size_t dst_idx = ((static_cast<size_t>(cfg.out_offset) + row) * vec_cols) + vcol;
    if (cfg.dynamic_rows != 0 && row >= static_cast<size_t>(*arena.req_rows)) {
        out[dst_idx] = make_uint4(0U, 0U, 0U, 0U);
        return;
    }
    const uint4 sv = reinterpret_cast<const uint4*>(arena.shared_l2_out)[(row * vec_cols) + vcol];
    float acc[8]{
        __uint_as_float(sv.x << 16U), __uint_as_float(sv.x & 0xffff0000U),
        __uint_as_float(sv.y << 16U), __uint_as_float(sv.y & 0xffff0000U),
        __uint_as_float(sv.z << 16U), __uint_as_float(sv.z & 0xffff0000U),
        __uint_as_float(sv.w << 16U), __uint_as_float(sv.w & 0xffff0000U),
    };
    const auto ep_mask = static_cast<unsigned>(cfg.dedup_ep_ranks - 1);
    const size_t route_base = row * static_cast<size_t>(cfg.top_k);
    uint32_t peer_mask = 0U;
    for (int k = 0; k < cfg.top_k; ++k) {
        const int ex = arena.peer_topk_idx[route_base + k];
        if (ex >= cfg.expert_begin && ex < cfg.expert_end)
            peer_mask |= 1U << (static_cast<unsigned>(ex) & ep_mask);
    }
    const auto* comb = reinterpret_cast<const uint4*>(arena.peer_combine_buf);
    const size_t comb_base = row * static_cast<size_t>(cfg.dedup_ep_ranks);
    while (peer_mask != 0U) {
        const auto p = static_cast<uint32_t>(__ffs(static_cast<int>(peer_mask)) - 1);
        peer_mask &= peer_mask - 1U;
        const uint4 cv = comb[((comb_base + p) * vec_cols) + vcol];
        const uint32_t words[4]{cv.x, cv.y, cv.z, cv.w};
#pragma unroll
        for (size_t i = 0; i < 4; ++i) {
            acc[i * 2] += __uint_as_float(words[i] << 16U);
            acc[(i * 2) + 1] += __uint_as_float(words[i] & 0xffff0000U);
        }
    }
    uint32_t packed[4];
#pragma unroll
    for (size_t i = 0; i < 4; ++i) {
        const __nv_bfloat162 p = __floats2bfloat162_rn(acc[i * 2], acc[(i * 2) + 1]);
        packed[i] = *reinterpret_cast<const uint32_t*>(&p);
    }
    out[dst_idx] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
}
}
cudaError_t launch_barrier_plan_gather_dedup(const PeerTable* peers, const RankArena* arena,
                                             BarrierSpec bar, DispatchConfig cfg,
                                             int32_t small_batch, cudaStream_t stream) {
    if (cfg.top_k <= 0 || cfg.top_k > max_dedup_top_k || arena->unique_toks == nullptr ||
        arena->total_unique == nullptr)
        return cudaErrorInvalidValue;
    if (small_batch == 0) {
        barrier_zero_multi_dedup<<<1, 512, 0, stream>>>(*peers, *arena, bar, cfg);
        if (const auto e = cudaGetLastError(); e != cudaSuccess)
            return e;
        if (const auto e = launch_pdl(count_routed_multi_dedup, dim3(128), dim3(256), stream,
                                      *peers, *arena, cfg);
            e != cudaSuccess)
            return e;
        if (const auto e =
                launch_pdl(scan_routed_multi_dedup, dim3(1), dim3(512), stream, *arena, cfg);
            e != cudaSuccess)
            return e;
        if (const auto e = launch_pdl(assign_routed_multi_dedup, dim3(128), dim3(256), stream,
                                      *peers, *arena, cfg);
            e != cudaSuccess)
            return e;
        return launch_pdl(gather_dispatched_tokens_dedup, dim3(gather_v8_blocks),
                          dim3(gather_v8_threads), stream, *peers, *arena);
    }
    barrier_plan_routed_dispatch_dedup<<<1, dispatch_threads, 0, stream>>>(*peers, *arena, bar,
                                                                           cfg);
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    return launch_pdl(gather_dispatched_tokens_dedup, dim3(gather_v8_blocks),
                      dim3(gather_v8_threads), stream, *peers, *arena);
}
cudaError_t launch_scatter_routed_dedup(const PeerTable* peers, const RankArena* arena,
                                        ScatterConfig cfg, cudaStream_t stream) {
    const int ep = cfg.dedup_ep_ranks;
    if ((ep != 2 && ep != 4 && ep != 8) || ep != peers->ep_ranks || cfg.self < 0 ||
        cfg.self >= ep || cfg.top_k <= 0 || cfg.top_k > max_dedup_top_k ||
        arena->unique_toks == nullptr || arena->total_unique == nullptr)
        return cudaErrorInvalidValue;
    for (int r = 0; r < ep; ++r)
        if (peers->topk_w[r] == nullptr)
            return cudaErrorInvalidValue;
    return launch_pdl(scatter_routed_p2p_dedup, dim3(scatter_dedup_blocks),
                      dim3(scatter_dedup_threads), stream, *peers, *arena, cfg);
}
cudaError_t launch_combine_reduce_dedup(const RankArena* arena, void* out, int32_t rows,
                                        CombineConfig cfg, cudaStream_t stream) {
    const int ep = cfg.dedup_ep_ranks;
    if (rows < 0 || (ep != 2 && ep != 4 && ep != 8) || cfg.top_k <= 0 ||
        cfg.top_k > max_dedup_top_k || cfg.expert_begin < 0 || cfg.expert_end <= cfg.expert_begin)
        return cudaErrorInvalidValue;
    if (rows == 0)
        return cudaSuccess;
    constexpr unsigned threads = hidden_width / 8;
    return launch_pdl(combine_reduce_dedup, dim3(static_cast<unsigned>(rows)), dim3(threads),
                      stream, *arena, static_cast<uint4*>(out), cfg);
}
}
