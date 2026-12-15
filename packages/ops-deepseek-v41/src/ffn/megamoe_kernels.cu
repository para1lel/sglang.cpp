#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
namespace sglang::ops_deepseek_v41 {
namespace {
using namespace sglang::deepseek_v41;
using RankArena = SglangOpsDeepSeekRankArenaV1;
using PeerTable = SglangOpsDeepSeekPeerTableV1;
using SlotMeta = SglangOpsDeepSeekSlotMetaV1;
using StageSlice = SglangOpsDeepSeekStageSliceV1;
using BarrierSpec = SglangOpsDeepSeekBarrierSpecV1;
using DispatchConfig = SglangOpsDeepSeekDispatchConfigV1;
using CombineConfig = SglangOpsDeepSeekCombineConfigV1;
constexpr int kProjUp = 1;
constexpr int kProjDown = 2;
constexpr int max_local_experts = 384;
constexpr int scale_width = 32;
constexpr int scale_rows = 128;
constexpr int scale_tile_cols = 4;
constexpr unsigned dispatch_threads = 1024;
constexpr float swiglu_limit = 10.0F;
constexpr unsigned persistent_blocks = 592;
constexpr unsigned gather_v8_blocks = 1184;
constexpr unsigned gather_v8_threads = 160;
struct RequantDest {
    uint8_t* fp8;
    uint8_t* sf;
    size_t row;
};
__host__ __device__ constexpr size_t padded_rows(size_t rows) noexcept {
    return ((rows + scale_rows - 1) / scale_rows) * scale_rows;
}
__device__ size_t scale_offset(size_t r, size_t c, size_t cols) {
    const size_t tile = ((r / scale_rows) * (cols / scale_tile_cols)) + (c / scale_tile_cols);
    return (tile * 512) + ((r % 32) * 16) + (((r % scale_rows) / 32) * 4) + (c % 4);
}
__device__ unsigned compute_ue8m0_exp(float amax) {
    const unsigned raw =
        ((__float_as_uint(fmaxf(amax, 1.0e-4F) * (1.0F / 448.0F)) + 0x007fffffU) & 0x7f800000U) >>
        23U;
    return min(254U, max(1U, raw));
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
__device__ __forceinline__ float swiglu_val(float2 p) {
    const float g = fminf(p.x, swiglu_limit);
    const float u = fminf(fmaxf(p.y, -swiglu_limit), swiglu_limit);
    return (g / (1.0F + __expf(-g))) * u;
}
__global__ void pack_projection(const uint8_t* in_v, const uint8_t* in_s, uint8_t* out_v,
                                uint8_t* out_s, int32_t proj, bool shared, int32_t inter) {
    const int src_row = static_cast<int>(blockIdx.x);
    const bool down = proj == kProjDown;
    const int cols = down ? inter : hidden_width;
    const int row = down ? src_row : (src_row + (proj == kProjUp ? inter : 0));
    const int bytes = shared ? cols : cols / 2;
    for (int c = static_cast<int>(threadIdx.x); c < bytes; c += static_cast<int>(blockDim.x))
        out_v[(static_cast<size_t>(row) * bytes) + c] =
            in_v[(static_cast<size_t>(src_row) * bytes) + c];
    const int s_cols = cols / scale_width;
    const int s_row = shared ? src_row / scale_width : src_row;
    for (int c = static_cast<int>(threadIdx.x); c < s_cols; c += static_cast<int>(blockDim.x))
        out_s[scale_offset(row, c, s_cols)] = in_s[(static_cast<size_t>(s_row) * s_cols) + c];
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
__global__ void stage_quantize_tokens(const uint4* input, const int32_t* ids, const float* weights,
                                      RankArena arena, StageSlice slice) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const size_t s_cols = hidden_width / scale_width;
    const size_t blk = idx / 4;
    const size_t row = blk / s_cols;
    if (row >= padded_rows(slice.rows))
        return;
    pdl_wait();
    const int actual = slice.dynamic_rows != 0 ? *arena.req_rows : slice.rows;
    const size_t col_blk = blk % s_cols;
    if (row >= static_cast<size_t>(actual)) {
        if ((idx & 3U) == 0)
            arena.shared_x_sf[scale_offset(row, col_blk, s_cols)] = 0;
        return;
    }
    const size_t src_idx = (static_cast<size_t>(slice.start) * (hidden_width / 8)) + idx;
    const uint4 v = input[src_idx];
    const float a0 = __uint_as_float(v.x << 16U);
    const float a1 = __uint_as_float(v.x & 0xffff0000U);
    const float a2 = __uint_as_float(v.y << 16U);
    const float a3 = __uint_as_float(v.y & 0xffff0000U);
    const float a4 = __uint_as_float(v.z << 16U);
    const float a5 = __uint_as_float(v.z & 0xffff0000U);
    const float a6 = __uint_as_float(v.w << 16U);
    const float a7 = __uint_as_float(v.w & 0xffff0000U);
    float m = fmaxf(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                    fmaxf(fmaxf(fabsf(a4), fabsf(a5)), fmaxf(fabsf(a6), fabsf(a7))));
    const unsigned mask = 0xfU << (threadIdx.x & 28U);
    m = fmaxf(m, __shfl_xor_sync(mask, m, 2));
    m = fmaxf(m, __shfl_xor_sync(mask, m, 1));
    const unsigned exp = compute_ue8m0_exp(m);
    const float inv = __uint_as_float((254U - exp) << 23U);
    const uint32_t lo = __nv_cvt_float2_to_fp8x2({a0 * inv, a1 * inv}, __NV_SATFINITE, __NV_E4M3) |
                        (static_cast<unsigned>(__nv_cvt_float2_to_fp8x2({a2 * inv, a3 * inv},
                                                                        __NV_SATFINITE, __NV_E4M3))
                         << 16U);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2({a4 * inv, a5 * inv}, __NV_SATFINITE, __NV_E4M3) |
                        (static_cast<unsigned>(__nv_cvt_float2_to_fp8x2({a6 * inv, a7 * inv},
                                                                        __NV_SATFINITE, __NV_E4M3))
                         << 16U);
    reinterpret_cast<uint2*>(arena.peer_x_fp8)[idx] = make_uint2(lo, hi);
    if ((idx & 3U) == 0) {
        const auto s = static_cast<uint8_t>(exp);
        arena.peer_x_sf[(row * s_cols) + col_blk] = s;
        arena.shared_x_sf[scale_offset(row, col_blk, s_cols)] = s;
    }
    if (slice.copy_routes != 0) {
        const size_t total_routes = static_cast<size_t>(actual) * slice.top_k;
        if (idx < total_routes) {
            const size_t src_slot = (static_cast<size_t>(slice.start) * slice.top_k) + idx;
            arena.peer_topk_idx[idx] = ids[src_slot];
            arena.peer_topk_w[idx] = weights[src_slot];
        }
    }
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
__global__ void p2p_barrier_kernel(PeerTable peers, int self, uint64_t* local_epoch,
                                   int32_t* local_rows, const int32_t* req_rows,
                                   int32_t static_rows) {
    __shared__ uint64_t ep;
    run_p2p_barrier(peers, self, local_epoch, local_rows, req_rows, static_rows, ep);
}
struct ExpertMap {
    int base_expert, local_experts, owner;
    unsigned mask, shift;
    bool strided;
};
__device__ __forceinline__ ExpertMap make_expert_map(const DispatchConfig& cfg, int ep_ranks) {
    int ep = 1;
    if (cfg.base_expert < 0)
        ep = -cfg.base_expert;
    else if (cfg.local_only == 0)
        ep = ep_ranks;
    if (ep > 1) {
        unsigned sh = 1U;
        if (ep == 8)
            sh = 3U;
        else if (ep == 4)
            sh = 2U;
        return {0, cfg.local_experts, cfg.self, static_cast<unsigned>(ep - 1), sh, true};
    }
    return {cfg.base_expert, cfg.local_experts, 0, 0U, 0U, false};
}
__device__ __forceinline__ int map_local_expert(int ex, ExpertMap m) {
    if (!m.strided)
        return (ex >= m.base_expert && ex < m.base_expert + m.local_experts) ? (ex - m.base_expert)
                                                                             : -1;
    if (ex < 0)
        return -1;
    const auto ux = static_cast<unsigned>(ex);
    if ((ux & m.mask) != static_cast<unsigned>(m.owner))
        return -1;
    const int le = static_cast<int>(ux >> m.shift);
    return le < m.local_experts ? le : -1;
}
__device__ void count_route(int ex, ExpertMap em, uint32_t* counts) {
    if (const int le = map_local_expert(ex, em); le >= 0)
        atomicAdd(&counts[le], 1U);
}
struct RouteSlot {
    int ex, rank, idx;
};
struct ScanOut {
    uint32_t* offsets;
    uint32_t* sf_offs;
    uint32_t* cursors;
};
struct RankRange {
    int rank, ltid, stride, n, base_off;
    bool use_cache;
};
struct RowSlot {
    uint16_t row;
    uint16_t k;
};
struct DivModArgs {
    uint32_t idx;
    int top_k;
};
__device__ __forceinline__ RowSlot fast_divmod_k(DivModArgs a) {
    if (a.top_k == 6) {
        const uint32_t q = __umulhi(a.idx, 0xAAAAAAABU) >> 2U;
        return {static_cast<uint16_t>(q), static_cast<uint16_t>(a.idx - (q * 6U))};
    }
    if (a.top_k == 3) {
        const uint32_t q = __umulhi(a.idx, 0xAAAAAAABU) >> 1U;
        return {static_cast<uint16_t>(q), static_cast<uint16_t>(a.idx - (q * 3U))};
    }
    const auto tk = static_cast<uint32_t>(a.top_k);
    return {static_cast<uint16_t>(a.idx / tk), static_cast<uint16_t>(a.idx % tk)};
}
__device__ void assign_route(RouteSlot s, ExpertMap em, int top_k, ScanOut out, SlotMeta* meta) {
    if (const int le = map_local_expert(s.ex, em); le >= 0) {
        const auto e = static_cast<uint32_t>(le);
        const uint32_t slot = atomicAdd(&out.cursors[e], 1U);
        const RowSlot rs = fast_divmod_k({static_cast<uint32_t>(s.idx), top_k});
        meta[slot] = {
            static_cast<uint16_t>(s.rank), rs.row,         rs.k, static_cast<uint16_t>(e),
            slot - out.offsets[e],         out.sf_offs[e],
        };
    }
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
constexpr int dispatch_reg_cap = 24;
struct RegHits {
    uint32_t items[dispatch_reg_cap];
    int count;
    bool overflow;
};
struct RouteHit {
    int ex;
    int idx;
};
__device__ __forceinline__ void record_hit(RouteHit h, ExpertMap em, uint32_t* counts,
                                           RegHits& hits) {
    if (const int le = map_local_expert(h.ex, em); le >= 0) {
        atomicAdd(&counts[le], 1U);
        if (hits.count < dispatch_reg_cap && h.idx >= 0 && h.idx < (1 << 20))
            hits.items[hits.count++] =
                (static_cast<uint32_t>(le) << 20U) | static_cast<uint32_t>(h.idx);
        else
            hits.overflow = true;
    }
}
__device__ void count_rank_routes_reg(const PeerTable& peers, RankRange rr, ExpertMap em,
                                      uint32_t* counts, RegHits& hits) {
    hits.count = 0;
    hits.overflow = false;
    const int32_t* ids = peers.topk_idx[rr.rank];
    const int n4 = rr.n / 4;
    const auto* v4 = reinterpret_cast<const int4*>(ids);
    for (int i = rr.ltid; i < n4; i += rr.stride) {
        const int4 v = __ldg(v4 + i);
        const int b = i * 4;
        record_hit({v.x, b}, em, counts, hits);
        record_hit({v.y, b + 1}, em, counts, hits);
        record_hit({v.z, b + 2}, em, counts, hits);
        record_hit({v.w, b + 3}, em, counts, hits);
    }
    for (int i = (n4 * 4) + rr.ltid; i < rr.n; i += rr.stride)
        record_hit({ids[i], i}, em, counts, hits);
}
__device__ void assign_rank_routes_reg(const PeerTable& peers, RankRange rr, ExpertMap em,
                                       int top_k, const RegHits& hits, ScanOut out,
                                       SlotMeta* meta) {
    if (!hits.overflow) {
        for (int h = 0; h < hits.count; ++h) {
            const uint32_t pk = hits.items[h];
            const uint32_t e = pk >> 20U;
            const uint32_t slot = atomicAdd(&out.cursors[e], 1U);
            const RowSlot rs = fast_divmod_k({pk & 0xfffffU, top_k});
            meta[slot] = {
                static_cast<uint16_t>(rr.rank), rs.row,         rs.k, static_cast<uint16_t>(e),
                slot - out.offsets[e],          out.sf_offs[e],
            };
        }
        return;
    }
    const int32_t* ids = peers.topk_idx[rr.rank];
    const int n4 = rr.n / 4;
    const auto* v4 = reinterpret_cast<const int4*>(ids);
    for (int i = rr.ltid; i < n4; i += rr.stride) {
        const int4 v = __ldg(v4 + i);
        const int b = i * 4;
        assign_route({v.x, rr.rank, b}, em, top_k, out, meta);
        assign_route({v.y, rr.rank, b + 1}, em, top_k, out, meta);
        assign_route({v.z, rr.rank, b + 2}, em, top_k, out, meta);
        assign_route({v.w, rr.rank, b + 3}, em, top_k, out, meta);
    }
    for (int i = (n4 * 4) + rr.ltid; i < rr.n; i += rr.stride)
        assign_route({ids[i], rr.rank, i}, em, top_k, out, meta);
}
__global__ void barrier_plan_routed_dispatch(PeerTable peers, RankArena arena, BarrierSpec bar,
                                             DispatchConfig cfg) {
    __shared__ uint64_t ep;
    __shared__ uint32_t counts[max_local_experts];
    __shared__ uint32_t offsets[max_local_experts + 1];
    __shared__ uint32_t sf_offs[max_local_experts + 1];
    __shared__ uint32_t cursors[max_local_experts];
    __shared__ int rank_n[dep_ranks];
    const int tid = static_cast<int>(threadIdx.x);
    const ExpertMap em = make_expert_map(cfg, peers.ep_ranks);
    if (cfg.local_only == 0)
        run_p2p_barrier(peers, cfg.self, arena.local_epoch, arena.staged_rows,
                        bar.publish_req_rows != 0 ? arena.req_rows : nullptr, bar.static_rows, ep);
    if (tid < cfg.local_experts)
        counts[tid] = 0;
    __syncthreads();
    const ScanOut out{offsets, sf_offs, cursors};
    RegHits hits{};
    if (cfg.local_only != 0) {
        if (tid == 0) {
            const int rows = bar.static_rows >= 0 ? bar.static_rows : *arena.req_rows;
            rank_n[0] = rows * cfg.top_k;
        }
        __syncthreads();
        const RankRange rr{cfg.self, tid, static_cast<int>(blockDim.x), rank_n[0], 0, false};
        count_rank_routes_reg(peers, rr, em, counts, hits);
        __syncthreads();
        scan_experts(tid, cfg, counts, out, arena);
        __syncthreads();
        assign_rank_routes_reg(peers, rr, em, cfg.top_k, hits, out, arena.slot_meta);
        __syncthreads();
        pdl_trigger();
        return;
    }
    const int ep_ranks = peers.ep_ranks;
    if (ep_ranks <= 0 || ep_ranks > dep_ranks)
        return;
    if (tid < ep_ranks)
        rank_n[tid] = (*peers.staged_rows[tid]) * cfg.top_k;
    __syncthreads();
    const int stride = static_cast<int>(blockDim.x) / ep_ranks;
    const int pr = tid / stride;
    const int ltid = tid % stride;
    const RankRange rr{pr, ltid, stride, rank_n[pr], 0, false};
    count_rank_routes_reg(peers, rr, em, counts, hits);
    __syncthreads();
    scan_experts(tid, cfg, counts, out, arena);
    __syncthreads();
    assign_rank_routes_reg(peers, rr, em, cfg.top_k, hits, out, arena.slot_meta);
    __syncthreads();
    pdl_trigger();
}
struct MultiPlanScratch {
    uint32_t* offsets;
    uint32_t* cursors;
    int32_t* rank_n;
};
__device__ __forceinline__ MultiPlanScratch plan_scratch(const RankArena& arena) {
    auto* p = reinterpret_cast<uint32_t*>(arena.grouped_act_fp8);
    return {p, p + 512, reinterpret_cast<int32_t*>(p + 1024)};
}
struct MultiSlice {
    int pr, n, n4, beg4, end4;
    bool is_last;
};
__device__ __forceinline__ MultiSlice make_multi_slice(const DispatchConfig& cfg, int ep_ranks,
                                                       const int32_t* rank_n) {
    const int nblks =
        cfg.local_only != 0 ? static_cast<int>(gridDim.x) : static_cast<int>(gridDim.x) / ep_ranks;
    const int pr = cfg.local_only != 0 ? cfg.self : static_cast<int>(blockIdx.x) / nblks;
    const int lblk =
        cfg.local_only != 0 ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.x) % nblks;
    const int n = cfg.local_only != 0 ? rank_n[0] : rank_n[pr];
    const int n4 = n / 4;
    const int chunk4 = (n4 + nblks - 1) / nblks;
    const int beg4 = min(n4, lblk * chunk4);
    const int end4 = min(n4, beg4 + chunk4);
    return {pr, n, n4, beg4, end4, lblk == nblks - 1};
}
__global__ void barrier_zero_multi(PeerTable peers, RankArena arena, BarrierSpec bar,
                                   DispatchConfig cfg) {
    __shared__ uint64_t ep;
    const int tid = static_cast<int>(threadIdx.x);
    if (cfg.local_only == 0)
        run_p2p_barrier(peers, cfg.self, arena.local_epoch, arena.staged_rows,
                        bar.publish_req_rows != 0 ? arena.req_rows : nullptr, bar.static_rows, ep);
    if (tid < cfg.local_experts)
        arena.tokens_per_expert[tid] = 0;
    const auto sc = plan_scratch(arena);
    if (cfg.local_only != 0) {
        if (tid == 0) {
            const int rows = bar.static_rows >= 0 ? bar.static_rows : *arena.req_rows;
            sc.rank_n[0] = rows * cfg.top_k;
        }
    } else if (tid < peers.ep_ranks) {
        sc.rank_n[tid] = (*peers.staged_rows[tid]) * cfg.top_k;
    }
    __syncthreads();
    pdl_trigger();
}
__global__ void count_routed_multi(PeerTable peers, RankArena arena, DispatchConfig cfg) {
    pdl_wait();
    __shared__ uint32_t s_cnt[max_local_experts];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    for (int e = tid; e < cfg.local_experts; e += bdim)
        s_cnt[e] = 0U;
    __syncthreads();
    const ExpertMap em = make_expert_map(cfg, peers.ep_ranks);
    const auto sc = plan_scratch(arena);
    const auto sl = make_multi_slice(cfg, peers.ep_ranks, sc.rank_n);
    const int32_t* ids = peers.topk_idx[sl.pr];
    const auto* v4 = reinterpret_cast<const int4*>(ids);
    for (int i = sl.beg4 + tid; i < sl.end4; i += bdim) {
        const int4 v = v4[i];
        count_route(v.x, em, s_cnt);
        count_route(v.y, em, s_cnt);
        count_route(v.z, em, s_cnt);
        count_route(v.w, em, s_cnt);
    }
    if (sl.is_last)
        for (int i = (sl.n4 * 4) + tid; i < sl.n; i += bdim)
            count_route(ids[i], em, s_cnt);
    __syncthreads();
    for (int e = tid; e < cfg.local_experts; e += bdim)
        if (s_cnt[e] != 0U)
            atomicAdd(reinterpret_cast<uint32_t*>(&arena.tokens_per_expert[e]), s_cnt[e]);
    __syncthreads();
    pdl_trigger();
}
__global__ void scan_routed_multi(RankArena arena, DispatchConfig cfg) {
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
__global__ void assign_routed_multi(PeerTable peers, RankArena arena, DispatchConfig cfg) {
    pdl_wait();
    __shared__ uint32_t s_cnt[max_local_experts];
    __shared__ uint32_t s_base[max_local_experts];
    __shared__ uint32_t s_off[max_local_experts];
    __shared__ uint32_t s_sf[max_local_experts];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const auto sc = plan_scratch(arena);
    for (int e = tid; e < cfg.local_experts; e += bdim)
        s_cnt[e] = 0U, s_off[e] = sc.offsets[e], s_sf[e] = arena.expert_sf_off[e];
    __syncthreads();
    const ExpertMap em = make_expert_map(cfg, peers.ep_ranks);
    const auto sl = make_multi_slice(cfg, peers.ep_ranks, sc.rank_n);
    const int32_t* ids = peers.topk_idx[sl.pr];
    const auto* v4 = reinterpret_cast<const int4*>(ids);
    for (int i = sl.beg4 + tid; i < sl.end4; i += bdim) {
        const int4 v = v4[i];
        count_route(v.x, em, s_cnt);
        count_route(v.y, em, s_cnt);
        count_route(v.z, em, s_cnt);
        count_route(v.w, em, s_cnt);
    }
    if (sl.is_last)
        for (int i = (sl.n4 * 4) + tid; i < sl.n; i += bdim)
            count_route(ids[i], em, s_cnt);
    __syncthreads();
    for (int e = tid; e < cfg.local_experts; e += bdim)
        if (s_cnt[e] != 0U)
            s_base[e] = atomicAdd(&sc.cursors[e], s_cnt[e]);
    __syncthreads();
    const ScanOut out{s_off, s_sf, s_base};
    for (int i = sl.beg4 + tid; i < sl.end4; i += bdim) {
        const int4 v = v4[i];
        const int b = i * 4;
        assign_route({v.x, sl.pr, b}, em, cfg.top_k, out, arena.slot_meta);
        assign_route({v.y, sl.pr, b + 1}, em, cfg.top_k, out, arena.slot_meta);
        assign_route({v.z, sl.pr, b + 2}, em, cfg.top_k, out, arena.slot_meta);
        assign_route({v.w, sl.pr, b + 3}, em, cfg.top_k, out, arena.slot_meta);
    }
    if (sl.is_last)
        for (int i = (sl.n4 * 4) + tid; i < sl.n; i += bdim)
            assign_route({ids[i], sl.pr, i}, em, cfg.top_k, out, arena.slot_meta);
    __syncthreads();
    pdl_trigger();
}
__global__ void gather_dispatched_tokens(PeerTable peers, RankArena arena) {
    pdl_wait();
    const uint32_t total = *arena.total_assigned;
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int vec_cols = hidden_width / 16;
    constexpr int s_cols_l1 = hidden_width / scale_width;
    constexpr int s_vec_l1 = s_cols_l1 / 4;
    for (uint32_t slot = blockIdx.x; slot < total; slot += gridDim.x) {
        const SlotMeta m = arena.slot_meta[slot];
        const auto* src_v = reinterpret_cast<const uint4*>(peers.x_fp8[m.src_rank]) +
                            (static_cast<size_t>(m.src_row) * vec_cols);
        auto* dst_v =
            reinterpret_cast<uint4*>(arena.grouped_x_fp8) + (static_cast<size_t>(slot) * vec_cols);
        const int off = tid * 2;
        if (((reinterpret_cast<uintptr_t>(src_v) | reinterpret_cast<uintptr_t>(dst_v)) & 31U) ==
            0U) {
            uint4 a{};
            uint4 b{};
            ld_global_nc_256b_v8(src_v + off, a, b);
            st_global_v8(dst_v + off, a, b);
        } else {
            dst_v[off] = ld_global_nc_256b(src_v + off);
            dst_v[off + 1] = ld_global_nc_256b(src_v + off + 1);
        }
        if (tid < s_vec_l1) {
            const auto* src_s4 = reinterpret_cast<const uint32_t*>(
                peers.x_sf[m.src_rank] + (static_cast<size_t>(m.src_row) * s_cols_l1));
            uint8_t* dst_s =
                arena.grouped_x_sf + (static_cast<size_t>(m.sf_blk_off) * scale_rows * s_cols_l1);
            *reinterpret_cast<uint32_t*>(
                dst_s + scale_offset(m.local_row, static_cast<size_t>(tid) * 4, s_cols_l1)) =
                ld_global_nc_u32(src_s4 + tid);
        }
    }
    __syncthreads();
    pdl_trigger();
}
__device__ void swiglu_requant_row(const __nv_bfloat16* l1_row, RequantDest dst, int inter) {
    const int s_cols = inter / scale_width;
    const int blk = static_cast<int>(threadIdx.x / 4);
    const int sub = static_cast<int>(threadIdx.x % 4);
    const unsigned mask = 0xfU << (threadIdx.x & 28U);
    const auto* gate_v = reinterpret_cast<const uint4*>(l1_row);
    const auto* up_v = reinterpret_cast<const uint4*>(l1_row + inter);
    auto* out64 = reinterpret_cast<uint2*>(dst.fp8);
    const int vec = (blk * 4) + sub;
    const uint4 gv = gate_v[vec];
    const uint4 uv = up_v[vec];
    const float a0 = swiglu_val({__uint_as_float(gv.x << 16U), __uint_as_float(uv.x << 16U)});
    const float a1 =
        swiglu_val({__uint_as_float(gv.x & 0xffff0000U), __uint_as_float(uv.x & 0xffff0000U)});
    const float a2 = swiglu_val({__uint_as_float(gv.y << 16U), __uint_as_float(uv.y << 16U)});
    const float a3 =
        swiglu_val({__uint_as_float(gv.y & 0xffff0000U), __uint_as_float(uv.y & 0xffff0000U)});
    const float a4 = swiglu_val({__uint_as_float(gv.z << 16U), __uint_as_float(uv.z << 16U)});
    const float a5 =
        swiglu_val({__uint_as_float(gv.z & 0xffff0000U), __uint_as_float(uv.z & 0xffff0000U)});
    const float a6 = swiglu_val({__uint_as_float(gv.w << 16U), __uint_as_float(uv.w << 16U)});
    const float a7 =
        swiglu_val({__uint_as_float(gv.w & 0xffff0000U), __uint_as_float(uv.w & 0xffff0000U)});
    float mx = fmaxf(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                     fmaxf(fmaxf(fabsf(a4), fabsf(a5)), fmaxf(fabsf(a6), fabsf(a7))));
    mx = fmaxf(mx, __shfl_xor_sync(mask, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(mask, mx, 1));
    const unsigned exp = compute_ue8m0_exp(mx);
    const float inv = __uint_as_float((254U - exp) << 23U);
    const uint32_t lo = __nv_cvt_float2_to_fp8x2({a0 * inv, a1 * inv}, __NV_SATFINITE, __NV_E4M3) |
                        (static_cast<unsigned>(__nv_cvt_float2_to_fp8x2({a2 * inv, a3 * inv},
                                                                        __NV_SATFINITE, __NV_E4M3))
                         << 16U);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2({a4 * inv, a5 * inv}, __NV_SATFINITE, __NV_E4M3) |
                        (static_cast<unsigned>(__nv_cvt_float2_to_fp8x2({a6 * inv, a7 * inv},
                                                                        __NV_SATFINITE, __NV_E4M3))
                         << 16U);
    out64[vec] = make_uint2(lo, hi);
    if (sub == 0)
        dst.sf[scale_offset(dst.row, blk, s_cols)] = static_cast<uint8_t>(exp);
}
__global__ void swiglu_requant_routed(RankArena arena, int inter) {
    pdl_wait();
    const uint32_t total = *arena.total_assigned;
    const auto s_cols = static_cast<size_t>(inter / scale_width);
    for (uint32_t slot = blockIdx.x; slot < total; slot += gridDim.x) {
        const SlotMeta m = arena.slot_meta[slot];
        const __nv_bfloat16* l1 = static_cast<const __nv_bfloat16*>(arena.grouped_l1_out) +
                                  (static_cast<size_t>(slot) * 2 * inter);
        uint8_t* fp8 = arena.grouped_act_fp8 + (static_cast<size_t>(slot) * inter);
        uint8_t* sf =
            arena.grouped_act_sf + (static_cast<size_t>(m.sf_blk_off) * scale_rows * s_cols);
        swiglu_requant_row(l1, {fp8, sf, m.local_row}, inter);
    }
    __syncthreads();
    pdl_trigger();
}
struct SharedSwigluArgs {
    int rows, inter;
    bool dynamic_rows;
};
__global__ void swiglu_requant_shared(RankArena arena, SharedSwigluArgs args) {
    const size_t row = blockIdx.x;
    const int s_cols = args.inter / scale_width;
    pdl_wait();
    const int actual = args.dynamic_rows ? *arena.req_rows : args.rows;
    if (row >= static_cast<size_t>(actual)) {
        if (threadIdx.x < static_cast<unsigned>(s_cols))
            arena.shared_act_sf[scale_offset(row, threadIdx.x, s_cols)] = 0;
        pdl_trigger();
        return;
    }
    const __nv_bfloat16* l1 =
        static_cast<const __nv_bfloat16*>(arena.shared_l1_out) + (row * 2 * args.inter);
    uint8_t* fp8 = arena.shared_act_fp8 + (row * args.inter);
    swiglu_requant_row(l1, {fp8, arena.shared_act_sf, row}, args.inter);
    pdl_trigger();
}
__global__ __launch_bounds__(gather_v8_threads, 8) void scatter_routed_p2p(PeerTable peers,
                                                                           RankArena arena,
                                                                           int top_k) {
    pdl_wait();
    const uint32_t total = *arena.total_assigned;
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int vec_cols = (hidden_width * sizeof(__nv_bfloat16)) / 16;
    const int off0 = tid * 2;
    const int off1 = (tid + static_cast<int>(gather_v8_threads)) * 2;
    for (uint32_t slot = blockIdx.x; slot < total; slot += gridDim.x) {
        const SlotMeta m = arena.slot_meta[slot];
        const auto* src = reinterpret_cast<const uint4*>(arena.grouped_l2_out) +
                          (static_cast<size_t>(slot) * vec_cols);
        const size_t dst_row = (static_cast<size_t>(m.src_row) * top_k) + m.src_k;
        auto* dst = reinterpret_cast<uint4*>(peers.combine_buf[m.src_rank]) + (dst_row * vec_cols);
        if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31U) == 0U) {
            uint4 a0{};
            uint4 b0{};
            uint4 a1{};
            uint4 b1{};
            ld_global_nc_256b_v8(src + off0, a0, b0);
            ld_global_nc_256b_v8(src + off1, a1, b1);
            st_global_wt_v8(dst + off0, a0, b0);
            st_global_wt_v8(dst + off1, a1, b1);
        } else {
            st_global_wt_v4(dst + off0, ld_global_nc_256b(src + off0));
            st_global_wt_v4(dst + off0 + 1, ld_global_nc_256b(src + off0 + 1));
            st_global_wt_v4(dst + off1, ld_global_nc_256b(src + off1));
            st_global_wt_v4(dst + off1 + 1, ld_global_nc_256b(src + off1 + 1));
        }
    }
}
__global__ void combine_reduce(RankArena arena, uint4* out, CombineConfig cfg) {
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
    const auto* comb = reinterpret_cast<const uint4*>(arena.peer_combine_buf);
    const size_t route_base = row * cfg.top_k;
    const bool strided = cfg.expert_end < 0;
    const unsigned smask = strided ? static_cast<unsigned>(-cfg.expert_end - 1) : 0U;
    for (int k = 0; k < cfg.top_k; ++k) {
        const int ex = arena.peer_topk_idx[route_base + k];
        const bool own = strided ? (ex >= 0 && (static_cast<unsigned>(ex) & smask) ==
                                                   static_cast<unsigned>(cfg.expert_begin))
                                 : (ex >= cfg.expert_begin && ex < cfg.expert_end);
        if (own) {
            const float w = arena.peer_topk_w[route_base + k];
            const uint4 cv = comb[((route_base + k) * vec_cols) + vcol];
            const uint32_t words[4]{cv.x, cv.y, cv.z, cv.w};
#pragma unroll
            for (size_t i = 0; i < 4; ++i) {
                acc[i * 2] = fmaf(w, __uint_as_float(words[i] << 16U), acc[i * 2]);
                acc[(i * 2) + 1] =
                    fmaf(w, __uint_as_float(words[i] & 0xffff0000U), acc[(i * 2) + 1]);
            }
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
cudaError_t launch_pack_projection(const uint8_t* in_v, const uint8_t* in_s, uint8_t* out_v,
                                   uint8_t* out_s, int32_t proj, int32_t shared, int32_t inter) {
    const bool down = proj == kProjDown;
    pack_projection<<<down ? hidden_width : inter, 128>>>(in_v, in_s, out_v, out_s, proj,
                                                          shared != 0, inter);
    return cudaGetLastError();
}
cudaError_t launch_stage_quantize(const void* input, const int32_t* ids, const float* weights,
                                  const RankArena* arena, StageSlice slice, cudaStream_t stream) {
    if (arena == nullptr)
        return cudaErrorInvalidValue;
    const size_t n = padded_rows(slice.rows) * (hidden_width / 8);
    return launch_pdl(stage_quantize_tokens, dim3(static_cast<unsigned>((n + 255) / 256)),
                      dim3(256), stream, static_cast<const uint4*>(input), ids, weights, *arena,
                      slice);
}
cudaError_t launch_p2p_barrier(const PeerTable* peers, int32_t self, const RankArena* arena,
                               int32_t publish_req_rows, int32_t static_rows, cudaStream_t stream) {
    if (peers == nullptr || arena == nullptr || peers->ep_ranks <= 0 ||
        peers->ep_ranks > dep_ranks || self < 0 || self >= peers->ep_ranks)
        return cudaErrorInvalidValue;
    p2p_barrier_kernel<<<1, static_cast<unsigned>(peers->ep_ranks), 0, stream>>>(
        *peers, self, arena->local_epoch, arena->staged_rows,
        publish_req_rows != 0 ? arena->req_rows : nullptr, static_rows);
    return cudaGetLastError();
}
cudaError_t launch_barrier_plan_gather(const PeerTable* peers, const RankArena* arena,
                                       BarrierSpec bar, DispatchConfig cfg, int32_t small_batch,
                                       cudaStream_t stream) {
    if (peers == nullptr || arena == nullptr)
        return cudaErrorInvalidValue;
    if (cfg.base_expert < 0) {
        const int ep = -cfg.base_expert;
        if ((ep != 2 && ep != 4 && ep != 8) || cfg.self < 0 || cfg.self >= ep)
            return cudaErrorInvalidValue;
    }
    if (cfg.local_only == 0 &&
        ((peers->ep_ranks != 2 && peers->ep_ranks != 4 && peers->ep_ranks != 8) || cfg.self < 0 ||
         cfg.self >= peers->ep_ranks))
        return cudaErrorInvalidValue;
    if (cfg.local_only == 0 && (arena->unique_toks != nullptr || arena->total_unique != nullptr))
        return launch_barrier_plan_gather_dedup(peers, arena, bar, cfg, small_batch, stream);
    if (small_batch == 0) {
        barrier_zero_multi<<<1, 512, 0, stream>>>(*peers, *arena, bar, cfg);
        if (const auto e = cudaGetLastError(); e != cudaSuccess)
            return e;
        if (const auto e =
                launch_pdl(count_routed_multi, dim3(128), dim3(256), stream, *peers, *arena, cfg);
            e != cudaSuccess)
            return e;
        if (const auto e = launch_pdl(scan_routed_multi, dim3(1), dim3(512), stream, *arena, cfg);
            e != cudaSuccess)
            return e;
        if (const auto e =
                launch_pdl(assign_routed_multi, dim3(128), dim3(256), stream, *peers, *arena, cfg);
            e != cudaSuccess)
            return e;
        return launch_pdl(gather_dispatched_tokens, dim3(gather_v8_blocks), dim3(gather_v8_threads),
                          stream, *peers, *arena);
    }
    barrier_plan_routed_dispatch<<<1, dispatch_threads, 0, stream>>>(*peers, *arena, bar, cfg);
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    return launch_pdl(gather_dispatched_tokens, dim3(gather_v8_blocks), dim3(gather_v8_threads),
                      stream, *peers, *arena);
}
cudaError_t launch_swiglu_requant_routed(const RankArena* arena, int32_t inter, cudaStream_t stream,
                                         int32_t small_batch) {
    static_cast<void>(small_batch);
    if (arena == nullptr || inter <= 0 || inter % 32 != 0)
        return cudaErrorInvalidValue;
    return launch_pdl(swiglu_requant_routed, dim3(persistent_blocks),
                      dim3(static_cast<unsigned>(inter / 8)), stream, *arena, inter);
}
cudaError_t launch_swiglu_requant_shared(const RankArena* arena, int32_t rows, int32_t inter,
                                         int32_t dynamic_rows, cudaStream_t stream) {
    if (arena == nullptr || inter <= 0 || inter % 32 != 0)
        return cudaErrorInvalidValue;
    return launch_pdl(swiglu_requant_shared, dim3(static_cast<unsigned>(padded_rows(rows))),
                      dim3(static_cast<unsigned>(inter / 8)), stream, *arena,
                      SharedSwigluArgs{rows, inter, dynamic_rows != 0});
}
cudaError_t launch_scatter_routed(const PeerTable* peers, const RankArena* arena,
                                  SglangOpsDeepSeekScatterConfigV1 cfg, cudaStream_t stream) {
    static_cast<void>(cfg.small_batch);
    if (peers == nullptr || arena == nullptr || cfg.dedup_ep_ranks < 0)
        return cudaErrorInvalidValue;
    if (cfg.dedup_ep_ranks > 0)
        return launch_scatter_routed_dedup(peers, arena, cfg, stream);
    return launch_pdl(scatter_routed_p2p, dim3(gather_v8_blocks), dim3(gather_v8_threads), stream,
                      *peers, *arena, cfg.top_k);
}
cudaError_t launch_combine_reduce(const RankArena* arena, void* out, int32_t rows,
                                  CombineConfig cfg, cudaStream_t stream) {
    if (arena == nullptr || cfg.dedup_ep_ranks < 0)
        return cudaErrorInvalidValue;
    if (cfg.dedup_ep_ranks > 0)
        return launch_combine_reduce_dedup(arena, out, rows, cfg, stream);
    if (cfg.expert_end < 0) {
        const int ep = -cfg.expert_end;
        if ((ep != 2 && ep != 4 && ep != 8) || cfg.expert_begin < 0 || cfg.expert_begin >= ep)
            return cudaErrorInvalidValue;
    }
    constexpr unsigned threads = hidden_width / 8;
    return launch_pdl(combine_reduce, dim3(static_cast<unsigned>(rows)), dim3(threads), stream,
                      *arena, static_cast<uint4*>(out), cfg);
}
}
