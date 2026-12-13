#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <cuda.h>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
namespace sglang::ops_deepseek_v41 {
namespace {
constexpr int kTileM = 128;
constexpr int kTileK = 128;
constexpr int kMaxExperts = 384;
constexpr int kThreads = 192;
constexpr int kSmallNMaxN = 384;
constexpr int kSmallNLargeKMaxN = 64;
constexpr int kSmallNTep2MaxN = 144;
int32_t set_small_n_err(SglangErrorV1* err, const std::string& msg) noexcept {
    if (err != nullptr) {
        const size_t n = std::min(msg.size(), sizeof(err->message) - 1);
        std::memcpy(err->message, msg.data(), n);
        err->message[n] = '\0';
    }
    return -1;
}
struct BarAddr {
    uint32_t addr;
};
struct TmaCoord {
    int k;
    int row;
};
struct TmaBulkDesc {
    void* dst;
    const void* src;
    uint32_t bytes;
};
struct GridDims {
    uint32_t total_tiles;
    int m_tiles;
    int k_tiles;
};
struct TileQuery {
    uint32_t tile_id;
    int m_tiles;
};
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
__device__ __forceinline__ uint32_t sm_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ BarAddr bar_addr(const void* p) {
    return {sm_addr(p)};
}
__device__ __forceinline__ uint64_t op_desc(const void* p) {
    return (uint64_t{2} << 61) | (uint64_t{1} << 46) | (uint64_t{8 * kTileK / 16} << 32) |
           (uint64_t{1} << 16) | (sm_addr(p) >> 4);
}
__device__ __forceinline__ void copy_scales(uint32_t dst, const void* src) {
    const uint64_t d = (uint64_t{1} << 46) | (uint64_t{8} << 32) | (sm_addr(src) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(dst), "l"(d) : "memory");
}
__device__ __forceinline__ void bar_init(BarAddr bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar.addr), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_wait(BarAddr bar, uint32_t phase) {
    asm volatile("{ .reg .pred r;\nW: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 r, "
                 "[%0], %1;\n@!r bra.uni W; }" ::"r"(bar.addr),
                 "r"(phase)
                 : "memory");
}
__device__ __forceinline__ void bar_arrive(BarAddr bar) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar.addr) : "memory");
}
__device__ __forceinline__ void bar_expect_tx(BarAddr bar, uint32_t bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar.addr),
        "r"(bytes)
        : "memory");
}
__device__ __forceinline__ void tma_load_a(const CUtensorMap* map, void* dst, BarAddr bar,
                                           TmaCoord coord) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"(sm_addr(dst)),
                 "l"(map), "r"(coord.k), "r"(coord.row), "r"(bar.addr)
                 : "memory");
}
__device__ __forceinline__ void tma_load_1d(TmaBulkDesc desc, BarAddr bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], %2, [%3];" ::"r"(sm_addr(desc.dst)),
                 "l"(desc.src), "r"(desc.bytes), "r"(bar.addr)
                 : "memory");
}
__device__ __forceinline__ void tcgen05_commit(BarAddr bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(bar.addr)
                 : "memory");
}
struct SmallNArgs {
    const int32_t* tokens_per_expert;
    const uint8_t* weight_scales;
    const uint8_t* const* act_ptrs;
    const uint8_t* const* act_scale_ptrs;
    __nv_bfloat16* const* out_ptrs;
    int m;
    int k;
    int experts;
};
struct WorkTile {
    int expert;
    int m_tile;
    int n_start;
    int n_cnt;
};
template <int TileN, int Stages, int KSub> struct CompactShared {
    uint8_t a[Stages][KSub][kTileM][kTileK];
    uint8_t b[Stages][KSub][TileN][kTileK];
    uint32_t sfa[Stages][KSub][32][4];
    uint32_t sfb[Stages][KSub][32][4];
    uint64_t tma_bar[Stages];
    uint64_t b_bar[Stages];
    uint64_t empty_bar[Stages];
    uint64_t acc_full_bar[2];
    uint64_t acc_empty_bar[2];
    uint32_t tmem_base;
    uint32_t active_experts;
    uint32_t total_en_tiles;
    uint32_t warp_ae[12];
    uint32_t warp_nt[12];
    uint16_t active_e[kMaxExperts];
    uint16_t active_c[kMaxExperts];
    uint16_t active_prefix[kMaxExperts + 1];
};
template <uint32_t Mask, uint32_t Width>
__device__ __forceinline__ uint32_t warp_scan_sum(uint32_t val) {
    const uint32_t lane = threadIdx.x & 31U;
#pragma unroll
    for (uint32_t d = 1U; d < Width; d <<= 1U) {
        const uint32_t up = __shfl_up_sync(Mask, val, d);
        if (lane >= d)
            val += up;
    }
    return val;
}
template <int TileN, typename Sh>
__device__ __forceinline__ void compact_pass_count(Sh& sh, const uint16_t* raw_c, int experts) {
    const uint32_t warp = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
#pragma unroll
    for (uint32_t pass = 0U; pass < 2U; ++pass) {
        const uint32_t chunk = (pass * 6U) + warp;
        const int e = static_cast<int>((chunk * 32U) + lane);
        const uint32_t c = (e < experts) ? raw_c[e] : 0U;
        const uint32_t nt = (c + static_cast<uint32_t>(TileN) - 1U) / static_cast<uint32_t>(TileN);
        const uint32_t mask = __ballot_sync(0xffffffffU, c > 0U ? 1 : 0);
        const uint32_t nt_inc = warp_scan_sum<0xffffffffU, 32U>(nt);
        if (lane == 31U) {
            sh.warp_ae[chunk] = static_cast<uint32_t>(__popc(mask));
            sh.warp_nt[chunk] = nt_inc;
        }
    }
}
template <int TileN, typename Sh>
__device__ __forceinline__ void compact_pass_write(Sh& sh, const uint16_t* raw_c, int experts) {
    const uint32_t warp = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
#pragma unroll
    for (uint32_t pass = 0U; pass < 2U; ++pass) {
        const uint32_t chunk = (pass * 6U) + warp;
        const int e = static_cast<int>((chunk * 32U) + lane);
        const uint32_t c = (e < experts) ? raw_c[e] : 0U;
        const uint32_t nt = (c + static_cast<uint32_t>(TileN) - 1U) / static_cast<uint32_t>(TileN);
        const uint32_t mask = __ballot_sync(0xffffffffU, c > 0U ? 1 : 0);
        const uint32_t nt_inc = warp_scan_sum<0xffffffffU, 32U>(nt);
        if (c > 0U) {
            const uint32_t ae_idx =
                sh.warp_ae[chunk] + static_cast<uint32_t>(__popc(mask & ((1U << lane) - 1U)));
            sh.active_e[ae_idx] = static_cast<uint16_t>(e);
            sh.active_c[ae_idx] = static_cast<uint16_t>(c);
            sh.active_prefix[ae_idx] = static_cast<uint16_t>(sh.warp_nt[chunk] + nt_inc - nt);
        }
    }
}
template <int TileN, typename Sh>
__device__ __forceinline__ void compact_experts(Sh& sh, const int32_t* tpe, int experts) {
    auto* raw_c = reinterpret_cast<uint16_t*>(sh.a);
    for (int e = static_cast<int>(threadIdx.x); e < experts; e += kThreads)
        raw_c[e] = static_cast<uint16_t>(tpe[e]);
    __syncthreads();
    compact_pass_count<TileN>(sh, raw_c, experts);
    __syncthreads();
    const uint32_t warp = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    if (warp == 0U && lane < 12U) {
        const uint32_t ae_v = sh.warp_ae[lane];
        const uint32_t nt_v = sh.warp_nt[lane];
        const uint32_t ae_inc = warp_scan_sum<0xfffU, 16U>(ae_v);
        const uint32_t nt_inc = warp_scan_sum<0xfffU, 16U>(nt_v);
        sh.warp_ae[lane] = ae_inc - ae_v;
        sh.warp_nt[lane] = nt_inc - nt_v;
        if (lane == 11U) {
            sh.active_experts = ae_inc;
            sh.total_en_tiles = nt_inc;
            sh.active_prefix[ae_inc] = static_cast<uint16_t>(nt_inc);
        }
    }
    __syncthreads();
    compact_pass_write<TileN>(sh, raw_c, experts);
    __syncthreads();
}
template <int TileN, typename Sh>
__device__ __forceinline__ WorkTile decode_tile(const Sh& sh, TileQuery q) {
    const uint32_t en_idx = q.tile_id / static_cast<uint32_t>(q.m_tiles);
    const int m_tile = static_cast<int>(q.tile_id - (en_idx * static_cast<uint32_t>(q.m_tiles)));
    int lo = 0;
    int hi = static_cast<int>(sh.active_experts) - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (sh.active_prefix[mid] <= en_idx)
            lo = mid;
        else
            hi = mid - 1;
    }
    const int e = sh.active_e[lo];
    const int c = sh.active_c[lo];
    const int n_start = static_cast<int>(en_idx - sh.active_prefix[lo]) * TileN;
    return {e, m_tile, n_start, min(TileN, c - n_start)};
}
struct LoadBCtx {
    const uint8_t* b_base;
    const uint8_t* sfb_base;
    WorkTile wt;
    int stage;
    int ks;
    int kt;
    int k_stride;
    int k_tiles;
    bool tma_sfb;
};
template <int TileN, int Stages, int KSub>
__device__ __forceinline__ void load_b_subtile(CompactShared<TileN, Stages, KSub>& sh,
                                               const LoadBCtx& ctx) {
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t total_vecs = static_cast<uint32_t>(ctx.wt.n_cnt) * 8U;
    const size_t k_off = static_cast<size_t>(ctx.kt + ctx.ks) * static_cast<size_t>(kTileK);
    for (uint32_t idx = lane; idx < total_vecs; idx += 32U) {
        const uint32_t r = idx >> 3U;
        const uint32_t c16 = idx & 7U;
        const size_t row_off = static_cast<size_t>(static_cast<uint32_t>(ctx.wt.n_start) + r) *
                               static_cast<size_t>(ctx.k_stride);
        const uint8_t* src = ctx.b_base + row_off + k_off + (static_cast<size_t>(c16) * 16U);
        const uint32_t dst = sm_addr(&sh.b[ctx.stage][ctx.ks][r][(c16 ^ (r & 7U)) * 16U]);
        asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;" ::"r"(dst), "l"(src)
                     : "memory");
    }
    if (!ctx.tma_sfb && lane < static_cast<uint32_t>(TileN)) {
        uint32_t v = 0x7f7f7f7fU;
        if (lane < static_cast<uint32_t>(ctx.wt.n_cnt)) {
            const uint32_t lr = static_cast<uint32_t>(ctx.wt.n_start) + lane;
            const size_t tile = (static_cast<size_t>(lr >> 7U) * static_cast<size_t>(ctx.k_tiles)) +
                                static_cast<size_t>(ctx.kt + ctx.ks);
            const size_t off = (tile * 512U) + (static_cast<size_t>(lr & 31U) * 16U) +
                               (static_cast<size_t>((lr & 127U) >> 5U) * 4U);
            v = *reinterpret_cast<const uint32_t*>(ctx.sfb_base + off);
        }
        sh.sfb[ctx.stage][ctx.ks][lane][0] = v;
    }
}
struct StageTmaCtx {
    const CUtensorMap* w_map;
    const uint8_t* sfa_base;
    const uint8_t* sfb_base;
    size_t sfb_blk_off;
    int w_row;
    int stage;
    int kt;
    int sub_cnt;
    bool tma_sfb;
};
template <int TileN, int Stages, int KSub>
__device__ __forceinline__ void issue_stage_tma(CompactShared<TileN, Stages, KSub>& sh,
                                                const StageTmaCtx& ctx) {
    const BarAddr tb = bar_addr(&sh.tma_bar[ctx.stage]);
    const uint32_t tx =
        static_cast<uint32_t>(ctx.sub_cnt) * (8192U + 512U + (ctx.tma_sfb ? 512U : 0U));
    bar_expect_tx(tb, tx);
#pragma unroll
    for (int ks = 0; ks < KSub; ++ks) {
        if (ks < ctx.sub_cnt)
            tma_load_a(ctx.w_map, sh.a[ctx.stage][ks], tb, {(ctx.kt + ks) * kTileK, ctx.w_row});
    }
    const uint32_t sf_bytes = static_cast<uint32_t>(ctx.sub_cnt) * 512U;
    const size_t kt_off = static_cast<size_t>(ctx.kt) * 512U;
    tma_load_1d({sh.sfa[ctx.stage][0], ctx.sfa_base + kt_off, sf_bytes}, tb);
    if (ctx.tma_sfb)
        tma_load_1d({sh.sfb[ctx.stage][0], ctx.sfb_base + ctx.sfb_blk_off + kt_off, sf_bytes}, tb);
}
template <int TileN, int Stages, int KSub>
__device__ __forceinline__ void run_producer(CompactShared<TileN, Stages, KSub>& sh,
                                             const CUtensorMap* w_map, const SmallNArgs& args,
                                             GridDims dims) {
    const uint32_t lane = threadIdx.x & 31U;
    int stage = 0;
    uint32_t empty_phase = 1U;
    for (uint32_t t = blockIdx.x; t < dims.total_tiles; t += gridDim.x) {
        const WorkTile wt = decode_tile<TileN>(sh, {t, dims.m_tiles});
        const uint8_t* b_base = args.act_ptrs[wt.expert];
        const uint8_t* sfb_base = args.act_scale_ptrs[wt.expert];
        const uint8_t* sfa_base =
            args.weight_scales + (static_cast<size_t>((wt.expert * dims.m_tiles) + wt.m_tile) *
                                  static_cast<size_t>(dims.k_tiles) * 512U);
        const int w_row = (wt.expert * args.m) + (wt.m_tile * kTileM);
        const auto u_n_start = static_cast<uint32_t>(wt.n_start);
        const bool tma_sfb = (u_n_start & 127U) == 0U;
        const size_t sfb_blk_off =
            static_cast<size_t>(u_n_start >> 7U) * static_cast<size_t>(dims.k_tiles) * 512U;
        for (int kt = 0; kt < dims.k_tiles; kt += KSub) {
            const int sub_cnt = min(KSub, dims.k_tiles - kt);
            if (lane == 0U)
                bar_wait(bar_addr(&sh.empty_bar[stage]), empty_phase);
            __syncwarp();
            if (lane == 0U) {
                const StageTmaCtx tma_ctx{
                    w_map, sfa_base, sfb_base, sfb_blk_off, w_row, stage, kt, sub_cnt, tma_sfb,
                };
                issue_stage_tma(sh, tma_ctx);
            }
#pragma unroll
            for (int ks = 0; ks < KSub; ++ks) {
                if (ks < sub_cnt)
                    load_b_subtile(
                        sh, {b_base, sfb_base, wt, stage, ks, kt, args.k, dims.k_tiles, tma_sfb});
            }
            if (!tma_sfb)
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(
                             sm_addr(&sh.b_bar[stage]))
                         : "memory");
            if (++stage == Stages) {
                stage = 0;
                empty_phase ^= 1U;
            }
        }
    }
}
struct MmaSubCtx {
    uint32_t acc_tmem;
    uint32_t sa;
    uint32_t sb;
    int stage;
    int ks;
    bool first_k;
};
template <int TileN, int Stages, int KSub>
__device__ __forceinline__ void issue_mma_subtile(CompactShared<TileN, Stages, KSub>& sh,
                                                  const MmaSubCtx& ctx) {
    constexpr uint32_t ins = (static_cast<uint32_t>(kTileM / 16) << 24) | (1U << 23) |
                             (static_cast<uint32_t>(TileN / 8) << 17) | (5U << 7);
    copy_scales(ctx.sa, sh.sfa[ctx.stage][ctx.ks]);
    copy_scales(ctx.sb, sh.sfb[ctx.stage][ctx.ks]);
#pragma unroll
    for (uint32_t c = 0U; c < 4U; ++c) {
        const uint32_t acc_flag = (ctx.first_k && c == 0U) ? 0U : 1U;
        asm volatile("{ .reg .pred p;\nsetp.ne.u32 p, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
                     "[%0], %1, %2, %3, [%5], [%6], p; }" ::"r"(ctx.acc_tmem),
                     "l"(op_desc(&sh.a[ctx.stage][ctx.ks][0][c * 32U])),
                     "l"(op_desc(&sh.b[ctx.stage][ctx.ks][0][c * 32U])),
                     "r"(ins | (c << 29U) | (c << 4U)), "r"(acc_flag), "r"(ctx.sa), "r"(ctx.sb)
                     : "memory");
    }
}
template <int TileN, int Stages, int KSub>
__device__ __forceinline__ void run_mma(CompactShared<TileN, Stages, KSub>& sh, GridDims dims) {
    const uint32_t tmem = sh.tmem_base;
    const uint32_t sa = tmem + (2U * static_cast<uint32_t>(TileN));
    const uint32_t sb = sa + 4U;
    int stage = 0;
    uint32_t acc_slot = 0U;
    uint32_t cons_phase = 0U;
    uint32_t acc_empty_phase = 1U;
    for (uint32_t t = blockIdx.x; t < dims.total_tiles; t += gridDim.x) {
        bar_wait(bar_addr(&sh.acc_empty_bar[acc_slot]), acc_empty_phase);
        cuda::ptx::tcgen05_fence_after_thread_sync();
        const uint32_t acc_tmem = tmem + (acc_slot * static_cast<uint32_t>(TileN));
        for (int kt = 0; kt < dims.k_tiles; kt += KSub) {
            const int sub_cnt = min(KSub, dims.k_tiles - kt);
            bar_wait(bar_addr(&sh.tma_bar[stage]), cons_phase);
            bar_wait(bar_addr(&sh.b_bar[stage]), cons_phase);
            cuda::ptx::tcgen05_fence_after_thread_sync();
#pragma unroll
            for (int ks = 0; ks < KSub; ++ks) {
                if (ks < sub_cnt)
                    issue_mma_subtile(sh, {acc_tmem, sa, sb, stage, ks, kt == 0 && ks == 0});
            }
            tcgen05_commit(bar_addr(&sh.empty_bar[stage]));
            if (++stage == Stages) {
                stage = 0;
                cons_phase ^= 1U;
            }
        }
        tcgen05_commit(bar_addr(&sh.acc_full_bar[acc_slot]));
        acc_slot ^= 1U;
        if (acc_slot == 0U)
            acc_empty_phase ^= 1U;
    }
}
template <int TileN, int Stages, int KSub>
__device__ __forceinline__ void run_epilogue(CompactShared<TileN, Stages, KSub>& sh,
                                             const SmallNArgs& args, GridDims dims) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5U;
    const uint32_t tmem = sh.tmem_base;
    const uint32_t warp_row_off = warp << 21U;
    uint32_t acc_slot = 0U;
    uint32_t epi_phase = 0U;
    for (uint32_t t = blockIdx.x; t < dims.total_tiles; t += gridDim.x) {
        const WorkTile wt = decode_tile<TileN>(sh, {t, dims.m_tiles});
        bar_wait(bar_addr(&sh.acc_full_bar[acc_slot]), epi_phase);
        cuda::ptx::tcgen05_fence_after_thread_sync();
        const uint32_t base_addr = tmem + (acc_slot * static_cast<uint32_t>(TileN)) + warp_row_off;
        uint32_t vals[TileN];
#pragma unroll
        for (int nb = 0; nb < TileN; nb += 8) {
            uint32_t tmp[8];
            cuda::ptx::tcgen05_ld_32x32b(tmp, base_addr + static_cast<uint32_t>(nb));
#pragma unroll
            for (int i = 0; i < 8; ++i)
                vals[nb + i] = tmp[i];
        }
        cuda::ptx::tcgen05_wait_ld();
        cuda::ptx::tcgen05_fence_before_thread_sync();
        bar_arrive(bar_addr(&sh.acc_empty_bar[acc_slot]));
        const size_t d_off = (static_cast<size_t>(wt.n_start) * static_cast<size_t>(args.m)) +
                             (static_cast<size_t>(wt.m_tile) * static_cast<size_t>(kTileM)) +
                             static_cast<size_t>(tid);
        __nv_bfloat16* d_base = args.out_ptrs[wt.expert] + d_off;
        for (int n = 0; n < wt.n_cnt; ++n)
            d_base[static_cast<size_t>(n) * static_cast<size_t>(args.m)] =
                __float2bfloat16(__uint_as_float(vals[n]));
        acc_slot ^= 1U;
        if (acc_slot == 0U)
            epi_phase ^= 1U;
    }
}
template <int TileN, int Stages, int KSub, int CtasPerSm>
__global__ __launch_bounds__(kThreads, CtasPerSm) void small_n_kernel(
    const __grid_constant__ CUtensorMap w_map, SmallNArgs args) {
    extern __shared__ uint8_t smem_raw[];
    auto& sh = *reinterpret_cast<CompactShared<TileN, Stages, KSub>*>(smem_raw);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5U;
    const uint32_t lane = tid & 31U;
    pdl_wait();
    compact_experts<TileN>(sh, args.tokens_per_expert, args.experts);
    const int m_tiles = args.m / kTileM;
    const uint32_t total_tiles = sh.total_en_tiles * static_cast<uint32_t>(m_tiles);
    if (total_tiles == 0U || blockIdx.x >= total_tiles) {
        pdl_trigger();
        return;
    }
    constexpr int kTmemCols = ((2 * TileN) + 8) <= 32 ? 32 : 64;
    if (tid == 0U) {
        for (int s = 0; s < Stages; ++s) {
            bar_init(bar_addr(&sh.tma_bar[s]), 1U);
            bar_init(bar_addr(&sh.b_bar[s]), 32U);
            bar_init(bar_addr(&sh.empty_bar[s]), 1U);
        }
        for (int a = 0; a < 2; ++a) {
            bar_init(bar_addr(&sh.acc_full_bar[a]), 1U);
            bar_init(bar_addr(&sh.acc_empty_bar[a]), 128U);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (warp == 0U) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &sh.tmem_base, kTmemCols);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    __syncthreads();
    const GridDims dims{total_tiles, m_tiles, args.k / kTileK};
    if (warp == 4U) {
        run_producer(sh, &w_map, args, dims);
    } else if (warp == 5U) {
        if (lane == 0U)
            run_mma(sh, dims);
    } else {
        run_epilogue(sh, args, dims);
    }
    __syncthreads();
    pdl_trigger();
    if (warp == 0U)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, sh.tmem_base, kTmemCols);
}
struct WeightTmapKey {
    const void* weight;
    int m;
    int k;
    int experts;
    int device;
    bool operator==(const WeightTmapKey&) const = default;
};
struct WeightTmapHash {
    size_t operator()(const WeightTmapKey& k) const noexcept {
        auto h = static_cast<size_t>(reinterpret_cast<uintptr_t>(k.weight));
        h ^= (static_cast<size_t>(k.m) << 20U) ^ (static_cast<size_t>(k.k) << 8U) ^
             (static_cast<size_t>(k.experts) << 2U) ^ static_cast<size_t>(k.device);
        return h;
    }
};
bool get_weight_tmap(const SglangOpsDeepSeekRoutedGemmOpV1& op, CUtensorMap& out,
                     SglangErrorV1* err) {
    static std::mutex mu;
    static std::unordered_map<WeightTmapKey, CUtensorMap, WeightTmapHash> cache;
    const WeightTmapKey key{op.weight, op.m, op.k, op.experts, op.device};
    {
        const std::scoped_lock lock(mu);
        if (const auto it = cache.find(key); it != cache.end()) {
            out = it->second;
            return true;
        }
    }
    CUtensorMap map{};
    const cuuint64_t gdim[2]{
        static_cast<cuuint64_t>(op.k),
        static_cast<cuuint64_t>(op.experts) * static_cast<cuuint64_t>(op.m),
    };
    const cuuint64_t gstride[1]{static_cast<cuuint64_t>(op.k / 2)};
    const cuuint32_t bdim[2]{kTileK, kTileM};
    const cuuint32_t estride[2]{1U, 1U};
    if (cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 2,
                               reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(op.weight)),
                               gdim, gstride, bdim, estride, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        set_small_n_err(err, "MegaMoE small-N TMA descriptor encode failed");
        return false;
    }
    const std::scoped_lock lock(mu);
    if (cache.size() >= 4096)
        cache.clear();
    cache.emplace(key, map);
    out = map;
    return true;
}
template <int TileN, int Stages, int KSub, int CtasPerSm>
bool ensure_smem_attr(int device, SglangErrorV1* err) {
    static std::mutex mu;
    static uint64_t ready_mask = 0;
    const uint64_t bit =
        (device >= 0 && device < 64) ? (uint64_t{1} << static_cast<uint32_t>(device)) : 0ULL;
    {
        const std::scoped_lock lock(mu);
        if (bit != 0ULL && (ready_mask & bit) != 0ULL)
            return true;
    }
    constexpr int smem = static_cast<int>(sizeof(CompactShared<TileN, Stages, KSub>));
    if (cudaFuncSetAttribute(small_n_kernel<TileN, Stages, KSub, CtasPerSm>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
        set_small_n_err(err, "MegaMoE small-N SMEM attribute failed");
        return false;
    }
    if (bit != 0ULL) {
        const std::scoped_lock lock(mu);
        ready_mask |= bit;
    }
    return true;
}
template <int TileN, int Stages, int KSub, int CtasPerSm>
int32_t launch_small_n_impl(const SglangOpsDeepSeekRoutedGemmOpV1& op, cudaStream_t stream,
                            SglangErrorV1* err) {
    CUtensorMap map{};
    if (!get_weight_tmap(op, map, err) ||
        !ensure_smem_attr<TileN, Stages, KSub, CtasPerSm>(op.device, err))
        return -1;
    const SmallNArgs args{
        op.tokens_per_expert,
        op.weight_scales,
        op.act_ptrs,
        op.act_scale_ptrs,
        reinterpret_cast<__nv_bfloat16* const*>(op.out_ptrs),
        op.m,
        op.k,
        op.experts,
    };
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(op.sm_count * CtasPerSm));
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = sizeof(CompactShared<TileN, Stages, KSub>);
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    const cudaError_t st =
        cudaLaunchKernelEx(&cfg, small_n_kernel<TileN, Stages, KSub, CtasPerSm>, map, args);
    if (st != cudaSuccess)
        return set_small_n_err(err,
                               std::string("MegaMoE small-N launch: ") + cudaGetErrorString(st));
    return 0;
}
}
bool routed_small_n_eligible(const SglangOpsDeepSeekRoutedGemmOpV1& op) noexcept {
    if (op.use_2sm != 0 || op.experts <= 0 || op.experts > kMaxExperts || op.m <= 0 ||
        op.m % kTileM != 0 || op.k <= 0 || op.k % kTileK != 0 || op.sm_count <= 0)
        return false;
    if (op.k > 5120)
        return false;
    if (op.weight == nullptr || op.weight_scales == nullptr || op.tokens_per_expert == nullptr ||
        op.act_ptrs == nullptr || op.act_scale_ptrs == nullptr || op.out_ptrs == nullptr)
        return false;
    const auto w_addr = reinterpret_cast<uintptr_t>(op.weight);
    const auto ws_addr = reinterpret_cast<uintptr_t>(op.weight_scales);
    return (w_addr & 31U) == 0 && (ws_addr & 15U) == 0;
}
int32_t routed_small_n_mode(const SglangOpsDeepSeekRoutedGemmOpV1& op) noexcept {
    if (!routed_small_n_eligible(op) || op.max_n <= 0 || op.max_n > kSmallNMaxN)
        return 0;
    const int global_experts = op.global_experts > 0 ? op.global_experts : op.experts;
    int top_k = op.top_k;
    if (top_k <= 0)
        top_k = global_experts <= 128 ? 3 : 6;
    const int64_t avg_x16 =
        (static_cast<int64_t>(op.max_n) * top_k * 16) / static_cast<int64_t>(global_experts);
    if (op.k > 1024) {
        if (op.experts == global_experts)
            return (op.max_n <= kSmallNLargeKMaxN && avg_x16 <= 24) ? 1 : 0;
        if (op.experts * 2 == global_experts && op.max_n <= kSmallNTep2MaxN && avg_x16 <= 36)
            return avg_x16 <= 14 ? 1 : 2;
        return 0;
    }
    if (avg_x16 <= 48)
        return 1;
    if (avg_x16 <= 96)
        return 2;
    return 0;
}
int32_t prepare_routed_small_n(const SglangOpsDeepSeekRoutedGemmOpV1& op, SglangErrorV1* err) {
    if (!routed_small_n_eligible(op))
        return 0;
    CUtensorMap map{};
    if (!get_weight_tmap(op, map, err))
        return -1;
    if (!ensure_smem_attr<8, 2, 2, 3>(op.device, err) ||
        !ensure_smem_attr<16, 3, 1, 3>(op.device, err))
        return -1;
    return 0;
}
int32_t launch_routed_small_n(const SglangOpsDeepSeekRoutedGemmOpV1& op, int32_t mode,
                              cudaStream_t stream, SglangErrorV1* err) {
    if (mode == 1)
        return launch_small_n_impl<8, 2, 2, 3>(op, stream, err);
    return launch_small_n_impl<16, 3, 1, 3>(op, stream, err);
}
}
