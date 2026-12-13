#include "sglang/ops_deepseek_v41/detail/internal.h"
#include <cuda.h>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mutex>
#include <unordered_map>
#include <utility>
namespace sglang::deepseek_v41::detail {
namespace {
constexpr int32_t heads = 32;
constexpr int32_t subpage_rows = 64;
constexpr int32_t val_bytes = 64;
constexpr int32_t subpage_bytes = subpage_rows * 68;
constexpr int32_t packed_words = index_width / 8;
constexpr int32_t pq_block = 8;
constexpr int32_t pq_halves = 2;
constexpr int32_t pq_stages = 2;
constexpr int32_t pk_tile = 128;
constexpr int32_t pk_stages = 6;
constexpr int32_t pt_stages = 3;
constexpr int32_t p_threads = 384;
constexpr int32_t p_tmem_cols = 512;
constexpr int32_t p_max_qblocks = 384;
struct DeviceInfo {
    bool sm100;
    int32_t sms;
    int32_t max_shared;
};
DeviceInfo query_device() {
    CUcontext ctx = nullptr;
    CUdevice dev = 0;
    int32_t major = 0;
    int32_t minor = 0;
    int32_t sms = 0;
    int32_t shared = 0;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr ||
        cuCtxGetDevice(&dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) !=
            CUDA_SUCCESS ||
        cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) !=
            CUDA_SUCCESS ||
        cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev) !=
            CUDA_SUCCESS) {
        return {};
    }
    return {major == 10 && minor == 0 && sms > 0, sms, shared};
}
DeviceInfo cached_device() {
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr)
        return {};
    thread_local CUcontext cached = nullptr;
    thread_local DeviceInfo info{};
    if (ctx != cached) {
        info = query_device();
        cached = ctx;
    }
    return info;
}
template <auto Kernel> cudaError_t ensure_smem(int32_t bytes) {
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr)
        return cudaErrorInvalidDevice;
    thread_local CUcontext configured = nullptr;
    if (ctx != configured) {
        if (const auto st =
                cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
            st != cudaSuccess)
            return st;
        configured = ctx;
    }
    return cudaSuccess;
}
struct Stage {
    int32_t id;
    uint32_t ph;
};
template <int32_t N> __device__ __forceinline__ Stage stage_of(int32_t step) {
    return {step % N, static_cast<uint32_t>(step / N) & 1U};
}
__device__ __forceinline__ uint32_t smem_ptr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ bool elect_one() {
    uint32_t pred = 0;
    asm volatile("{.reg .pred p; elect.sync _|p, 0xffffffff; @p mov.b32 %0, 1;}" : "+r"(pred));
    return pred != 0;
}
__device__ __forceinline__ void bar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_ptr(bar)), "r"(count)
                 : "memory");
}
template <int32_t N> __device__ __forceinline__ void init_bars(uint64_t (&b)[N], uint32_t count) {
    for (int32_t s = 0; s < N; ++s)
        bar_init(&b[s], count);
}
__device__ __forceinline__ void bar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(smem_ptr(bar))
                 : "memory");
}
__device__ __forceinline__ void bar_arrive_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(smem_ptr(bar)),
        "r"(bytes)
        : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* bar, uint32_t phase) {
    asm volatile("{.reg .pred r; W: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 r, [%0], "
                 "%1; @!r bra.uni W;}" ::"r"(smem_ptr(bar)),
                 "r"(phase)
                 : "memory");
}
__device__ __forceinline__ void tma_load_3d(const CUtensorMap* map, uint64_t* bar, void* dst,
                                            int32_t c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {0, 0, %2}], [%3];" ::"r"(smem_ptr(dst)),
                 "l"(map), "r"(c2), "r"(smem_ptr(bar))
                 : "memory");
}
__device__ __forceinline__ void tma_load_2d(const CUtensorMap* map, uint64_t* bar, void* dst,
                                            int32_t c1) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {0, %2}], [%3];" ::"r"(smem_ptr(dst)),
                 "l"(map), "r"(c1), "r"(smem_ptr(bar))
                 : "memory");
}
__device__ __forceinline__ uint32_t swizzled_word(uint32_t row, uint32_t word) {
    return word ^ (((row >> 1U) & 3U) * 4U);
}
__device__ __forceinline__ uint64_t matrix_desc(const void* addr) {
    constexpr uint64_t base = (4ULL << 61) | (1ULL << 46) | (32ULL << 32) | (1ULL << 16);
    return base | (__cvta_generic_to_shared(addr) >> 4);
}
__device__ __forceinline__ void copy_scales(uint32_t dst, const void* src) {
    const uint64_t desc = (1ULL << 46) | (8ULL << 32) | (__cvta_generic_to_shared(src) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(dst), "l"(desc)
                 : "memory");
}
__device__ __forceinline__ void issue_mxf4_mma(uint32_t tmem_dst, const void* a_smem,
                                               const void* b_smem, uint32_t sa, uint32_t sb) {
    constexpr uint32_t desc =
        (1U << 27) | (1U << 23) | (1U << 10) | (1U << 7) | (((4U * heads) / 8U) << 17);
    const auto* a = static_cast<const uint8_t*>(a_smem);
    const auto* b = static_cast<const uint8_t*>(b_smem);
#pragma unroll
    for (uint32_t part = 0; part < 2; ++part) {
        const uint32_t instr = desc | (part << 30) | (part << 5);
        const auto off = static_cast<size_t>(part) * 32U;
        asm volatile("{ .reg .pred acc;\n"
                     "setp.ne.u32 acc, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X "
                     "[%0], %1, %2, %3, [%4], [%5], acc; }" ::"r"(tmem_dst),
                     "l"(matrix_desc(a + off)), "l"(matrix_desc(b + off)), "r"(instr), "r"(sa),
                     "r"(sb), "r"(part)
                     : "memory");
    }
}
__device__ __forceinline__ void commit_bar(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(smem_ptr(bar))
                 : "memory");
}
__device__ __forceinline__ void transpose_sf_kv(uint32_t* sf, int32_t lane) {
    uint32_t vals[4];
#pragma unroll
    for (int32_t i = 0; i < 4; ++i)
        vals[i] = sf[(i * 32) + lane];
    __syncwarp();
    reinterpret_cast<uint4*>(sf)[lane] = make_uint4(vals[0], vals[1], vals[2], vals[3]);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
}
struct alignas(1024) PagedSmem {
    uint8_t kv[pk_stages][pk_tile * val_bytes];
    uint32_t q[pq_stages][pq_halves][4 * heads][packed_words];
    uint32_t sf_kv[pk_stages][pk_tile];
    uint32_t sf_q[pq_stages][pq_halves][4 * heads];
    float weights[pq_stages][pq_halves][4 * heads];
    int32_t vis[pq_stages][pq_block];
    int32_t qb_prefix[p_max_qblocks + 1];
    int32_t qb_row[p_max_qblocks];
    int32_t qb_cnt[p_max_qblocks];
    int32_t qb_poff[p_max_qblocks];
    int32_t qb_vis[p_max_qblocks];
    int32_t q_blocks;
    uint64_t q_data_full[pq_stages];
    uint64_t q_ready[pq_stages];
    uint64_t q_empty[pq_stages];
    uint64_t kv_tma_full[pk_stages];
    uint64_t kv_ready[pk_stages];
    uint64_t kv_empty[pk_stages];
    uint64_t tmem_full[pt_stages];
    uint64_t tmem_empty[pt_stages];
    uint32_t sp_valid[pk_stages];
    uint32_t tmem_valid[pt_stages];
    uint32_t tmem_base;
};
struct PagedWorkRange {
    int32_t q_blocks;
    int32_t t_begin;
    int32_t t_end;
};
struct TileRange {
    int32_t k0;
    int32_t k1;
};
__device__ __forceinline__ TileRange qblock_span(const PagedSmem& smem, PagedWorkRange wr,
                                                 int32_t qb) {
    const int32_t qs_start = smem.qb_prefix[qb];
    const int32_t qs_stop = smem.qb_prefix[qb + 1];
    return {max(wr.t_begin, qs_start) - qs_start, min(wr.t_end, qs_stop) - qs_start};
}
__device__ void paged_q_loader(PagedSmem& smem, const uint32_t* queries,
                               const __nv_bfloat16* weights, IndexPlan plan, PagedWorkRange wr) {
    const auto lane = static_cast<int32_t>(threadIdx.x % 32);
    const int32_t half_lane = lane / 16;
    const auto word = static_cast<uint32_t>(lane % 16);
    int32_t q_step = 0;
    for (int32_t qb = 0; qb < wr.q_blocks; ++qb) {
        if (smem.qb_prefix[qb] >= wr.t_end)
            break;
        const TileRange tr = qblock_span(smem, wr, qb);
        if (tr.k0 >= tr.k1)
            continue;
        const auto [qs, qp] = stage_of<pq_stages>(q_step++);
        bar_wait(&smem.q_empty[qs], qp ^ 1U);
        const int32_t q_start = smem.qb_row[qb];
        const int32_t q_cnt = smem.qb_cnt[qb];
        const int32_t q_last = q_start + q_cnt - 1;
#pragma unroll
        for (int32_t half = 0; half < pq_halves; ++half) {
            const int32_t q_base = q_start + (half * 4);
            for (int32_t r = half_lane; r < 4 * heads; r += 2) {
                const int32_t qr = min(q_last, q_base + (r / heads));
                const int64_t rec = (static_cast<int64_t>(qr) * heads) + (r % heads);
                smem.q[qs][half][r][swizzled_word(static_cast<uint32_t>(r), word)] =
                    queries[(rec * (packed_words + 1)) + word];
            }
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t qr = min(q_last, q_base + i);
                const int64_t rec = (static_cast<int64_t>(qr) * heads) + lane;
                smem.sf_q[qs][half][(lane * 4) + i] =
                    queries[(rec * (packed_words + 1)) + packed_words];
                smem.weights[qs][half][(i * heads) + lane] = __bfloat162float(weights[rec]);
            }
        }
        if (lane < pq_block) {
            smem.vis[qs][lane] =
                lane < q_cnt
                    ? max(0, min(plan.spans[q_start + lane].global_visible, plan.score_stride))
                    : 0;
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        bar_arrive(&smem.q_data_full[qs]);
    }
}
__device__ void paged_kv_producer(PagedSmem& smem, IndexPlan plan, PagedWorkRange wr,
                                  const CUtensorMap* mk, const CUtensorMap* mks) {
    if (!elect_one())
        return;
    const int32_t sp_per_page = plan.page_rows / subpage_rows;
    constexpr uint32_t tx_bytes = pk_tile * (val_bytes + sizeof(uint32_t));
    constexpr ptrdiff_t half_kv = ptrdiff_t{subpage_rows} * val_bytes;
    int32_t k_step = 0;
    for (int32_t qb = 0; qb < wr.q_blocks; ++qb) {
        if (smem.qb_prefix[qb] >= wr.t_end)
            break;
        const TileRange tr = qblock_span(smem, wr, qb);
        if (tr.k0 >= tr.k1)
            continue;
        const auto* pages = plan.pages + smem.qb_poff[qb];
        const int32_t max_sp = (smem.qb_vis[qb] + subpage_rows - 1) / subpage_rows;
        for (int32_t kt = tr.k0; kt < tr.k1; ++kt, ++k_step) {
            const auto [ks, kp] = stage_of<pk_stages>(k_step);
            bar_wait(&smem.kv_empty[ks], kp ^ 1U);
            int32_t phys_sp[2]{0, 0};
            uint32_t valid = 0;
#pragma unroll
            for (int32_t s = 0; s < 2; ++s) {
                const int32_t lsp = (kt * 2) + s;
                if (lsp < max_sp) {
                    const int32_t pg = pages[lsp / sp_per_page];
                    if (pg >= 0 && pg < plan.physical_page_count) {
                        phys_sp[s] = (pg * sp_per_page) + (lsp % sp_per_page);
                        valid |= 1U << static_cast<uint32_t>(s);
                    }
                }
            }
            smem.sp_valid[ks] = valid;
            bar_arrive_tx(&smem.kv_tma_full[ks], tx_bytes);
            tma_load_3d(mk, &smem.kv_tma_full[ks], smem.kv[ks], phys_sp[0]);
            tma_load_3d(mk, &smem.kv_tma_full[ks], smem.kv[ks] + half_kv, phys_sp[1]);
            tma_load_2d(mks, &smem.kv_tma_full[ks], smem.sf_kv[ks], phys_sp[0]);
            tma_load_2d(mks, &smem.kv_tma_full[ks], smem.sf_kv[ks] + subpage_rows, phys_sp[1]);
        }
    }
}
__device__ void paged_sf_utccp(PagedSmem& smem, PagedWorkRange wr) {
    const auto lane = static_cast<int32_t>(threadIdx.x % 32);
    const uint32_t sf_q_base = smem.tmem_base + (pt_stages * 4U * heads);
    const uint32_t sf_kv_base = sf_q_base + (pq_stages * pq_halves * 4U);
    int32_t q_step = 0;
    int32_t k_step = 0;
    for (int32_t qb = 0; qb < wr.q_blocks; ++qb) {
        if (smem.qb_prefix[qb] >= wr.t_end)
            break;
        const TileRange tr = qblock_span(smem, wr, qb);
        if (tr.k0 >= tr.k1)
            continue;
        const auto [qs, qp] = stage_of<pq_stages>(q_step++);
        bar_wait(&smem.q_data_full[qs], qp);
        if (elect_one()) {
            cuda::ptx::tcgen05_fence_after_thread_sync();
            const uint32_t col = sf_q_base + (static_cast<uint32_t>(qs) * 8U);
            copy_scales(col, smem.sf_q[qs][0]);
            copy_scales(col + 4U, smem.sf_q[qs][1]);
            cuda::ptx::tcgen05_fence_before_thread_sync();
            bar_arrive(&smem.q_ready[qs]);
        }
        for (int32_t kt = tr.k0; kt < tr.k1; ++kt, ++k_step) {
            const auto [ks, kp] = stage_of<pk_stages>(k_step);
            bar_wait(&smem.kv_tma_full[ks], kp);
            transpose_sf_kv(smem.sf_kv[ks], lane);
            if (elect_one()) {
                cuda::ptx::tcgen05_fence_after_thread_sync();
                copy_scales(sf_kv_base + (static_cast<uint32_t>(ks) * 4U), smem.sf_kv[ks]);
                cuda::ptx::tcgen05_fence_before_thread_sync();
                bar_arrive(&smem.kv_ready[ks]);
            }
        }
    }
}
__device__ void paged_umma_loop(PagedSmem& smem, PagedWorkRange wr) {
    if (!elect_one())
        return;
    const uint32_t tmem_base = smem.tmem_base;
    const uint32_t sf_q_base = tmem_base + (pt_stages * 4U * heads);
    const uint32_t sf_kv_base = sf_q_base + (pq_stages * pq_halves * 4U);
    int32_t q_step = 0;
    int32_t k_step = 0;
    int32_t m_step = 0;
    for (int32_t qb = 0; qb < wr.q_blocks; ++qb) {
        if (smem.qb_prefix[qb] >= wr.t_end)
            break;
        const TileRange tr = qblock_span(smem, wr, qb);
        if (tr.k0 >= tr.k1)
            continue;
        const auto [qs, qp] = stage_of<pq_stages>(q_step++);
        bar_wait(&smem.q_ready[qs], qp);
        cuda::ptx::tcgen05_fence_after_thread_sync();
        for (int32_t kt = tr.k0; kt < tr.k1; ++kt, ++k_step) {
            const auto [ks, kp] = stage_of<pk_stages>(k_step);
            bar_wait(&smem.kv_ready[ks], kp);
            cuda::ptx::tcgen05_fence_after_thread_sync();
            const uint32_t kv_valid = smem.sp_valid[ks];
            const uint32_t sf_kv_col = sf_kv_base + (static_cast<uint32_t>(ks) * 4U);
#pragma unroll
            for (int32_t half = 0; half < pq_halves; ++half, ++m_step) {
                const auto [ts, tp] = stage_of<pt_stages>(m_step);
                bar_wait(&smem.tmem_empty[ts], tp ^ 1U);
                cuda::ptx::tcgen05_fence_after_thread_sync();
                smem.tmem_valid[ts] = kv_valid;
                bar_arrive(&smem.tmem_full[ts]);
                const uint32_t sf_q_col = sf_q_base + (static_cast<uint32_t>(qs) * 8U) +
                                          (static_cast<uint32_t>(half) * 4U);
                issue_mxf4_mma(tmem_base + (static_cast<uint32_t>(ts) * 4U * heads), smem.kv[ks],
                               smem.q[qs][half], sf_kv_col, sf_q_col);
                commit_bar(&smem.tmem_full[ts]);
            }
            commit_bar(&smem.kv_empty[ks]);
        }
        commit_bar(&smem.q_empty[qs]);
    }
}
__device__ __forceinline__ void stock_reduce_pair(const unsigned (&d0)[heads],
                                                  const unsigned (&d1)[heads], const float* w0,
                                                  const float* w1, float& s0, float& s1) {
    s0 = 0.0F;
    s1 = 0.0F;
#pragma unroll
    for (int32_t h = 0; h < heads; ++h) {
        s0 = fmaf(fmaxf(__uint_as_float(d0[h]), 0.0F), w0[h], s0);
        s1 = fmaf(fmaxf(__uint_as_float(d1[h]), 0.0F), w1[h], s1);
    }
}
__device__ void paged_math_wg(PagedSmem& smem, float scale, IndexPlan plan, PagedWorkRange wr,
                              int32_t wg) {
    const auto local_tid = static_cast<int32_t>(threadIdx.x % 128);
    const uint32_t lane_base = smem.tmem_base + (static_cast<uint32_t>(local_tid / 32) << 21);
    const uint32_t sp_bit = 1U << static_cast<uint32_t>(local_tid / subpage_rows);
    int32_t q_step = 0;
    int32_t m_step = wg;
    for (int32_t qb = 0; qb < wr.q_blocks; ++qb) {
        if (smem.qb_prefix[qb] >= wr.t_end)
            break;
        const TileRange tr = qblock_span(smem, wr, qb);
        if (tr.k0 >= tr.k1)
            continue;
        const auto [qs, qp] = stage_of<pq_stages>(q_step++);
        bar_wait(&smem.q_ready[qs], qp);
        const int32_t q_base = smem.qb_row[qb] + (wg * 4);
        int32_t vis[4];
        float* out[4];
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            vis[i] = smem.vis[qs][(wg * 4) + i];
            const int32_t qr = min(plan.rows - 1, q_base + i);
            out[i] = plan.scores + (static_cast<int64_t>(qr) * plan.score_stride);
        }
        const float* w_base = smem.weights[qs][wg];
        for (int32_t kt = tr.k0; kt < tr.k1; ++kt, m_step += pq_halves) {
            const auto [ts, tp] = stage_of<pt_stages>(m_step);
            bar_wait(&smem.tmem_full[ts], tp);
            cuda::ptx::tcgen05_fence_after_thread_sync();
            const bool sp_ok = (smem.tmem_valid[ts] & sp_bit) != 0;
            const uint32_t col_base = lane_base + (static_cast<uint32_t>(ts) * 4U * heads);
            unsigned d0[heads];
            unsigned d1[heads];
            cuda::ptx::tcgen05_ld_32x32b(d0, col_base);
            cuda::ptx::tcgen05_ld_32x32b(d1, col_base + heads);
            cuda::ptx::tcgen05_wait_ld();
            float s[4]{};
            stock_reduce_pair(d0, d1, w_base, w_base + heads, s[0], s[1]);
            cuda::ptx::tcgen05_ld_32x32b(d0, col_base + (2U * heads));
            cuda::ptx::tcgen05_ld_32x32b(d1, col_base + (3U * heads));
            cuda::ptx::tcgen05_wait_ld();
            cuda::ptx::tcgen05_fence_before_thread_sync();
            bar_arrive(&smem.tmem_empty[ts]);
            stock_reduce_pair(d0, d1, w_base + (ptrdiff_t{2} * heads),
                              w_base + (ptrdiff_t{3} * heads), s[2], s[3]);
            const int32_t key = (kt * pk_tile) + local_tid;
#pragma unroll
            for (int32_t i = 0; i < 4; ++i)
                if (key < vis[i])
                    out[i][key] = sp_ok ? s[i] * scale : -CUDART_INF_F;
        }
        bar_arrive(&smem.q_empty[qs]);
    }
}
__device__ void build_qblocks(PagedSmem& smem, IndexPlan plan) {
    int32_t acc = 0;
    int32_t qb = 0;
    smem.qb_prefix[0] = 0;
    if (plan.physical_map_offset >= 0) {
        const int32_t total = (plan.rows + pq_block - 1) / pq_block;
        for (; qb < total; ++qb) {
            const int32_t r0 = qb * pq_block;
            const int32_t r1 = min(plan.rows, r0 + pq_block);
            int32_t mv = 0;
            for (int32_t r = r0; r < r1; ++r)
                mv = max(mv, min(plan.spans[r].global_visible, plan.score_stride));
            smem.qb_row[qb] = r0;
            smem.qb_cnt[qb] = r1 - r0;
            smem.qb_poff[qb] = plan.physical_map_offset;
            smem.qb_vis[qb] = mv;
            acc += (mv + pk_tile - 1) / pk_tile;
            smem.qb_prefix[qb + 1] = acc;
        }
    } else {
        for (int32_t r = 0; r < plan.rows;) {
            if (plan.spans[r].global_visible <= 0 || plan.spans[r].page_offset < 0) {
                ++r;
                continue;
            }
            const int32_t r0 = r;
            const int32_t poff = plan.spans[r].page_offset;
            int32_t mv = 0;
            while (r < plan.rows && r - r0 < pq_block && plan.spans[r].global_visible > 0 &&
                   plan.spans[r].page_offset == poff) {
                mv = max(mv, min(plan.spans[r].global_visible, plan.score_stride));
                ++r;
            }
            smem.qb_row[qb] = r0;
            smem.qb_cnt[qb] = r - r0;
            smem.qb_poff[qb] = poff;
            smem.qb_vis[qb] = mv;
            acc += (mv + pk_tile - 1) / pk_tile;
            smem.qb_prefix[qb + 1] = acc;
            ++qb;
        }
    }
    smem.q_blocks = qb;
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
__global__ __launch_bounds__(p_threads, 1) void sm100_paged_mqa_kernel(
    const uint32_t* queries, const __nv_bfloat16* weights, IndexPlan plan, float scale,
    const __grid_constant__ CUtensorMap mk, const __grid_constant__ CUtensorMap mks) {
    extern __shared__ uint4 storage[];
    auto& smem = *reinterpret_cast<PagedSmem*>(storage);
    const auto tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid / 32;
    const int32_t wg = tid / 128;
    if (tid == 0) {
        build_qblocks(smem, plan);
        init_bars(smem.q_data_full, 32);
        init_bars(smem.q_ready, 1);
        init_bars(smem.q_empty, 257);
        init_bars(smem.kv_tma_full, 1);
        init_bars(smem.kv_ready, 1);
        init_bars(smem.kv_empty, 1);
        init_bars(smem.tmem_full, 2);
        init_bars(smem.tmem_empty, 128);
    }
    __syncthreads();
    const int32_t q_blocks = smem.q_blocks;
    const int32_t total_tiles = smem.qb_prefix[q_blocks];
    const auto cta = static_cast<int64_t>(blockIdx.x);
    const auto grid = static_cast<int64_t>(gridDim.x);
    const PagedWorkRange wr{
        q_blocks,
        static_cast<int32_t>((total_tiles * cta) / grid),
        static_cast<int32_t>((total_tiles * (cta + 1)) / grid),
    };
    if (wr.t_begin >= wr.t_end) {
        pdl_trigger();
        return;
    }
    if (warp == 0) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &smem.tmem_base, p_tmem_cols);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    __syncthreads();
    if (wg < 2) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 192;");
        paged_math_wg(smem, scale, plan, wr, wg);
    } else {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
        if (warp == 8)
            paged_kv_producer(smem, plan, wr, &mk, &mks);
        else if (warp == 9)
            paged_sf_utccp(smem, wr);
        else if (warp == 10)
            paged_umma_loop(smem, wr);
        else if (warp == 11)
            paged_q_loader(smem, queries, weights, plan, wr);
    }
    __syncthreads();
    if (warp == 0)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, smem.tmem_base, p_tmem_cols);
    pdl_trigger();
}
void* tma_address(const void* data) {
    return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(data));
}
struct PagedTmaKey {
    const uint8_t* keys;
    uint64_t phys;
    bool operator==(const PagedTmaKey&) const = default;
};
struct PagedTmaHash {
    size_t operator()(const PagedTmaKey& k) const noexcept {
        return reinterpret_cast<uintptr_t>(k.keys) ^ (k.phys * 0x9e3779b97f4a7c15ULL);
    }
};
bool encode_paged_tma(CUtensorMap& mk, CUtensorMap& mks, const uint8_t* keys, uint64_t phys) {
    static std::mutex mu;
    static std::unordered_map<PagedTmaKey, std::pair<CUtensorMap, CUtensorMap>, PagedTmaHash> cache;
    const PagedTmaKey key{keys, phys};
    {
        const std::scoped_lock lock(mu);
        if (const auto it = cache.find(key); it != cache.end()) {
            mk = it->second.first, mks = it->second.second;
            return true;
        }
    }
    const cuuint64_t k_shape[]{128, subpage_rows, phys};
    const cuuint64_t k_str[]{val_bytes, subpage_bytes};
    const cuuint32_t k_tile[]{128, subpage_rows, 1};
    constexpr cuuint32_t k_step[]{1, 1, 1};
    const cuuint64_t s_shape[]{subpage_rows, phys};
    const cuuint64_t s_str[]{subpage_bytes};
    const cuuint32_t s_tile[]{subpage_rows, 1};
    constexpr cuuint32_t s_step[]{1, 1};
    if (cuTensorMapEncodeTiled(&mk, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B, 3, tma_address(keys),
                               k_shape, k_str, k_tile, k_step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS ||
        cuTensorMapEncodeTiled(&mks, CU_TENSOR_MAP_DATA_TYPE_INT32, 2,
                               tma_address(keys + (subpage_rows * int64_t{val_bytes})), s_shape,
                               s_str, s_tile, s_step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return false;
    const std::scoped_lock lock(mu);
    if (cache.size() >= 1024)
        cache.clear();
    cache.emplace(key, std::pair{mk, mks});
    return true;
}
}
bool paged_index_score_supported() {
    const DeviceInfo info = cached_device();
    return info.sm100 && info.max_shared >= static_cast<int32_t>(sizeof(PagedSmem));
}
cudaError_t launch_paged_index_score(const uint8_t* queries, const void* weights, IndexPlan plan,
                                     float weight_scale, cudaStream_t stream) {
    const int32_t max_rows =
        plan.physical_map_offset >= 0 ? p_max_qblocks * pq_block : p_max_qblocks;
    if (plan.rows > max_rows)
        return cudaErrorInvalidValue;
    const DeviceInfo info = cached_device();
    if (!info.sm100)
        return cudaErrorInvalidDevice;
    const auto phys =
        static_cast<uint64_t>(plan.physical_page_count) * (plan.page_rows / subpage_rows);
    CUtensorMap mk{};
    CUtensorMap mks{};
    if (!encode_paged_tma(mk, mks, plan.keys, phys))
        return cudaErrorInvalidValue;
    constexpr auto smem_bytes = static_cast<int32_t>(sizeof(PagedSmem));
    if (const auto st = ensure_smem<sm100_paged_mqa_kernel>(smem_bytes); st != cudaSuccess)
        return st;
    sm100_paged_mqa_kernel<<<info.sms, p_threads, smem_bytes, stream>>>(
        reinterpret_cast<const uint32_t*>(queries), static_cast<const __nv_bfloat16*>(weights),
        plan, weight_scale, mk, mks);
    return cudaGetLastError();
}
}
