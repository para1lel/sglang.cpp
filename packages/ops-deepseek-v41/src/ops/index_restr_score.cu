#include "sglang/ops_deepseek_v41/detail/internal.h"
#include "sglang/ops_deepseek_v41/detail/ops.h"
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
namespace sglang::deepseek_v41::detail {
namespace {
using u32 = uint32_t;
using u64 = uint64_t;
using i32t = int32_t;
using i64t = int64_t;
using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;
constexpr i32t kTileK = 128, kHeads = 32, kQTile = 6, kWords = index_width / 8, kWarp = 32,
               kScCols = kTileK / kWarp, kWideWorkers = 592, kTmemCols = 256,
               kWb = sizeof(unsigned), kCbw = 8, kSpB = index_subpage_rows * index_row_bytes,
               kSpV = index_subpage_rows * kWords * kWb, kVpr = kWords / 4, kResTh = 288,
               kResKvS = 5, kResTmem = 256, kResBlks = kTileK / kCbw;
constexpr u32 kFull = 0xffffffffU;
template <class T, class U> __host__ __device__ constexpr T as(U v) {
    return static_cast<T>(v);
}
template <class T, class U> __host__ __device__ T rc(U p) {
    return reinterpret_cast<T>(p);
}
template <class T> __host__ __device__ constexpr i32t i32(T v) {
    return as<i32t>(v);
}
template <class T> __host__ __device__ constexpr i64t i64(T v) {
    return as<i64t>(v);
}
struct alignas(1024) RestrSmem {
    u32 keys[kResKvS][kTileK][kWords], queries[kQTile * kHeads][kWords], key_sc[kResKvS][kTileK],
        q_sc[2][kWarp][4], q_sc1[kQTile][kWarp][4];
    bf162 w_sc[kQTile][kHeads / 2];
    i32t cands[2][kQTile][kResBlks], vis[kQTile], poff[kQTile], kv_blk[kResKvS][kResBlks],
        tm_blk[kResBlks], kv_fk[kResKvS], tm_fk, sub_r0[kQTile], sub_cnt;
    u32 kv_grp[kResKvS], tm_grp, sub_grp[kQTile], tmem;
    u64 kv_full[kResKvS], kv_empty[kResKvS], tm_full, tm_empty;
};
__device__ __forceinline__ u32 sm_ptr(const void* p) {
    return as<u32>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ bool elect_one() {
    u32 pred = 0;
    asm volatile("{.reg .pred p; elect.sync _|p, 0xffffffff; @p mov.b32 %0, 1;}" : "+r"(pred));
    return pred != 0U;
}
__device__ void bar_init(u64* b, u32 n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" ::"r"(sm_ptr(b)), "r"(n) : "memory");
}
__device__ void bar_arr(u64* b) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0];" ::"r"(sm_ptr(b)) : "memory");
}
__device__ void bar_wait(u64* b, u32 ph) {
    asm volatile("{.reg .pred r; W: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 r,[%0],"
                 "%1; @!r bra.uni W;}" ::"r"(sm_ptr(b)),
                 "r"(ph)
                 : "memory");
}
__device__ void cp_arr(u64* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(sm_ptr(b))
                 : "memory");
}
__device__ void cp16(void* dst, uintptr_t base, uintptr_t off, const uint8_t* fb) {
    const void* src = base != 0 ? rc<const void*>(base + off) : fb;
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::"r"(sm_ptr(dst)), "l"(src),
                 "r"(base != 0 ? 16 : 0)
                 : "memory");
}
__device__ u32 swiz_w(u32 row, u32 w) {
    return w ^ (((row >> 1U) & 3U) * 4U);
}
__device__ u64 mdesc(const void* addr) {
    constexpr u64 kB =
        (4ULL << 61) | (1ULL << 46) | ((8ULL * kWords * 4ULL / 16ULL) << 32) | (1ULL << 16);
    return kB | (__cvta_generic_to_shared(addr) >> 4);
}
__device__ void cp_scales(unsigned dst, const void* src) {
    const u64 d = (1ULL << 46) | (8ULL << 32) | (__cvta_generic_to_shared(src) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(dst), "l"(d) : "memory");
}
struct Mxf4Scales {
    u32 sa;
    u32 sb;
    i32t q_cnt;
};
struct CandQuery {
    i32t q_cnt;
    u32 rem;
    i32t r0;
};
struct GroupSlice {
    i32t fq;
    i32t qc;
    i32t k0;
    i32t k1;
};
struct RestrLaunch {
    float sc;
    i32t kt;
};
__device__ void issue_mxf4(u32 tmem, const void* a, const void* b, Mxf4Scales sc) {
    const u32 desc =
        (1U << 27) | (1U << 23) | (1U << 10) | (1U << 7) | (as<u32>(sc.q_cnt * kHeads / 8) << 17);
    const auto* ap = as<const u32*>(a);
    const auto* bp = as<const u32*>(b);
#pragma unroll
    for (u32 p = 0; p < 2; ++p) {
        const u32 w = (p * kWords) / 2;
        asm volatile("{ .reg .pred acc;\nsetp.ne.u32 acc, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X "
                     "[%0], %1, %2, %3, [%4], [%5], acc; }" ::"r"(tmem),
                     "l"(mdesc(ap + w)), "l"(mdesc(bp + w)), "r"(desc | (p << 30) | (p << 5)),
                     "r"(sc.sa), "r"(sc.sb), "r"(p)
                     : "memory");
    }
}
__device__ void tc_commit(u32 bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(bar)
                 : "memory");
}
__device__ float reduce_dots_restr(const u32* dots, const bf162* wp) {
    bf162 ev{};
    bf162 od{};
    const auto pr = [&](i32t i) {
        return __floats2bfloat162_rn(fmaxf(__uint_as_float(dots[i]), 0.0F),
                                     fmaxf(__uint_as_float(dots[i + 1]), 0.0F));
    };
#pragma unroll
    for (i32t h = 0; h < kHeads; h += 4)
        ev = __hfma2(pr(h), wp[h / 2], ev), od = __hfma2(pr(h + 2), wp[(h / 2) + 1], od);
    const auto s = __hadd2_rn(ev, od);
    return __bfloat162float(__hadd_rn(s.x, s.y));
}
__device__ u32 match_cands(const i32t (&cands)[kQTile][kResBlks], const i32t* poff, CandQuery cq) {
    if (cq.q_cnt <= 1)
        return cq.rem;
    u32 grp = 1U << as<u32>(cq.r0);
    for (i32t r = cq.r0 + 1; r < cq.q_cnt; ++r)
        if ((cq.rem & (1U << as<u32>(r))) != 0U &&
            __all_sync(kFull, as<int>((poff == nullptr || poff[r] == poff[cq.r0]) &&
                                      cands[r][threadIdx.x & 15U] ==
                                          cands[cq.r0][threadIdx.x & 15U])) != 0)
            grp |= 1U << as<u32>(r);
    return grp;
}
__device__ void restr_load_grp(RestrSmem& s, const u32* q, const bf16* w, IndexPlan p, float sc,
                               GroupSlice gs) {
    const i32t tid = i32(threadIdx.x);
    const i32t cols = gs.qc * kHeads;
    for (i32t i = tid; i < cols * kWords; i += kResTh) {
        const u32 r = as<u32>(i / kWords);
        const u32 wd = as<u32>(i % kWords);
        s.queries[r][swiz_w(r, wd)] = q[(i64((gs.fq * kHeads) + i32(r)) * (kWords + 1)) + wd];
    }
    if (tid < 256) {
        const u32 scv = tid < cols ? q[(i64((gs.fq * kHeads) + tid) * (kWords + 1)) + kWords] : 0U;
        s.q_sc[tid / 128][tid % kWarp][(tid / kWarp) % 4] = scv;
        if (tid < cols)
            rc<uint4*>(s.q_sc1[tid / kWarp])[tid % kWarp] = make_uint4(scv, 0, 0, 0);
    }
    if (tid < gs.qc * (kHeads / 2))
        s.w_sc[tid / 16][tid % 16] =
            __hmul2(rc<const bf162*>(w + (i64(gs.fq + (tid / 16)) * kHeads))[tid % 16],
                    __float2bfloat162_rn(sc));
    if (tid < gs.qc && tid < kQTile) {
        s.vis[tid] = max(0, p.spans[gs.fq + tid].global_visible);
        s.poff[tid] = p.spans[gs.fq + tid].page_offset;
    }
    if (tid == 0) {
        for (i32t i = 0; i < kResKvS; ++i)
            bar_init(&s.kv_full[i], 132), bar_init(&s.kv_empty[i], 1);
        bar_init(&s.tm_full, 2);
        bar_init(&s.tm_empty, 128);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        const u32 sfq = s.tmem + (kQTile * kHeads);
        const u32 sfq1 = sfq + 8U;
        cuda::ptx::tcgen05_fence_after_thread_sync();
        cp_scales(sfq, s.q_sc[0]);
        if (gs.qc > 4)
            cp_scales(sfq + 4U, s.q_sc[1]);
        for (i32t r = 0; r < gs.qc; ++r)
            cp_scales(sfq1 + (as<u32>(r) * 4U), s.q_sc1[r]);
        cuda::ptx::tcgen05_fence_before_thread_sync();
    }
    __syncthreads();
}
struct CopySubCtx {
    u32 cb;
    i32t kt;
    i32t si;
    i32t step;
    i32t qc;
};
__device__ void restr_group_sub(RestrSmem& s, GroupSlice gs, u32 cb) {
    const i32t lane = (i32(threadIdx.x) - 128) % kWarp;
    i32t scnt = 0;
    for (u32 rem = (1U << as<u32>(gs.qc)) - 1U; rem != 0U;) {
        const i32t r0 = __ffs(i32(rem)) - 1;
        const u32 grp = match_cands(s.cands[cb], s.poff, {gs.qc, rem, r0});
        if (lane == 0)
            s.sub_r0[scnt] = r0, s.sub_grp[scnt] = grp;
        ++scnt;
        rem &= ~grp;
    }
    if (lane == 0)
        s.sub_cnt = scnt;
}
__device__ void restr_copy_sub(RestrSmem& s, IndexPlan p, CopySubCtx ctx) {
    const i32t lt = i32(threadIdx.x) - 128;
    const i32t cw = lt / kWarp;
    const i32t lane = lt % kWarp;
    const i32t bpp = p.page_rows / kCbw;
    const i32t spp = p.page_rows / index_subpage_rows;
    const i32t ks = ctx.step % kResKvS;
    const i32t r0 = s.sub_r0[ctx.si];
    const u32 grp = s.sub_grp[ctx.si];
    bar_wait(&s.kv_empty[ks], (as<u32>(ctx.step / kResKvS) & 1U) ^ 1U);
    i32t mvis = 0;
    for (i32t r = 0; r < ctx.qc; ++r)
        if ((grp & (1U << as<u32>(r))) != 0U)
            mvis = max(mvis, s.vis[r]);
    uintptr_t vp = 0;
    uintptr_t scp = 0;
    if (lane < 4) {
        const i32t blk = s.cands[ctx.cb][r0][(cw * 4) + lane];
        if (blk >= 0 && i64(blk) * kCbw < i64(mvis))
            if (const i32t pg = __ldg(p.pages + i64(s.poff[r0]) + (blk / bpp));
                pg >= 0 && (p.physical_page_count <= 0 || pg < p.physical_page_count)) {
                const i32t bip = blk % bpp;
                const i64t loc = i64(bip % 8) * kCbw;
                const uint8_t* sb = p.keys + (((i64(pg) * spp) + (bip / 8)) * kSpB);
                vp = rc<uintptr_t>(sb + (loc * 64));
                scp = rc<uintptr_t>(sb + kSpV + (loc * kWb));
            }
        s.kv_blk[ks][(cw * 4) + lane] = vp != 0 ? blk : -1;
    }
#pragma unroll
    for (i32t i = 0; i < 4; ++i) {
        const i32t dr = (((cw * 4) + i) * kCbw) + (lane / 4);
        cp16(s.keys[ks][dr] + swiz_w(as<u32>(dr), as<u32>(lane % 4) * 4U),
             __shfl_sync(kFull, vp, i), as<uintptr_t>(lane) * 16U, p.keys);
    }
    const uintptr_t sp0 = __shfl_sync(kFull, scp, lane / 2);
    if (lane < 8)
        cp16(&s.key_sc[ks][(cw * 32) + (lane * 4)], sp0, as<uintptr_t>(lane % 2) * 16U, p.keys);
    if (cw == 0 && lane == 0)
        s.kv_grp[ks] = grp, s.kv_fk[ks] = ctx.kt * kTileK;
    if (lane == 0)
        bar_arr(&s.kv_full[ks]);
    cp_arr(&s.kv_full[ks]);
}
__device__ void restr_copy(RestrSmem& s, IndexPlan p, GroupSlice gs) {
    const i32t lt = i32(threadIdx.x) - 128;
    const i32t cw = lt / kWarp;
    const i32t lane = lt % kWarp;
    auto ld_cands = [&](i32t kt, u32 cb) {
        if (lt < gs.qc * kResBlks) {
            const i32t r = lt / kResBlks;
            const i32t b = lt % kResBlks;
            const i32t bi = (kt * kResBlks) + b;
            s.cands[cb][r][b] =
                bi < p.candidate_count
                    ? __ldg(p.candidates + (i64(gs.fq + r) * p.candidate_count) + bi)
                    : -1;
        }
    };
    i32t step = 0;
    u32 cb = 0U;
    if (gs.k0 < gs.k1)
        ld_cands(gs.k0, 0U);
    for (i32t kt = gs.k0; kt < gs.k1; ++kt, cb ^= 1U) {
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (cw == 0)
            restr_group_sub(s, gs, cb);
        asm volatile("bar.sync 1, 128;" ::: "memory");
        for (i32t si = 0, scnt = s.sub_cnt; si < scnt; ++si, ++step)
            restr_copy_sub(s, p, {cb, kt, si, step, gs.qc});
        if (kt + 1 < gs.k1)
            ld_cands(kt + 1, cb ^ 1U);
    }
    const i32t ks = step % kResKvS;
    bar_wait(&s.kv_empty[ks], (as<u32>(step / kResKvS) & 1U) ^ 1U);
    if (cw == 0 && lane == 0)
        s.kv_grp[ks] = 0U;
    if (lane == 0)
        bar_arr(&s.kv_full[ks]);
    cp_arr(&s.kv_full[ks]);
}
__device__ void restr_umma(RestrSmem& s, i32t qc) {
    const i32t lane = i32(threadIdx.x) % kWarp;
    const u32 tb = s.tmem;
    const u32 sfq = tb + (kQTile * kHeads);
    const u32 sfq1 = sfq + 8U;
    const u32 sfkv = sfq1 + (kQTile * 4U);
    for (i32t step = 0;; ++step) {
        const i32t ks = step % kResKvS;
        const u32 tp = as<u32>(step) & 1U;
        bar_wait(&s.kv_full[ks], as<u32>(step / kResKvS) & 1U);
        const u32 grp = s.kv_grp[ks];
        if (grp == 0U) {
            if (elect_one()) {
                bar_wait(&s.tm_empty, tp ^ 1U);
                s.tm_grp = 0U;
                bar_arr(&s.tm_full);
                bar_arr(&s.tm_full);
            }
            return;
        }
        u32 v[4];
#pragma unroll
        for (i32t i = 0; i < 4; ++i)
            v[i] = s.key_sc[ks][(i * 32) + lane];
        __syncwarp();
        rc<uint4*>(s.key_sc[ks])[lane] = make_uint4(v[0], v[1], v[2], v[3]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (elect_one()) {
            bar_wait(&s.tm_empty, tp ^ 1U);
            cuda::ptx::tcgen05_fence_after_thread_sync();
            s.tm_grp = grp;
            s.tm_fk = s.kv_fk[ks];
            for (i32t i = 0; i < 4; ++i)
                rc<int4*>(s.tm_blk)[i] = rc<const int4*>(s.kv_blk[ks])[i];
            bar_arr(&s.tm_full);
            const u32 sa = sfkv + (as<u32>(ks) * 4U);
            cp_scales(sa, s.key_sc[ks]);
            if (__popc(grp) == 1) {
                const i32t r0 = __ffs(i32(grp)) - 1;
                issue_mxf4(tb + (as<u32>(r0) * kHeads), s.keys[ks][0],
                           s.queries[as<ptrdiff_t>(r0) * kHeads],
                           {sa, sfq1 + (as<u32>(r0) * 4U), 1});
            } else {
                issue_mxf4(tb, s.keys[ks][0], s.queries[0], {sa, sfq, qc});
            }
            tc_commit(sm_ptr(&s.tm_full));
            tc_commit(sm_ptr(&s.kv_empty[ks]));
        }
    }
}
__device__ void restr_math(RestrSmem& s, IndexPlan p, GroupSlice gs) {
    const i32t lt = i32(threadIdx.x);
    const i32t cw = p.candidate_count * kCbw;
    const u32 lb = s.tmem + ((as<u32>(lt) / kWarp) << 21);
    i32t vis[kQTile] = {};
    for (i32t q = 0; q < gs.qc; ++q)
        vis[q] = s.vis[q];
    for (i32t step = 0;; ++step) {
        bar_wait(&s.tm_full, as<u32>(step) & 1U);
        const u32 grp = s.tm_grp;
        if (grp == 0U)
            return;
        cuda::ptx::tcgen05_fence_after_thread_sync();
        const i32t blk = s.tm_blk[lt / kCbw];
        const i32t kid = blk >= 0 ? (blk * kCbw) + (lt % kCbw) : -1;
        const i32t key = s.tm_fk + lt;
        const i32t last_q = 31 - __clz(i32(grp));
        for (i32t q = 0; q < gs.qc; ++q) {
            if ((grp & (1U << as<u32>(q))) == 0U)
                continue;
            u32 dots[kHeads];
            cuda::ptx::tcgen05_ld_32x32b(dots, lb + (as<u32>(q) * kHeads));
            cuda::ptx::tcgen05_wait_ld();
            if (q == last_q) {
                cuda::ptx::tcgen05_fence_before_thread_sync();
                bar_arr(&s.tm_empty);
            }
            if (const i32t v = vis[q]; v > 0 && key < cw)
                p.scores[(i64(gs.fq + q) * p.score_stride) + key] =
                    kid >= 0 && kid < v ? reduce_dots_restr(dots, s.w_sc[q]) : -CUDART_INF_F;
        }
    }
}
__global__ __launch_bounds__(kResTh, 2) void restr_score_k(const u32* q, const bf16* w, IndexPlan p,
                                                           RestrLaunch cfg) {
    extern __shared__ uint4 smem_res[];
    auto& s = *rc<RestrSmem*>(smem_res);
    const i32t qg = (p.rows + kQTile - 1) / kQTile;
    const i32t tot = qg * cfg.kt;
    const i32t tb = i32((i64(tot) * blockIdx.x) / gridDim.x);
    const i32t te = i32((i64(tot) * (blockIdx.x + 1)) / gridDim.x);
    const i32t warp = i32(threadIdx.x) / kWarp;
    if (tb >= te)
        return;
    if (warp == 0)
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &s.tmem, kResTmem),
            cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    __syncthreads();
    for (i32t g = tb / cfg.kt; g <= (te - 1) / cfg.kt; ++g) {
        const i32t fq = g * kQTile;
        const GroupSlice gs{
            fq,
            min(kQTile, p.rows - fq),
            max(tb, g * cfg.kt) - (g * cfg.kt),
            min(te, (g + 1) * cfg.kt) - (g * cfg.kt),
        };
        restr_load_grp(s, q, w, p, cfg.sc, gs);
        if (warp < 4)
            restr_math(s, p, gs);
        else if (warp < 8)
            restr_copy(s, p, gs);
        else
            restr_umma(s, gs.qc);
        __syncthreads();
    }
    if (warp == 0)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, s.tmem, kResTmem);
}
struct alignas(512) IndexOps {
    unsigned keys[kTileK][kWords], queries[kQTile * kHeads][kWords], key_sc[kWarp][kScCols],
        q_sc[2][kWarp][4];
    const unsigned* rec[kTileK];
    bf162 w_sc[kQTile][kHeads / 2];
    i32t cands[kQTile][kResBlks];
};
struct ScoreTile {
    i32t first_q, q_cnt, first_k, width;
};
struct MmaTile {
    unsigned tmem;
    u32 bar;
    i32t cnt;
};
struct StoreCtx {
    float sc;
    bool restr;
    i32t key_id;
    u32 q_mask;
};
__device__ i32t idx_for_score(IndexPlan p, i32t row, i32t off) {
    if (p.candidates == nullptr)
        return off;
    const i32t b = p.candidates[(i64(row) * p.candidate_count) + (off / kCbw)];
    const i64t k = (i64(b) * kCbw) + (off % kCbw);
    return b < 0 || k > INT32_MAX ? -1 : i32(k);
}
__device__ i32t stage_keys(IndexOps& t, IndexPlan p, QuerySpan sp, ScoreTile st, i32t q_row) {
    const i32t tid = i32(threadIdx.x);
    const i32t k = st.first_k + tid;
    const i32t key = k < st.width ? idx_for_score(p, q_row, k) : -1;
    const unsigned* r = nullptr;
    unsigned sc = 0x7f7f7f7fU;
    if (key >= 0 && key < sp.global_visible)
        if (const i32t pg = p.pages[i64(sp.page_offset) + (key / p.page_rows)];
            pg >= 0 && (p.physical_page_count <= 0 || pg < p.physical_page_count)) {
            const i64t slot = (i64(pg) * p.page_rows) + (key % p.page_rows);
            if (p.paged64_keys == 0) {
                r = rc<const unsigned*>(p.keys + (slot * index_row_bytes));
                sc = r[kWords];
            } else {
                const auto* blk = rc<const unsigned*>(p.keys + ((slot / 64) * kSpB));
                r = blk + ((slot % 64) * kWords), sc = blk[(64 * i64t{kWords}) + (slot % 64)];
            }
        }
    t.rec[tid] = r, t.key_sc[tid % kWarp][tid / kWarp] = sc, __syncthreads();
    for (i32t row = tid / kWords; row < kTileK; row += kTileK / kWords)
        t.keys[row][swiz_w(as<u32>(row), as<u32>(tid % kWords))] =
            t.rec[row] == nullptr ? 0U : t.rec[row][tid % kWords];
    return r != nullptr ? key : -1;
}
__device__ i32t stage_dense_keys(IndexOps& t, IndexPlan p, QuerySpan sp, ScoreTile st) {
    const i32t tid = i32(threadIdx.x);
    const i32t pg = p.pages[sp.page_offset + (st.first_k / p.page_rows)];
    const bool ok = pg >= 0 && (p.physical_page_count <= 0 || pg < p.physical_page_count);
    const bool valid = ok && st.first_k + tid < st.width;
    const auto* base =
        p.keys + ((((i64(ok ? pg : 0) * p.page_rows) + (st.first_k % p.page_rows)) / 64) * kSpB);
    t.key_sc[tid % kWarp][tid / kWarp] =
        valid ? *rc<const unsigned*>(base + (i64(tid / 64) * kSpB) + kSpV + (i64(tid % 64) * kWb))
              : 0x7f7f7f7fU;
    const u32 vec = as<u32>(tid % kVpr);
    for (i32t row = tid / kVpr; row < kTileK; row += kTileK / kVpr) {
        auto* dst = t.keys[row] + swiz_w(as<u32>(row), vec * 4U);
        const auto off = ((row / 64) * kSpB) + ((((row % 64) * kWords) + i32(vec * 4U)) * kWb);
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::"r"(sm_ptr(dst)),
                     "l"(base + off), "r"(ok && st.first_k + row < st.width ? 16 : 0)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    return valid ? st.first_k + tid : -1;
}
__device__ void stage_queries(IndexOps& t, const unsigned* q, const bf16* w, float sc, ScoreTile st,
                              bool restr) {
    const i32t tid = i32(threadIdx.x);
    const i32t cols = st.q_cnt * kHeads;
    for (i32t i = tid; i < cols; i += kTileK)
        t.q_sc[i / (4 * kWarp)][i % kWarp][(i / kWarp) % 4] =
            q[(i64((st.first_q * kHeads) + i) * (kWords + 1)) + kWords];
    for (i32t row = tid / kWords; row < cols; row += kTileK / kWords)
        t.queries[row][swiz_w(as<u32>(row), as<u32>(tid % kWords))] =
            q[(i64((st.first_q * kHeads) + row) * (kWords + 1)) + (tid % kWords)];
    if (restr && tid < st.q_cnt * (kHeads / 2)) {
        const i32t qr = tid / (kHeads / 2);
        const i32t h2 = tid % (kHeads / 2);
        t.w_sc[qr][h2] = __hmul2(rc<const bf162*>(w + (i64(st.first_q + qr) * kHeads))[h2],
                                 __float2bfloat162_rn(sc));
    }
}
__device__ void multiply(IndexOps& t, MmaTile m, bool copy_q) {
    const unsigned sa = m.tmem + (kQTile * kHeads);
    const unsigned sb = sa + 8;
    cp_scales(sa, t.key_sc);
    if (copy_q) {
        cp_scales(sb, t.q_sc[0]);
        if (m.cnt > 4)
            cp_scales(sb + 4, t.q_sc[1]);
    }
    issue_mxf4(m.tmem, t.keys[0], t.queries[0], {sa, sb, m.cnt}), tc_commit(m.bar);
}
__device__ float reduce_dots(const u32* dots, const bf162* wp, const bf16* rw, float sc,
                             bool restr) {
    if (restr)
        return reduce_dots_restr(dots, wp);
    float s = 0.0F;
#pragma unroll
    for (i32t h = 0; h < kHeads; ++h)
        s = fmaf(fmaxf(__uint_as_float(dots[h]), 0.0F), __bfloat162float(rw[h]), s);
    return s * sc;
}
__device__ void store_scores(const IndexOps& t, const bf16* w, IndexPlan p, u32 tmem, ScoreTile st,
                             StoreCtx ctx) {
    const i32t key = st.first_k + i32(threadIdx.x);
    const u32 lb = tmem + ((threadIdx.x / kWarp) << 21);
    for (i32t q = 0; q < st.q_cnt; ++q) {
        if ((ctx.q_mask & (1U << as<u32>(q))) == 0U)
            continue;
        const i32t row = st.first_q + q;
        const i32t vis = p.spans[row].global_visible;
        const i32t wid = ctx.restr && vis > 0 ? p.candidate_count * kCbw : min(vis, p.score_stride);
        u32 dots[kHeads];
        cuda::ptx::tcgen05_ld_32x32b(dots, lb + (q * kHeads)), cuda::ptx::tcgen05_wait_ld();
        if (key < wid)
            p.scores[(i64(row) * p.score_stride) + key] =
                ctx.key_id >= 0 && ctx.key_id < vis
                    ? reduce_dots(dots, t.w_sc[q], w + (i64(row) * kHeads), ctx.sc, ctx.restr)
                    : -CUDART_INF_F;
    }
}
__device__ __forceinline__ void load_restr_cands(IndexOps& t, IndexPlan p, ScoreTile st) {
    if (st.q_cnt <= 1)
        return;
    if (i32(threadIdx.x) < kResBlks) {
        const i32t bi = (st.first_k / kCbw) + i32(threadIdx.x);
        for (i32t r = 0; r < st.q_cnt; ++r)
            t.cands[r][threadIdx.x] =
                bi < p.candidate_count
                    ? p.candidates[(i64(st.first_q + r) * p.candidate_count) + bi]
                    : -1;
    }
    __syncthreads();
}
template <bool Restr>
__device__ void score_span(IndexOps& t, const u32* q, const bf16* w, IndexPlan p, QuerySpan sp,
                           ScoreTile st, MmaTile m, float sc, bool dense, u32& ph) {
    stage_queries(t, q, w, sc, st, Restr);
    bool first_mma = true;
    for (const auto step = i32(gridDim.x) * kTileK; st.first_k < st.width; st.first_k += step) {
        if constexpr (Restr)
            load_restr_cands(t, p, st);
        for (u32 rem = (1U << as<u32>(st.q_cnt)) - 1U; rem != 0U;) {
            const i32t r0 = __ffs(i32(rem)) - 1;
            const u32 grp = Restr ? match_cands(t.cands, nullptr, {st.q_cnt, rem, r0}) : rem;
            const i32t kid =
                dense ? stage_dense_keys(t, p, sp, st) : stage_keys(t, p, sp, st, st.first_q + r0);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
            if (threadIdx.x == 0)
                multiply(t, m, first_mma);
            first_mma = false;
            asm volatile("{ .reg .pred r;\nW: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
                         "r, [%0], %1;\n@!r bra.uni W; }" ::"r"(m.bar),
                         "r"(ph)
                         : "memory");
            cuda::ptx::tcgen05_fence_after_thread_sync();
            store_scores(t, w, p, m.tmem, st, {sc, Restr, kid, grp});
            __syncthreads(), ph ^= 1U, rem &= ~grp;
        }
    }
}
template <bool Restr>
__global__ __launch_bounds__(kTileK) void packed_score_k(const u32* q, const bf16* w, IndexPlan p,
                                                         float sc) {
    __shared__ IndexOps t;
    __shared__ u64 bar_mem;
    __shared__ u32 tmem;
    const i32t b = i32(blockIdx.y) * kQTile;
    const i32t e = min(p.rows, b + kQTile);
    const i32t fk = i32(blockIdx.x) * kTileK;
    i32t vis = 0;
    for (i32t r = b; r < e; ++r)
        vis = max(vis, p.spans[r].global_visible);
    if (vis == 0 || fk >= (Restr ? p.candidate_count * kCbw : min(vis, p.score_stride)))
        return;
    if (threadIdx.x == 0)
        bar_init(&bar_mem, 1);
    if (threadIdx.x < kWarp)
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &tmem, kTmemCols),
            cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    __syncthreads();
    u32 ph = 0;
    const bool dense =
        !Restr && p.paged64_keys != 0 && (p.page_rows == kTileK || p.page_rows == 2 * kTileK);
    for (i32t f = b; f < e;) {
        QuerySpan sp = p.spans[f];
        i32t n = f + 1;
        while (n < e && p.spans[n].page_offset == sp.page_offset)
            sp.global_visible = max(sp.global_visible, p.spans[n++].global_visible);
        const i32t wid = Restr ? p.candidate_count * kCbw : min(sp.global_visible, p.score_stride);
        if (fk < wid)
            score_span<Restr>(t, q, w, p, sp, {f, n - f, fk, wid}, {tmem, sm_ptr(&bar_mem), n - f},
                              sc, dense, ph);
        f = n;
    }
    if (threadIdx.x < kWarp)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, tmem, kTmemCols);
}
void launch_restr_score_fast(const uint8_t* queries, const void* weights, IndexPlan p, float sc,
                             int32_t qg, int32_t kt, cudaStream_t stream) {
    static std::atomic<u64> res_ready{0};
    int dev = 0;
    int sms = 148;
    as<void>(cudaGetDevice(&dev));
    const u64 bit = dev >= 0 && dev < 64 ? (u64{1} << as<unsigned>(dev)) : 0;
    if (bit == 0 || (res_ready.load(std::memory_order_acquire) & bit) == 0) {
        as<void>(cudaFuncSetAttribute(restr_score_k, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      sizeof(RestrSmem)));
        if (bit != 0)
            res_ready.fetch_or(bit, std::memory_order_release);
    }
    as<void>(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    restr_score_k<<<std::min(qg * kt, std::max(1, sms * 2)), kResTh, sizeof(RestrSmem), stream>>>(
        rc<const u32*>(queries), as<const bf16*>(weights), p, {sc, kt});
}
}
void launch_mxfp4_score(const uint8_t* queries, const void* weights, IndexPlan p, float sc,
                        cudaStream_t stream) {
    const u32* q = rc<const u32*>(queries);
    const bf16* w = as<const bf16*>(weights);
    const i32t qg = (p.rows + kQTile - 1) / kQTile;
    if (p.candidates != nullptr) {
        const i32t kt = std::max(1, ((p.candidate_count * kCbw) + kTileK - 1) / kTileK);
        if (p.paged64_keys != 0 && (p.page_rows % index_subpage_rows) == 0) {
            launch_restr_score_fast(queries, weights, p, sc, qg, kt, stream);
            return;
        }
        packed_score_k<true>
            <<<dim3(std::min(kt, std::max(1, 296 / qg)), qg), kTileK, 0, stream>>>(q, w, p, sc);
        return;
    }
    const i32t blk = std::min((p.score_stride + kTileK - 1) / kTileK, kWideWorkers);
    packed_score_k<false><<<dim3(blk, qg), kTileK, 0, stream>>>(q, w, p, sc);
}
}
