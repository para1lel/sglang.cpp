#include "sglang/ops_deepseek_v41/detail/internal.h"
#include <atomic>
#include <climits>
#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>
namespace sglang::deepseek_v41::detail {
namespace {
namespace cg = cooperative_groups;
using u32 = uint32_t;
using i32t = int32_t;
using i64t = int64_t;
constexpr i32t kThr = 512, kThr2 = kThr * 2, kThr3 = kThr * 3, kWarps = kThr / 32, kBins = 512,
               kMaxKeep = 2048, kSmallKeep = 512;
constexpr u32 kThrU = 512U, kWarpsU = 16U, kFull = 0xffffffffU, kZeroKey = 0x80000000U,
              kGapKey = 0x7fffffffU, kNoDigit = 512U;
struct StreamView {
    const float* sc;
    i32t wid, cnt;
    bool blk, aln;
};
struct ElemRange {
    i32t beg, end;
};
struct RadixCfg {
    i32t off, n, keep, max_out;
};
struct TieCfg {
    i32t n;
    u32 key_thr, val, pass;
};
struct PruneCfg {
    i32t keep;
    u32 max_idx;
    bool exact;
};
struct PushBase {
    i32t idx;
    float thr_f;
};
struct CandItem {
    float s;
    i32t idx;
    bool pass;
};
struct WarpQuad {
    float4 f0, f1, f2, f3;
};
struct MergeStep {
    u32 n, len, step;
};
struct MergeSpec {
    i32t src_rank, keep;
    u32 max_idx;
    bool exact;
};
struct RadixKeyRes {
    u32 pfx;
    i32t rem, eq;
    bool approx;
};
struct WarpDir {
    u32 lane, st0;
    bool a0, a1;
};
template <i32t Cap, i32t TmpCap> struct StreamSmem {
    u32 cand_k[Cap];
    i32t cand_i[Cap];
    u32 tmp_k[TmpCap];
    i32t tmp_i[TmpCap];
    i32t hist[kBins];
    i32t warp_s[kWarps];
    i32t buf_n, cut_rem, cut_eq, emit_n;
    u32 cut_digit;
};
__device__ __forceinline__ u32 ord_key(float s) {
    u32 b = __float_as_uint(s);
    b = b == kZeroKey ? 0U : b;
    return b ^ ((b >> 31U) != 0U ? kFull : kZeroKey);
}
__device__ __forceinline__ float key_to_float(u32 k) {
    k = k == kGapKey ? kGapKey - 1U : k;
    return __uint_as_float(k ^ ((k & kZeroKey) != 0U ? kZeroKey : kFull));
}
__device__ __forceinline__ float4 neg_inf4() {
    return make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
}
__device__ __forceinline__ float max4f(float4 a) {
    return fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w));
}
__device__ __forceinline__ float4 ldg_stream4(const float4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float4 v{};
    asm("ld.global.nc.L1::evict_first.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}
__device__ __forceinline__ float block_score_full(const float4* v4, i32t i) {
    const i64t o = i64t{i} * 2;
    return fmaxf(max4f(ldg_stream4(v4 + o)), max4f(ldg_stream4(v4 + o + 1)));
}
__device__ __forceinline__ float block_score(StreamView v, i32t i) {
    const i32t f = i * candidate_block_width;
    const i32t e = min(f + candidate_block_width, v.wid);
    float m{};
    if (v.aln && f + candidate_block_width <= v.wid) {
        m = block_score_full(reinterpret_cast<const float4*>(v.sc), i);
    } else {
        m = __ldg(v.sc + f);
        for (i32t j = f + 1; j < e; ++j)
            m = fmaxf(m, __ldg(v.sc + j));
    }
    return e == v.wid && m > -CUDART_INF_F ? CUDART_INF_F : m;
}
__device__ __forceinline__ i32t warp_incl_sum(i32t v) {
    const u32 lane = static_cast<u32>(threadIdx.x) & 31U;
#pragma unroll
    for (u32 d = 1U; d < 32U; d <<= 1U) {
        const i32t o = __shfl_up_sync(kFull, v, static_cast<int>(d));
        if (lane >= d)
            v += o;
    }
    return v;
}
__device__ __forceinline__ i32t warp_sum_down(i32t v) {
#pragma unroll
    for (u32 d = 16U; d > 0U; d >>= 1U)
        v += __shfl_down_sync(kFull, v, static_cast<int>(d));
    return v;
}
__device__ __forceinline__ void warp_hist_add(i32t* hist, u32 d) {
    const u32 lane = static_cast<u32>(threadIdx.x) & 31U;
    if (__any_sync(kFull, static_cast<int>(d != kNoDigit)) != 0) {
        const u32 m = __match_any_sync(kFull, d);
        if (d != kNoDigit && static_cast<int>(lane) == __ffs(static_cast<int>(m)) - 1)
            atomicAdd(hist + d, __popc(m));
    }
}
template <i32t Cap, i32t TmpCap, bool Desc>
__device__ void pick_digit(StreamSmem<Cap, TmpCap>& sh, i32t rem) {
    const auto t = static_cast<u32>(threadIdx.x);
    const u32 lane = t & 31U;
    const u32 warp = t >> 5U;
    const u32 bin = Desc ? (static_cast<u32>(kBins - 1) - t) : t;
    const i32t v = sh.hist[bin];
    const i32t wv = warp_incl_sum(v);
    if (lane == 31U)
        sh.warp_s[warp] = wv;
    __syncthreads();
    i32t woff = 0;
#pragma unroll
    for (u32 w = 0U; w < kWarpsU; ++w)
        if (w < warp)
            woff += sh.warp_s[w];
    const i32t pfx_incl = woff + wv;
    const i32t pfx_excl = pfx_incl - v;
    if (pfx_incl >= rem && pfx_excl < rem)
        sh.cut_digit = bin, sh.cut_rem = rem - pfx_excl, sh.cut_eq = v;
    __syncthreads();
}
template <i32t Cap, i32t TmpCap>
__device__ RadixKeyRes radix_select_key(StreamSmem<Cap, TmpCap>& sh, RadixCfg rc) {
    const auto t = static_cast<i32t>(threadIdx.x);
    u32 pfx = 0U;
    i32t rem = rc.keep;
    for (u32 pass = 0U; pass < 4U; ++pass) {
        const u32 sf = pass == 3U ? 0U : (23U - (pass * 9U));
        const u32 mask = pass == 0U ? 0U : (kFull << (32U - (pass * 9U)));
        const u32 nbins = pass == 3U ? 32U : 512U;
        sh.hist[t] = 0;
        __syncthreads();
        for (i32t base = 0; base < rc.n; base += kThr) {
            const i32t i = base + t;
            u32 d = kNoDigit;
            if (i < rc.n) {
                const u32 k = sh.cand_k[rc.off + i];
                if ((k & mask) == pfx)
                    d = (k >> sf) & (nbins - 1U);
            }
            warp_hist_add(sh.hist, d);
        }
        __syncthreads();
        pick_digit<Cap, TmpCap, true>(sh, rem);
        pfx |= sh.cut_digit << sf;
        rem = sh.cut_rem;
        if (pass < 3U && rc.keep - rem + sh.cut_eq <= rc.max_out)
            return {pfx, rem, sh.cut_eq, true};
    }
    return {pfx, rem, sh.cut_eq, false};
}
template <i32t Cap, i32t TmpCap>
__device__ void tie_pass_hist(StreamSmem<Cap, TmpCap>& sh, TieCfg tc) {
    const auto t = static_cast<i32t>(threadIdx.x);
    const u32 sf = (3U - tc.pass) * 9U;
    const u32 mask = tc.pass == 0U ? 0U : (kFull << (sf + 9U));
    const u32 nbins = tc.pass == 0U ? 32U : 512U;
    sh.hist[t] = 0;
    __syncthreads();
    for (i32t base = 0; base < tc.n; base += kThr) {
        const i32t i = base + t;
        u32 d = kNoDigit;
        if (i < tc.n && sh.cand_k[i] == tc.key_thr) {
            const auto id = static_cast<u32>(sh.cand_i[i]);
            if ((id & mask) == tc.val)
                d = (id >> sf) & (nbins - 1U);
        }
        warp_hist_add(sh.hist, d);
    }
    __syncthreads();
}
template <i32t Cap, i32t TmpCap>
__device__ u32 radix_select_tie_idx(StreamSmem<Cap, TmpCap>& sh, TieCfg tc, i32t irem) {
    u32 ipfx = 0U;
    const u32 p0 = static_cast<u32>(tc.val < (1U << 27U)) + static_cast<u32>(tc.val < (1U << 18U));
    for (u32 pass = p0; pass < 4U; ++pass) {
        const u32 sf = (3U - pass) * 9U;
        tie_pass_hist(sh, {tc.n, tc.key_thr, ipfx, pass});
        pick_digit<Cap, TmpCap, false>(sh, irem);
        ipfx |= sh.cut_digit << sf;
        irem = sh.cut_rem;
        if (sh.cut_eq == irem)
            return ipfx | (sf == 0U ? 0U : ((1U << sf) - 1U));
    }
    return ipfx;
}
template <i32t Cap, i32t TmpCap>
__device__ void compact_kept(StreamSmem<Cap, TmpCap>& sh, TieCfg tc, bool need_ties) {
    const auto t = static_cast<i32t>(threadIdx.x);
    const u32 lane = static_cast<u32>(t) & 31U;
    const u32 earlier = (1U << lane) - 1U;
    if (t == 0)
        sh.emit_n = 0;
    __syncthreads();
    for (i32t base = 0; base < tc.n; base += kThr) {
        const i32t i = base + t;
        bool take = false;
        u32 k = 0U;
        i32t id = 0;
        if (i < tc.n) {
            k = sh.cand_k[i], id = sh.cand_i[i];
            take = need_ties
                       ? (k > tc.key_thr || (k == tc.key_thr && static_cast<u32>(id) <= tc.val))
                       : (k >= tc.key_thr);
        }
        const u32 m = __ballot_sync(kFull, static_cast<int>(take));
        if (m != 0U) {
            i32t wbase = 0;
            if (lane == 0U)
                wbase = atomicAdd(&sh.emit_n, __popc(m));
            wbase = __shfl_sync(kFull, wbase, 0);
            if (take) {
                const i32t dst = wbase + __popc(m & earlier);
                if (dst < TmpCap)
                    sh.tmp_k[dst] = k, sh.tmp_i[dst] = id;
            }
        }
    }
    __syncthreads();
}
template <i32t Cap, i32t TmpCap> __device__ void copy_tmp_back(StreamSmem<Cap, TmpCap>& sh) {
    const auto t = static_cast<u32>(threadIdx.x);
    const auto out_n = static_cast<u32>(min(TmpCap, max(0, sh.emit_n)));
    for (u32 i = t; i < out_n; i += kThrU)
        sh.cand_k[i] = sh.tmp_k[i], sh.cand_i[i] = sh.tmp_i[i];
    if (t == 0U)
        sh.buf_n = static_cast<i32t>(out_n);
}
template <i32t Cap, i32t TmpCap>
__device__ __noinline__ float prune_to_keep(StreamSmem<Cap, TmpCap>& sh, PruneCfg pc) {
    const i32t n = sh.buf_n;
    const RadixKeyRes rk = radix_select_key(sh, {0, n, pc.keep, pc.exact ? pc.keep : TmpCap});
    u32 idx_thr = kFull;
    const bool need_ties = !rk.approx && rk.eq > rk.rem;
    if (need_ties)
        idx_thr = radix_select_tie_idx(sh, {n, rk.pfx, pc.max_idx, 0U}, rk.rem);
    compact_kept(sh, {n, rk.pfx, idx_thr, 0U}, need_ties);
    copy_tmp_back(sh);
    const u32 cut_thr = rk.approx && rk.pfx > 0U ? rk.pfx - 1U : rk.pfx;
    __syncthreads();
    return key_to_float(cut_thr);
}
__device__ __forceinline__ u32 mask4(float4 f, float thr_f) {
    return static_cast<u32>(f.x > thr_f) | (static_cast<u32>(f.y > thr_f) << 1U) |
           (static_cast<u32>(f.z > thr_f) << 2U) | (static_cast<u32>(f.w > thr_f) << 3U);
}
template <i32t Cap, i32t TmpCap>
__device__ __forceinline__ void write4_masked(StreamSmem<Cap, TmpCap>& sh, float4 f, i32t i0,
                                              i32t& p, u32 m) {
    const float fs[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
    for (i32t j = 0; j < 4; ++j)
        if ((m & (1U << static_cast<u32>(j))) != 0U)
            sh.cand_k[p] = ord_key(fs[j]), sh.cand_i[p++] = i0 + j;
}
template <i32t Cap, i32t TmpCap>
__device__ __forceinline__ i32t warp_alloc_buf(StreamSmem<Cap, TmpCap>& sh, i32t wtot) {
    i32t wbase = 0;
    if ((static_cast<u32>(threadIdx.x) & 31U) == 0U)
        wbase = atomicAdd(&sh.buf_n, wtot);
    return __shfl_sync(kFull, wbase, 0);
}
template <i32t Cap, i32t TmpCap>
__device__ __forceinline__ void push_warp16(StreamSmem<Cap, TmpCap>& sh, WarpQuad q, PushBase pb) {
    const u32 bm0 = mask4(q.f0, pb.thr_f);
    const u32 bm1 = mask4(q.f1, pb.thr_f);
    const u32 bm2 = mask4(q.f2, pb.thr_f);
    const u32 bm3 = mask4(q.f3, pb.thr_f);
    const u32 bmask = bm0 | (bm1 << 4U) | (bm2 << 8U) | (bm3 << 12U);
    const i32t c = __popc(bmask);
    const i32t off = warp_incl_sum(c);
    const i32t wtot = __shfl_sync(kFull, off, 31);
    const i32t wbase = warp_alloc_buf(sh, wtot);
    if (bmask == 0U || wbase + wtot > Cap)
        return;
    i32t p = wbase + off - c;
    if (bm0 != 0U)
        write4_masked(sh, q.f0, pb.idx * 4, p, bm0);
    if (bm1 != 0U)
        write4_masked(sh, q.f1, (pb.idx + kThr) * 4, p, bm1);
    if (bm2 != 0U)
        write4_masked(sh, q.f2, (pb.idx + kThr2) * 4, p, bm2);
    if (bm3 != 0U)
        write4_masked(sh, q.f3, (pb.idx + kThr3) * 4, p, bm3);
}
template <i32t Cap, i32t TmpCap>
__device__ __forceinline__ void push_warp4_ballot(StreamSmem<Cap, TmpCap>& sh, float4 f,
                                                  PushBase pb) {
    const u32 bm = mask4(f, pb.thr_f);
    const i32t c = __popc(bm);
    const i32t off = warp_incl_sum(c);
    const i32t wtot = __shfl_sync(kFull, off, 31);
    const i32t wbase = warp_alloc_buf(sh, wtot);
    if (bm == 0U || wbase + wtot > Cap)
        return;
    i32t p = wbase + off - c;
    write4_masked(sh, f, pb.idx, p, bm);
}
template <i32t Cap, i32t TmpCap>
__device__ __forceinline__ void push_warp4_blk(StreamSmem<Cap, TmpCap>& sh, float4 q, PushBase pb) {
    const u32 lane = static_cast<u32>(threadIdx.x) & 31U;
    const float ms[4] = {q.x, q.y, q.z, q.w};
    u32 bm[4];
    i32t cs[4];
    i32t wtot = 0;
#pragma unroll
    for (i32t u = 0; u < 4; ++u) {
        bm[u] = __ballot_sync(kFull, static_cast<int>(ms[u] > pb.thr_f));
        cs[u] = wtot;
        wtot += __popc(bm[u]);
    }
    if (wtot == 0)
        return;
    const i32t wbase = warp_alloc_buf(sh, wtot);
    if (wbase + wtot > Cap)
        return;
    const u32 earlier = (1U << lane) - 1U;
#pragma unroll
    for (i32t u = 0; u < 4; ++u) {
        if (ms[u] > pb.thr_f) {
            const i32t p = wbase + cs[u] + __popc(bm[u] & earlier);
            sh.cand_k[p] = ord_key(ms[u]), sh.cand_i[p] = pb.idx + (u * kThr);
        }
    }
}
template <i32t Cap, i32t TmpCap>
__device__ __forceinline__ void push_warp1_guarded(StreamSmem<Cap, TmpCap>& sh, CandItem ci) {
    const u32 lane = static_cast<u32>(threadIdx.x) & 31U;
    const u32 m = __ballot_sync(kFull, static_cast<int>(ci.pass));
    if (m != 0U) {
        const i32t wtot = __popc(m);
        const i32t wbase = warp_alloc_buf(sh, wtot);
        if (wbase + wtot <= Cap && ci.pass) {
            const i32t pos = wbase + __popc(m & ((1U << lane) - 1U));
            sh.cand_k[pos] = ord_key(ci.s), sh.cand_i[pos] = ci.idx;
        }
    }
}
template <i32t Cap, i32t TmpCap>
__device__ __noinline__ void replay_vec4_safe(StreamSmem<Cap, TmpCap>& sh, const float4* v4,
                                              ElemRange rng4, PruneCfg pc, float& thr_f) {
    const auto t = static_cast<i32t>(threadIdx.x);
    for (i32t base4 = rng4.beg; base4 < rng4.end; base4 += kThr) {
        if (thr_f == CUDART_INF_F)
            break;
        const i32t cur_n = sh.buf_n;
        __syncthreads();
        if (cur_n > Cap - (kThr * 4))
            thr_f = prune_to_keep(sh, {pc.keep, pc.max_idx, true});
        const i32t idx = base4 + t;
        const float4 f = idx < rng4.end ? __ldg(v4 + idx) : neg_inf4();
        if (__any_sync(kFull, static_cast<int>(max4f(f) > thr_f)) != 0)
            push_warp4_ballot(sh, f, {idx * 4, thr_f});
        __syncthreads();
    }
}
template <bool WriteIdx, i32t Cap, i32t TmpCap>
__device__ __forceinline__ i32t store_vec4_init(StreamSmem<Cap, TmpCap>& sh, float4 f,
                                                ElemRange loc) {
    const float fs[4] = {f.x, f.y, f.z, f.w};
    i32t vc = 0;
#pragma unroll
    for (i32t j = 0; j < 4; ++j) {
        const bool ok = fs[j] > -CUDART_INF_F;
        sh.cand_k[loc.beg + j] = ok ? ord_key(fs[j]) : 0U;
        if constexpr (WriteIdx)
            sh.cand_i[loc.beg + j] = loc.end + j;
        vc += static_cast<i32t>(ok);
    }
    return vc;
}
template <i32t Cap, i32t TmpCap>
__device__ i32t finish_chunk0(StreamSmem<Cap, TmpCap>& sh, i32t n, PruneCfg pc, i32t vc,
                              float& thr_f) {
    const auto t = static_cast<i32t>(threadIdx.x);
    vc = warp_sum_down(vc);
    if ((static_cast<u32>(t) & 31U) == 0U && vc > 0)
        atomicAdd(&sh.emit_n, vc);
    if (t == 0)
        sh.buf_n = n;
    __syncthreads();
    const i32t tot_v = sh.emit_n;
    __syncthreads();
    if (tot_v > pc.keep) {
        thr_f = prune_to_keep(sh, {pc.keep, pc.max_idx, false});
        return sh.buf_n;
    }
    if (tot_v < n) {
        compact_kept(sh, {n, 1U, kFull, 0U}, false);
        copy_tmp_back(sh);
        __syncthreads();
    }
    return tot_v;
}
template <i32t Cap, i32t TmpCap>
__device__ i32t fill_chunk0_vec4(StreamSmem<Cap, TmpCap>& sh, const float4* v4, ElemRange rng4,
                                 PruneCfg pc, float& thr_f) {
    const auto t = static_cast<i32t>(threadIdx.x);
    const i32t n4 = rng4.end - rng4.beg;
    if (t == 0)
        sh.emit_n = 0;
    __syncthreads();
    i32t vc = 0;
    for (i32t o4 = t; o4 < n4; o4 += kThr)
        vc += store_vec4_init<true>(sh, __ldg(v4 + rng4.beg + o4), {o4 * 4, (rng4.beg + o4) * 4});
    return finish_chunk0(sh, n4 * 4, pc, vc, thr_f);
}
template <i32t Cap, i32t TmpCap>
__device__ __noinline__ void lazy_tail_peek_vec4(StreamSmem<Cap, TmpCap>& sh, const float4* v4,
                                                 RadixCfg rc, float& thr_f) {
    const i32t peek4 = min((Cap - rc.off) / 4, kThr);
    const i32t n = peek4 * 4;
    if (n <= rc.keep || rc.n < peek4)
        return;
    const auto t = static_cast<i32t>(threadIdx.x);
    const i32t pb4 = rc.n - peek4;
    if (t == 0)
        sh.emit_n = 0;
    __syncthreads();
    i32t vc = 0;
    for (i32t o4 = t; o4 < peek4; o4 += kThr)
        vc += store_vec4_init<false>(sh, ldg_stream4(v4 + pb4 + o4), {rc.off + (o4 * 4), 0});
    vc = warp_sum_down(vc);
    if ((static_cast<u32>(t) & 31U) == 0U && vc > 0)
        atomicAdd(&sh.emit_n, vc);
    __syncthreads();
    const i32t tot_v = sh.emit_n;
    __syncthreads();
    if (tot_v > rc.keep) {
        const RadixKeyRes rk = radix_select_key(sh, {rc.off, n, rc.keep, rc.keep});
        thr_f = fmaxf(thr_f, key_to_float(rk.pfx > 0U ? rk.pfx - 1U : 0U));
    }
}
template <i32t Cap, i32t TmpCap>
__device__ void scan_vec4_chunk(StreamSmem<Cap, TmpCap>& sh, const float4* v4, ElemRange rng4,
                                float thr_f) {
    constexpr i32t kStep4 = kThr * 4;
    const auto t = static_cast<i32t>(threadIdx.x);
    i32t pos4 = rng4.beg;
    for (; pos4 + kStep4 <= rng4.end; pos4 += kStep4) {
        const float4 f0 = ldg_stream4(v4 + pos4 + t);
        const float4 f1 = ldg_stream4(v4 + pos4 + kThr + t);
        const float4 f2 = ldg_stream4(v4 + pos4 + kThr2 + t);
        const float4 f3 = ldg_stream4(v4 + pos4 + kThr3 + t);
        const float mx = fmaxf(fmaxf(max4f(f0), max4f(f1)), fmaxf(max4f(f2), max4f(f3)));
        if (__any_sync(kFull, static_cast<int>(mx > thr_f)) != 0)
            push_warp16(sh, {f0, f1, f2, f3}, {pos4 + t, thr_f});
    }
    for (; pos4 < rng4.end; pos4 += kThr) {
        const i32t idx = pos4 + t;
        const float4 f = idx < rng4.end ? __ldg(v4 + idx) : neg_inf4();
        if (__any_sync(kFull, static_cast<int>(max4f(f) > thr_f)) != 0)
            push_warp4_ballot(sh, f, {idx * 4, thr_f});
    }
}
template <i32t Cap, i32t TmpCap>
__device__ void scan_vec4_tail(StreamSmem<Cap, TmpCap>& sh, StreamView v, ElemRange rng,
                               PruneCfg pc, float& thr_f) {
    if (rng.beg >= rng.end || thr_f == CUDART_INF_F)
        return;
    const auto t = static_cast<i32t>(threadIdx.x);
    const i32t cur_n = sh.buf_n;
    __syncthreads();
    if (cur_n > Cap - 4)
        thr_f = prune_to_keep(sh, {pc.keep, pc.max_idx, true});
    const i32t i = rng.beg + t;
    const float s = i < rng.end ? __ldg(v.sc + i) : -CUDART_INF_F;
    push_warp1_guarded(sh, {s, i, i < rng.end && s > thr_f});
    __syncthreads();
}
template <i32t Cap, i32t TmpCap>
__device__ void scan_vec4_range(StreamSmem<Cap, TmpCap>& sh, StreamView v, ElemRange rng, i32t keep,
                                float& thr_f) {
    constexpr i32t kStep4 = kThr * 4;
    const auto t = static_cast<i32t>(threadIdx.x);
    const PruneCfg pc{keep, static_cast<u32>(max(0, v.cnt - 1)), false};
    const auto* v4 = reinterpret_cast<const float4*>(v.sc);
    const i32t e4 = rng.end / 4;
    i32t c4 = rng.beg / 4;
    i32t saved_n = 0;
    if (c4 < e4) {
        const i32t ce4 = min(c4 + (Cap / 4), e4);
        saved_n = fill_chunk0_vec4(sh, v4, {c4, ce4}, pc, thr_f);
        __syncthreads();
        c4 = ce4;
    }
    i32t csz = kStep4 * 2;
    bool peeked = false;
    while (c4 < e4 && thr_f < CUDART_INF_F) {
        const i32t ce4 = min(c4 + csz, e4);
        csz = min(kStep4 * 16, csz * 4);
        scan_vec4_chunk(sh, v4, {c4, ce4}, thr_f);
        __syncthreads();
        const i32t cur_n = sh.buf_n;
        __syncthreads();
        if (cur_n > Cap) {
            if (t == 0)
                sh.buf_n = saved_n;
            __syncthreads();
            if (saved_n > keep) {
                thr_f = prune_to_keep(sh, {keep, pc.max_idx, true});
                saved_n = keep;
            }
            if (!peeked && e4 - c4 > kThr) {
                lazy_tail_peek_vec4(sh, v4, {saved_n, e4, keep, keep}, thr_f);
                peeked = true;
            }
            replay_vec4_safe(sh, v4, {c4, ce4}, pc, thr_f);
            saved_n = sh.buf_n;
            __syncthreads();
        } else if (cur_n > keep && (cur_n > (Cap / 2) || ce4 < e4)) {
            thr_f = prune_to_keep(sh, pc);
            saved_n = sh.buf_n;
            __syncthreads();
        } else {
            saved_n = cur_n;
        }
        c4 = ce4;
    }
    scan_vec4_tail(sh, v, {e4 * 4, rng.end}, pc, thr_f);
}
template <i32t Cap, i32t TmpCap>
__device__ __noinline__ void replay_blk_safe(StreamSmem<Cap, TmpCap>& sh, StreamView v,
                                             ElemRange rng, PruneCfg pc, float& thr_f) {
    const auto t = static_cast<i32t>(threadIdx.x);
    for (i32t base = rng.beg; base < rng.end; base += kThr) {
        if (thr_f == CUDART_INF_F)
            break;
        const i32t cur_n = sh.buf_n;
        __syncthreads();
        if (cur_n > Cap - kThr)
            thr_f = prune_to_keep(sh, {pc.keep, pc.max_idx, true});
        const i32t i = base + t;
        const float s = i < rng.end ? block_score(v, i) : -CUDART_INF_F;
        push_warp1_guarded(sh, {s, i, i < rng.end && s > thr_f});
        __syncthreads();
    }
}
template <i32t Cap, i32t TmpCap>
__device__ i32t fill_chunk0_blk(StreamSmem<Cap, TmpCap>& sh, StreamView v, ElemRange rng,
                                PruneCfg pc, float& thr_f) {
    const auto t = static_cast<i32t>(threadIdx.x);
    const i32t n = rng.end - rng.beg;
    const auto* v4 = reinterpret_cast<const float4*>(v.sc);
    if (t == 0)
        sh.emit_n = 0;
    __syncthreads();
    i32t vc = 0;
    for (i32t o = t; o < n; o += kThr) {
        const i32t gi = rng.beg + o;
        const float s = v.aln ? block_score_full(v4, gi) : block_score(v, gi);
        const bool ok = s > -CUDART_INF_F;
        sh.cand_k[o] = ok ? ord_key(s) : 0U, sh.cand_i[o] = gi;
        vc += static_cast<i32t>(ok);
    }
    return finish_chunk0(sh, n, pc, vc, thr_f);
}
template <i32t Cap, i32t TmpCap>
__device__ void scan_blk_chunk(StreamSmem<Cap, TmpCap>& sh, StreamView v, ElemRange rng,
                               float thr_f) {
    constexpr i32t kStep = kThr * 4;
    const auto t = static_cast<i32t>(threadIdx.x);
    const auto* v4 = reinterpret_cast<const float4*>(v.sc);
    i32t pos = rng.beg;
    if (v.aln) {
        for (; pos + kStep <= rng.end; pos += kStep) {
            const float4 q = make_float4(
                block_score_full(v4, pos + t), block_score_full(v4, pos + kThr + t),
                block_score_full(v4, pos + kThr2 + t), block_score_full(v4, pos + kThr3 + t));
            if (__any_sync(kFull, static_cast<int>(max4f(q) > thr_f)) != 0)
                push_warp4_blk(sh, q, {pos + t, thr_f});
        }
    }
    for (; pos < rng.end; pos += kThr) {
        const i32t i = pos + t;
        const float s = i < rng.end ? block_score(v, i) : -CUDART_INF_F;
        push_warp1_guarded(sh, {s, i, i < rng.end && s > thr_f});
    }
}
template <i32t Cap, i32t TmpCap>
__device__ void scan_blk_range(StreamSmem<Cap, TmpCap>& sh, StreamView v, ElemRange rng, i32t keep,
                               float& thr_f) {
    constexpr i32t kStep = kThr * 4;
    const auto t = static_cast<i32t>(threadIdx.x);
    const PruneCfg pc{keep, static_cast<u32>(max(0, v.cnt - 1)), false};
    const i32t fast_end = min(rng.end, max(0, v.cnt - 1));
    i32t cb = rng.beg;
    i32t saved_n = 0;
    if (cb < fast_end) {
        const i32t ce = min(cb + Cap, fast_end);
        saved_n = fill_chunk0_blk(sh, v, {cb, ce}, pc, thr_f);
        __syncthreads();
        cb = ce;
    }
    i32t csz = kStep * 4;
    while (cb < fast_end && thr_f < CUDART_INF_F) {
        const i32t ce = min(cb + csz, fast_end);
        csz = min(kStep * 16, csz * 2);
        scan_blk_chunk(sh, v, {cb, ce}, thr_f);
        __syncthreads();
        const i32t cur_n = sh.buf_n;
        __syncthreads();
        if (cur_n > Cap) {
            if (t == 0)
                sh.buf_n = saved_n;
            __syncthreads();
            if (saved_n > keep)
                thr_f = prune_to_keep(sh, {keep, pc.max_idx, true});
            replay_blk_safe(sh, v, {cb, ce}, pc, thr_f);
            saved_n = sh.buf_n;
            __syncthreads();
        } else if (cur_n > keep && (cur_n > (Cap * 2) / 3 || ce < fast_end)) {
            thr_f = prune_to_keep(sh, pc);
            saved_n = sh.buf_n;
            __syncthreads();
        } else {
            saved_n = cur_n;
        }
        cb = ce;
    }
    if (fast_end < rng.end && thr_f < CUDART_INF_F) {
        const i32t cur_n = sh.buf_n;
        __syncthreads();
        if (cur_n >= Cap)
            thr_f = prune_to_keep(sh, {keep, pc.max_idx, true});
        if (t == 0) {
            const float s = block_score(v, fast_end);
            if (s > thr_f) {
                const i32t pos = sh.buf_n++;
                sh.cand_k[pos] = ord_key(s), sh.cand_i[pos] = fast_end;
            }
        }
        __syncthreads();
    }
}
template <i32t Cap, i32t TmpCap>
__device__ __noinline__ void scan_scalar_range(StreamSmem<Cap, TmpCap>& sh, StreamView v,
                                               ElemRange rng, i32t keep, float& thr_f) {
    constexpr i32t kTile = kThr * 4;
    const auto t = static_cast<i32t>(threadIdx.x);
    const auto max_idx = static_cast<u32>(max(0, v.cnt - 1));
    for (i32t base = rng.beg; base < rng.end; base += kTile) {
        if (thr_f == CUDART_INF_F)
            break;
        const i32t cur_n = sh.buf_n;
        __syncthreads();
        if (cur_n > Cap - kTile)
            thr_f = prune_to_keep(sh, {keep, max_idx, true});
        for (i32t u = 0; u < 4; ++u) {
            const i32t i = base + (u * kThr) + t;
            const float s = i < rng.end ? __ldg(v.sc + i) : -CUDART_INF_F;
            push_warp1_guarded(sh, {s, i, i < rng.end && s > thr_f});
        }
        __syncthreads();
    }
}
template <bool Blk, i32t Cap, i32t TmpCap>
__device__ void scan_range_topk(StreamSmem<Cap, TmpCap>& sh, StreamView v, ElemRange rng, i32t keep,
                                bool final_exact) {
    if (threadIdx.x == 0U)
        sh.buf_n = 0;
    __syncthreads();
    if (rng.beg >= rng.end)
        return;
    float thr_f = -CUDART_INF_F;
    if constexpr (Blk) {
        scan_blk_range(sh, v, rng, keep, thr_f);
    } else if (v.aln && (static_cast<u32>(rng.beg) & 3U) == 0U) {
        scan_vec4_range(sh, v, rng, keep, thr_f);
    } else {
        scan_scalar_range(sh, v, rng, keep, thr_f);
    }
    if (sh.buf_n > (final_exact ? keep : TmpCap))
        prune_to_keep(sh, {keep, static_cast<u32>(max(0, v.cnt - 1)), final_exact});
}
__device__ __forceinline__ void bitonic_warp(i32t& v0, i32t& v1, WarpDir wd) {
    for (u32 step = wd.st0; step > 0U; step /= 2U) {
        const i32t o0 = __shfl_xor_sync(kFull, v0, static_cast<int>(step));
        const i32t o1 = __shfl_xor_sync(kFull, v1, static_cast<int>(step));
        const bool lo = (wd.lane & step) == 0U;
        v0 = (lo == wd.a0) ? min(v0, o0) : max(v0, o0);
        v1 = (lo == wd.a1) ? min(v1, o1) : max(v1, o1);
    }
}
__device__ void sort_small32(const i32t* arr, u32 n, i32t* out) {
    const auto t = static_cast<u32>(threadIdx.x);
    if (t >= 32U)
        return;
    i32t v = t < n ? arr[t] : INT32_MAX;
    for (u32 len = 2U; len <= n; len *= 2U) {
        const bool asc = (t & len) == 0U;
        for (u32 step = len / 2U; step > 0U; step /= 2U) {
            const i32t o = __shfl_xor_sync(kFull, v, static_cast<int>(step));
            const bool lo = (t & step) == 0U;
            v = (lo == asc) ? min(v, o) : max(v, o);
        }
    }
    if (t < n)
        out[t] = v == INT32_MAX ? -1 : v;
}
__device__ __forceinline__ void finish_chunk64(i32t* arr, u32 base, bool asc, i32t v0, i32t v1) {
    const u32 lane = static_cast<u32>(threadIdx.x) & 31U;
    i32t a = asc ? min(v0, v1) : max(v0, v1);
    i32t b = asc ? max(v0, v1) : min(v0, v1);
    bitonic_warp(a, b, {lane, 16U, asc, asc});
    arr[base + lane] = a, arr[base + 32U + lane] = b;
}
__device__ void sort_chunks64_init(i32t* arr, u32 nchunks) {
    const auto t = static_cast<u32>(threadIdx.x);
    const u32 lane = t & 31U;
    const u32 warp = t >> 5U;
    for (u32 c = warp; c < nchunks; c += kWarpsU) {
        const u32 base = c * 64U;
        i32t v0 = arr[base + lane];
        i32t v1 = arr[base + 32U + lane];
        for (u32 len = 2U; len <= 32U; len *= 2U)
            bitonic_warp(v0, v1, {lane, len / 2U, (lane & len) == 0U, ((32U + lane) & len) == 0U});
        finish_chunk64(arr, base, (base & 64U) == 0U, v0, v1);
    }
    __syncthreads();
}
__device__ void sort_merge_step(i32t* arr, MergeStep ms) {
    const auto t = static_cast<u32>(threadIdx.x);
    for (u32 i = t; i < ms.n; i += kThrU) {
        if (const u32 j = i ^ ms.step; i < j) {
            const i32t l = arr[i];
            const i32t r = arr[j];
            const bool asc = (i & ms.len) == 0U;
            arr[i] = asc ? min(l, r) : max(l, r), arr[j] = asc ? max(l, r) : min(l, r);
        }
    }
    __syncthreads();
}
__device__ __noinline__ void sort_and_store(i32t* arr, i32t n_valid, i32t* out, i32t keep) {
    const auto t = static_cast<u32>(threadIdx.x);
    const u32 lane = t & 31U;
    const u32 warp = t >> 5U;
    const auto n = static_cast<u32>(keep);
    for (u32 i = static_cast<u32>(n_valid) + t; i < n; i += kThrU)
        arr[i] = INT32_MAX;
    __syncthreads();
    if (n <= 32U) {
        sort_small32(arr, n, out);
        return;
    }
    const u32 nchunks = n / 64U;
    sort_chunks64_init(arr, nchunks);
    for (u32 len = 128U; len <= n; len *= 2U) {
        for (u32 step = len / 2U; step >= 64U; step /= 2U)
            sort_merge_step(arr, {n, len, step});
        for (u32 c = warp; c < nchunks; c += kWarpsU) {
            const u32 base = c * 64U;
            finish_chunk64(arr, base, (base & len) == 0U, arr[base + lane], arr[base + 32U + lane]);
        }
        __syncthreads();
    }
    for (u32 i = t; i < n; i += kThrU)
        out[i] = arr[i] == INT32_MAX ? -1 : arr[i];
}
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}
struct RowSetup {
    StreamView v;
    i32t* out;
    i32t keep;
};
template <bool Blk> __device__ __forceinline__ RowSetup make_row_setup(IndexPlan p, i32t row) {
    const i32t wid = min(p.spans[row].global_visible, p.score_stride);
    const i32t cnt = max(0, Blk ? (wid + candidate_block_width - 1) / candidate_block_width : wid);
    const i32t keep = Blk ? p.candidate_count : p.top_k;
    const float* sc = p.scores + (i64t{row} * p.score_stride);
    auto* out = (Blk ? p.candidate_output : p.selected) + (i64t{row} * keep);
    return {{sc, wid, cnt, Blk, (reinterpret_cast<uintptr_t>(sc) & 15U) == 0U}, out, keep};
}
__device__ __forceinline__ void fill_neg1(i32t* out, i32t keep) {
    for (auto i = static_cast<u32>(threadIdx.x); i < static_cast<u32>(max(0, keep)); i += kThrU)
        out[i] = -1;
}
template <bool Blk, i32t Cap, i32t TmpCap, i32t KeepCap>
__global__ void __launch_bounds__(kThr, 3) select_stream_k(IndexPlan p) {
    extern __shared__ uint4 smem_s1[];
    auto& sh = *reinterpret_cast<StreamSmem<Cap, TmpCap>*>(smem_s1);
    const RowSetup rs = make_row_setup<Blk>(p, static_cast<i32t>(blockIdx.x));
    if (rs.v.cnt == 0 || rs.keep <= 0 || rs.keep > KeepCap) {
        fill_neg1(rs.out, rs.keep);
        return;
    }
    pdl_wait();
    scan_range_topk<Blk>(sh, rs.v, {0, rs.v.cnt}, rs.keep, true);
    sort_and_store(sh.cand_i, sh.buf_n, rs.out, rs.keep);
}
template <typename Fn> bool cached_dev_init(std::atomic<uint64_t>& ready, const Fn& init) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess)
        return false;
    const uint64_t bit = dev >= 0 && dev < 64 ? (uint64_t{1} << static_cast<unsigned>(dev)) : 0;
    if (bit != 0 && (ready.load(std::memory_order_acquire) & bit) != 0)
        return true;
    if (!init(dev))
        return false;
    if (bit != 0)
        ready.fetch_or(bit, std::memory_order_release);
    return true;
}
template <auto Kernel, i32t Cap, i32t TmpCap, bool NonPortable = false> bool ensure_stream_smem() {
    static std::atomic<uint64_t> ready{0};
    return cached_dev_init(ready, [](int dev) {
        constexpr auto bytes = static_cast<int>(sizeof(StreamSmem<Cap, TmpCap>));
        int max_smem = 0;
        return cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) ==
                   cudaSuccess &&
               max_smem >= bytes &&
               cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) ==
                   cudaSuccess &&
               (!NonPortable ||
                cudaFuncSetAttribute(Kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) ==
                    cudaSuccess);
    });
}
#if CUDART_VERSION >= 13000
template <i32t Cl> __device__ ElemRange cluster_slice(StreamView v, i32t rank) {
    const i32t step = !v.blk && v.aln ? 4 : 1;
    const i32t tot = v.cnt / step;
    const i32t beg = static_cast<i32t>((i64t{tot} * rank) / Cl) * step;
    const i32t end =
        rank + 1 == Cl ? v.cnt : static_cast<i32t>((i64t{tot} * (rank + 1)) / Cl) * step;
    return {beg, end};
}
template <i32t Cap, i32t TmpCap>
__device__ __noinline__ void merge_from_rank(StreamSmem<Cap, TmpCap>& sh, MergeSpec ms) {
    const auto t = static_cast<i32t>(threadIdx.x);
    const auto* src = cg::cluster_group::map_shared_rank(&sh, ms.src_rank);
    const i32t sn = src->buf_n;
    const i32t dn = sh.buf_n;
    for (i32t i = t; i < sn; i += kThr)
        if (dn + i < Cap)
            sh.cand_k[dn + i] = src->cand_k[i], sh.cand_i[dn + i] = src->cand_i[i];
    __syncthreads();
    if (t == 0)
        sh.buf_n = min(Cap, dn + sn);
    __syncthreads();
    if (sh.buf_n > (ms.exact ? ms.keep : TmpCap))
        prune_to_keep(sh, {ms.keep, ms.max_idx, ms.exact});
}
template <bool Blk, i32t Cl, i32t Cap, i32t TmpCap, i32t KeepCap>
__global__ void __launch_bounds__(kThr, 2) __attribute__((cluster_dims(Cl, 1, 1)))
select_stream_cluster_k(IndexPlan p) {
    extern __shared__ uint4 smem_cl[];
    auto& sh = *reinterpret_cast<StreamSmem<Cap, TmpCap>*>(smem_cl);
    const auto b = static_cast<u32>(cg::cluster_group::block_rank());
    const RowSetup rs =
        make_row_setup<Blk>(p, static_cast<i32t>(blockIdx.x / static_cast<u32>(Cl)));
    if (rs.v.cnt == 0 || rs.keep <= 0 || rs.keep > KeepCap) {
        if (b == 0U)
            fill_neg1(rs.out, rs.keep);
        cg::cluster_group::sync();
        return;
    }
    pdl_wait();
    const auto max_idx = static_cast<u32>(max(0, rs.v.cnt - 1));
    scan_range_topk<Blk>(sh, rs.v, cluster_slice<Cl>(rs.v, static_cast<i32t>(b)), rs.keep, false);
    cg::cluster_group::sync();
    if constexpr (Cl == 3) {
        for (i32t r = 1; r <= 2; ++r) {
            if (b == 0U)
                merge_from_rank(sh, {r, rs.keep, max_idx, r == 2});
            cg::cluster_group::sync();
        }
    } else {
        constexpr auto kCl = static_cast<u32>(Cl);
        for (u32 stride = 1U; stride < kCl; stride *= 2U) {
            if ((b & ((stride * 2U) - 1U)) == 0U && b + stride < kCl)
                merge_from_rank(
                    sh, {static_cast<i32t>(b + stride), rs.keep, max_idx, stride * 2U >= kCl});
            cg::cluster_group::sync();
        }
    }
    if (b == 0U)
        sort_and_store(sh.cand_i, sh.buf_n, rs.out, rs.keep);
    cg::cluster_group::sync();
}
bool cluster_supported() {
    static std::atomic<uint64_t> ready{0};
    return cached_dev_init(ready, [](int dev) {
        int sup = 0;
        return cudaDeviceGetAttribute(&sup, cudaDevAttrClusterLaunch, dev) == cudaSuccess &&
               sup != 0;
    });
}
#endif
template <typename Kernel>
cudaError_t launch_pdl_select(Kernel kernel, dim3 grid, size_t smem, cudaStream_t s, IndexPlan p) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid, cfg.blockDim = dim3(kThrU);
    cfg.dynamicSmemBytes = smem, cfg.stream = s, cfg.attrs = &attr, cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, p);
}
#if CUDART_VERSION >= 13000
template <bool Blk, i32t Cl, i32t Cap, i32t TmpCap, i32t KeepCap, bool NP = false>
bool try_cl(IndexPlan p, cudaStream_t s, cudaError_t& err) {
    constexpr auto k = select_stream_cluster_k<Blk, Cl, Cap, TmpCap, KeepCap>;
    if (!ensure_stream_smem<k, Cap, TmpCap, NP>())
        return false;
    err = launch_pdl_select(k, dim3(static_cast<unsigned>(p.rows * Cl)),
                            sizeof(StreamSmem<Cap, TmpCap>), s, p);
    return true;
}
#endif
template <bool Blk, i32t Cap, i32t TmpCap, i32t KeepCap>
cudaError_t dispatch_stream(IndexPlan p, cudaStream_t s) {
#if CUDART_VERSION >= 13000
    if (p.score_stride >= 32768 && cluster_supported()) {
        cudaError_t err = cudaSuccess;
        if (p.rows < 48 && try_cl<Blk, 8, Cap, TmpCap, KeepCap>(p, s, err))
            return err;
        if (p.rows == 48 && try_cl<Blk, 3, Cap, TmpCap, KeepCap, true>(p, s, err))
            return err;
        if (p.rows < 96 && try_cl<Blk, 4, Cap, TmpCap, KeepCap>(p, s, err))
            return err;
        if (p.rows < 148 && try_cl<Blk, 2, Cap, TmpCap, KeepCap>(p, s, err))
            return err;
    }
#endif
    constexpr auto k = select_stream_k<Blk, Cap, TmpCap, KeepCap>;
    if (!ensure_stream_smem<k, Cap, TmpCap>())
        return cudaErrorNotSupported;
    return launch_pdl_select(k, dim3(static_cast<unsigned>(p.rows)),
                             sizeof(StreamSmem<Cap, TmpCap>), s, p);
}
}
cudaError_t launch_stream_select(IndexPlan p, bool blk, cudaStream_t s) {
    const i32t keep = blk ? p.candidate_count : p.top_k;
    if (p.rows <= 0 || keep <= 0 || keep > kMaxKeep)
        return cudaErrorInvalidValue;
    const auto kp = static_cast<u32>(keep);
    if ((kp & (kp - 1U)) != 0U)
        return cudaErrorInvalidValue;
    if (blk)
        return keep <= kSmallKeep ? dispatch_stream<true, 4096, 768, kSmallKeep>(p, s)
                                  : dispatch_stream<true, 6144, 2560, kMaxKeep>(p, s);
    return keep <= kSmallKeep ? dispatch_stream<false, 4096, 768, kSmallKeep>(p, s)
                              : dispatch_stream<false, 6144, 2560, kMaxKeep>(p, s);
}
}
