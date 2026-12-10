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
constexpr i32t kThr = 256, kBins = 2048, kGrps = 256, kCandCap = 2048, kMaxKeep = 2048, kCl = 8;
constexpr u32 kFull = 0xffffffffU, kMaskKey = 0x007fffffU, kPosInfKey = 0xff800000U,
              kZeroKey = 0x80000000U;
struct StreamView {
    const float* sc;
    i32t wid;
    i32t cnt;
    bool blk;
    bool aln;
};
struct ElemRange {
    i32t beg;
    i32t end;
};
struct StreamSmem {
    i32t hist[kBins];
    i32t grp[kGrps];
    u32 cand_k[kCandCap];
    i32t cand_i[kCandCap];
    i32t out[kMaxKeep];
    i32t warp_c[8];
    i32t warp_t[8];
    u32 pfx_cut;
    u32 pfx_shift;
    i32t need_cut;
    i32t tot_valid;
    i32t emit_pos;
    i32t cand_n;
    i32t tie_n;
    u32 cut_thr;
    i32t cut_ties;
};
__device__ __forceinline__ u32 ord_key(float s) {
    const u32 b = __float_as_uint(s == 0.0F ? 0.0F : s);
    return b ^ ((b >> 31U) != 0 ? kFull : 0x80000000U);
}
__device__ __forceinline__ bool valid_key(u32 k) {
    return k > kMaskKey && k <= kPosInfKey;
}
__device__ __forceinline__ float block_score(StreamView v, i32t i) {
    const i32t f = i * candidate_block_width;
    const i32t e = min(f + candidate_block_width, v.wid);
    float m{};
    if (v.aln && f + candidate_block_width <= v.wid) {
        const auto* v4 = reinterpret_cast<const float4*>(v.sc + f);
        const float4 a = v4[0];
        const float4 b = v4[1];
        m = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
    } else {
        m = v.sc[f];
        for (i32t j = f + 1; j < e; ++j)
            m = fmaxf(m, v.sc[j]);
    }
    return e == v.wid && m > -CUDART_INF_F ? CUDART_INF_F : m;
}
__device__ __forceinline__ float read_score(StreamView v, i32t i) {
    return v.blk ? block_score(v, i) : v.sc[i];
}
__device__ void bitonic_sort_smem(i32t* arr, i32t n) {
    const auto t = static_cast<u32>(threadIdx.x);
    for (u32 len = 2; len <= static_cast<u32>(n); len *= 2) {
        for (u32 step = len / 2; step > 0; step /= 2) {
            for (u32 p = t; p < static_cast<u32>(n) / 2U; p += static_cast<u32>(kThr)) {
                const u32 lo = p & (step - 1U);
                const u32 i = ((p - lo) * 2U) + lo;
                const u32 j = i + step;
                const i32t a = arr[i];
                const i32t b = arr[j];
                if ((i & len) == 0U ? a > b : a < b)
                    arr[i] = b, arr[j] = a;
            }
            __syncthreads();
        }
    }
}
struct HistFilter {
    u32 mask;
    u32 match;
    u32 shift;
};
__device__ __forceinline__ void hist_add_z(StreamSmem& sh, u32 k, HistFilter flt, i32t& zcnt) {
    if (k == kZeroKey) {
        ++zcnt;
        return;
    }
    if (valid_key(k) && (k & flt.mask) == flt.match)
        atomicAdd(&sh.hist[(k >> flt.shift) & 2047U], 1);
}
__device__ void flush_zero_cnt(StreamSmem& sh, HistFilter flt, i32t zcnt) {
    if ((kZeroKey & flt.mask) != flt.match)
        return;
    for (int d = 16; d > 0; d /= 2)
        zcnt += __shfl_down_sync(kFull, zcnt, d);
    if (threadIdx.x % 32U == 0U && zcnt > 0)
        atomicAdd(&sh.hist[(kZeroKey >> flt.shift) & 2047U], zcnt);
}
__device__ void hist_vec4_range(StreamSmem& sh, const float* sc, ElemRange rng, HistFilter flt,
                                i32t& zcnt) {
    const auto t = static_cast<i32t>(threadIdx.x);
    const auto* v4 = reinterpret_cast<const float4*>(sc);
    const i32t b4 = rng.beg / 4;
    const i32t e4 = rng.end / 4;
    for (i32t idx = b4 + t; idx < e4; idx += kThr) {
        const float4 f = v4[idx];
        hist_add_z(sh, ord_key(f.x), flt, zcnt);
        hist_add_z(sh, ord_key(f.y), flt, zcnt);
        hist_add_z(sh, ord_key(f.z), flt, zcnt);
        hist_add_z(sh, ord_key(f.w), flt, zcnt);
    }
    for (i32t i = (e4 * 4) + t; i < rng.end; i += kThr)
        hist_add_z(sh, ord_key(sc[i]), flt, zcnt);
}
__device__ void build_hist_range(StreamSmem& sh, StreamView v, HistFilter flt, ElemRange rng) {
    const auto t = static_cast<i32t>(threadIdx.x);
    for (i32t i = t; i < kBins; i += kThr)
        sh.hist[i] = 0;
    __syncthreads();
    i32t zcnt = 0;
    if (!v.blk && v.aln && rng.beg % 4 == 0) {
        hist_vec4_range(sh, v.sc, rng, flt, zcnt);
    } else {
        for (i32t i = rng.beg + t; i < rng.end; i += kThr)
            hist_add_z(sh, ord_key(read_score(v, i)), flt, zcnt);
    }
    flush_zero_cnt(sh, flt, zcnt);
    __syncthreads();
}
__device__ void find_hist_cut(StreamSmem& sh, i32t target, u32 shift) {
    const auto t = static_cast<i32t>(threadIdx.x);
    i32t gsum = 0;
#pragma unroll
    for (i32t j = 0; j < 8; ++j)
        gsum += sh.hist[(t * 8) + j];
    sh.grp[t] = gsum;
    __syncthreads();
    if (t == 0) {
        i32t tot = 0;
        for (const i32t gv : sh.grp)
            tot += gv;
        if (shift == 21U)
            sh.tot_valid = tot;
        if (shift == 21U && tot <= target) {
            sh.pfx_cut = 0U, sh.pfx_shift = 21U, sh.need_cut = 0;
        } else {
            i32t rem = target;
            i32t g = kGrps - 1;
            while (g > 0 && rem > sh.grp[g])
                rem -= sh.grp[g--];
            i32t b = (g * 8) + 7;
            while (b > g * 8 && rem > sh.hist[b])
                rem -= sh.hist[b--];
            sh.pfx_cut =
                shift == 21U ? static_cast<u32>(b) : (sh.pfx_cut << 11U) | static_cast<u32>(b);
            sh.pfx_shift = shift, sh.need_cut = rem;
        }
    }
    __syncthreads();
}
struct PushCfg {
    u32 pfx_cut;
    u32 shift;
};
__device__ __forceinline__ void pass2_push(StreamSmem& sh, u32 key, i32t idx, PushCfg cfg) {
    if (!valid_key(key))
        return;
    const u32 bin = key >> cfg.shift;
    if (bin > cfg.pfx_cut) {
        sh.out[atomicAdd(&sh.emit_pos, 1)] = idx;
    } else if (bin == cfg.pfx_cut) {
        const i32t p = atomicAdd(&sh.cand_n, 1);
        sh.cand_k[p] = key, sh.cand_i[p] = idx;
    }
}
__device__ void collect_pass_range(StreamSmem& dst, StreamView v, PushCfg cfg, ElemRange rng) {
    const auto t = static_cast<i32t>(threadIdx.x);
    if (!v.blk && v.aln && rng.beg % 4 == 0) {
        const auto* v4 = reinterpret_cast<const float4*>(v.sc);
        const i32t b4 = rng.beg / 4;
        const i32t e4 = rng.end / 4;
        for (i32t idx = b4 + t; idx < e4; idx += kThr) {
            const float4 f = v4[idx];
            const i32t base = idx * 4;
            pass2_push(dst, ord_key(f.x), base, cfg);
            pass2_push(dst, ord_key(f.y), base + 1, cfg);
            pass2_push(dst, ord_key(f.z), base + 2, cfg);
            pass2_push(dst, ord_key(f.w), base + 3, cfg);
        }
        for (i32t i = (e4 * 4) + t; i < rng.end; i += kThr)
            pass2_push(dst, ord_key(v.sc[i]), i, cfg);
    } else {
        for (i32t i = rng.beg + t; i < rng.end; i += kThr)
            pass2_push(dst, ord_key(read_score(v, i)), i, cfg);
    }
    __syncthreads();
}
struct SubPass {
    u32 shift;
    i32t nbins;
    u32 mask;
};
__device__ void pick_sub_digit(StreamSmem& sh, SubPass sp) {
    if (threadIdx.x == 0) {
        i32t d = sp.nbins - 1;
        i32t rem = sh.cut_ties;
        while (d > 0 && rem > sh.grp[d])
            rem -= sh.grp[d--];
        sh.cut_thr |= static_cast<u32>(d) << sp.shift;
        sh.cut_ties = rem;
    }
    __syncthreads();
}
__device__ void finish_small_cut(StreamSmem& sh) {
    const auto t = static_cast<i32t>(threadIdx.x);
    if (t == 0)
        sh.cut_thr = sh.pfx_cut << sh.pfx_shift, sh.cut_ties = sh.need_cut, sh.tie_n = 0;
    __syncthreads();
    constexpr SubPass p11[3]{
        {13U, 256, 0xffe00000U},
        {5U, 256, 0xffffe000U},
        {0U, 32, 0xffffffe0U},
    };
    constexpr SubPass p22[2]{
        {5U, 32, 0xfffffc00U},
        {0U, 32, 0xffffffe0U},
    };
    const i32t n = sh.cand_n;
    const SubPass* passes = sh.pfx_shift == 21U ? p11 : p22;
    const int np = sh.pfx_shift == 21U ? 3 : 2;
    for (int p = 0; p < np; ++p) {
        const auto sp = passes[p];
        sh.grp[t] = 0;
        __syncthreads();
        const u32 thr = sh.cut_thr;
        const u32 dmask = static_cast<u32>(sp.nbins - 1);
        for (i32t i = t; i < n; i += kThr)
            if (const u32 k = sh.cand_k[i]; (k & sp.mask) == thr)
                atomicAdd(&sh.grp[(k >> sp.shift) & dmask], 1);
        __syncthreads();
        pick_sub_digit(sh, sp);
    }
    const u32 thr = sh.cut_thr;
    for (i32t i = t; i < n; i += kThr) {
        if (const u32 k = sh.cand_k[i]; k > thr)
            sh.out[atomicAdd(&sh.emit_pos, 1)] = sh.cand_i[i];
        else if (k == thr)
            sh.hist[atomicAdd(&sh.tie_n, 1)] = sh.cand_i[i];
    }
    __syncthreads();
    const i32t tn = sh.tie_n;
    const i32t take = min(tn, sh.cut_ties);
    if (tn > take && take > 0) {
        i32t pow2 = 2;
        while (pow2 < tn)
            pow2 *= 2;
        for (i32t i = tn + t; i < pow2; i += kThr)
            sh.hist[i] = INT32_MAX;
        __syncthreads();
        bitonic_sort_smem(sh.hist, pow2);
    }
    for (i32t i = t; i < take; i += kThr)
        sh.out[sh.emit_pos + i] = sh.hist[i];
    __syncthreads();
    if (t == 0)
        sh.emit_pos += take;
    __syncthreads();
}
__device__ void emit_large_ordered(StreamSmem& sh, StreamView v, i32t keep, i32t* out) {
    const auto t = static_cast<i32t>(threadIdx.x);
    const u32 thr = sh.cut_thr;
    const i32t ties_lim = sh.cut_ties;
    const i32t warp = t / 32;
    const u32 lane = static_cast<u32>(t % 32);
    const u32 earlier = (1U << lane) - 1U;
    i32t wr = 0;
    i32t ties = 0;
    for (i32t base = 0; base < v.cnt && wr < keep; base += kThr) {
        const i32t i = base + t;
        const u32 k = i < v.cnt ? ord_key(read_score(v, i)) : kMaskKey;
        const bool ok = valid_key(k);
        const bool gt = ok && k > thr;
        const bool eq = ok && k == thr;
        const u32 eqs = __ballot_sync(kFull, static_cast<int>(eq));
        if (lane == 0U)
            sh.warp_t[warp] = __popc(eqs);
        __syncthreads();
        i32t w_eq = 0;
        i32t tot_eq = 0;
        for (i32t w = 0; w < 8; ++w) {
            if (w < warp)
                w_eq += sh.warp_t[w];
            tot_eq += sh.warp_t[w];
        }
        const bool ch = gt || (eq && ties + w_eq + __popc(eqs & earlier) < ties_lim);
        const u32 chs = __ballot_sync(kFull, static_cast<int>(ch));
        if (lane == 0U)
            sh.warp_c[warp] = __popc(chs);
        __syncthreads();
        i32t w_ch = 0;
        i32t tot_ch = 0;
        for (i32t w = 0; w < 8; ++w) {
            if (w < warp)
                w_ch += sh.warp_c[w];
            tot_ch += sh.warp_c[w];
        }
        const i32t pos = wr + w_ch + __popc(chs & earlier);
        if (ch && pos < keep)
            out[pos] = i;
        wr += tot_ch, ties += tot_eq;
        __syncthreads();
    }
}
__device__ void finish_large_cut(StreamSmem& sh, StreamView v, i32t keep, i32t* out) {
    const auto t = static_cast<i32t>(threadIdx.x);
    if (t == 0)
        sh.cut_thr = sh.pfx_cut << sh.pfx_shift, sh.cut_ties = sh.need_cut;
    __syncthreads();
    constexpr SubPass passes[2]{
        {5U, 32, 0xfffffc00U},
        {0U, 32, 0xffffffe0U},
    };
    for (const auto sp : passes) {
        sh.grp[t] = 0;
        __syncthreads();
        const u32 thr = sh.cut_thr;
        const u32 dmask = static_cast<u32>(sp.nbins - 1);
        for (i32t i = t; i < v.cnt; i += kThr)
            if (const u32 k = ord_key(read_score(v, i)); valid_key(k) && (k & sp.mask) == thr)
                atomicAdd(&sh.grp[(k >> sp.shift) & dmask], 1);
        __syncthreads();
        pick_sub_digit(sh, sp);
    }
    emit_large_ordered(sh, v, keep, out);
}
__device__ void emit_all_valid(StreamSmem& sh, StreamView v) {
    const auto t = static_cast<i32t>(threadIdx.x);
    for (i32t i = t; i < v.cnt; i += kThr)
        if (valid_key(ord_key(read_score(v, i))))
            sh.out[atomicAdd(&sh.emit_pos, 1)] = i;
    __syncthreads();
}
__device__ void sort_and_store(StreamSmem& sh, i32t keep, i32t* out) {
    const auto t = static_cast<u32>(threadIdx.x);
    const auto ep = static_cast<u32>(max(0, sh.emit_pos));
    for (u32 i = ep + t; i < static_cast<u32>(keep); i += static_cast<u32>(kThr))
        sh.out[i] = INT32_MAX;
    __syncthreads();
    bitonic_sort_smem(sh.out, keep);
    for (u32 i = t; i < static_cast<u32>(keep); i += static_cast<u32>(kThr))
        out[i] = sh.out[i] == INT32_MAX ? -1 : sh.out[i];
}
__global__ void select_stream_k(IndexPlan p, bool blk) {
    __shared__ StreamSmem sh;
    const auto row = static_cast<i32t>(blockIdx.x);
    const auto t = static_cast<u32>(threadIdx.x);
    const i32t wid = min(p.spans[row].global_visible, p.score_stride);
    const i32t cnt = max(0, blk ? (wid + candidate_block_width - 1) / candidate_block_width : wid);
    const i32t keep = blk ? p.candidate_count : p.top_k;
    auto* out = (blk ? p.candidate_output : p.selected) + (i64t{row} * keep);
    for (u32 i = t; i < static_cast<u32>(keep); i += static_cast<u32>(kThr))
        out[i] = -1;
    if (cnt == 0 || keep <= 0 || keep > kMaxKeep)
        return;
    const float* sc = p.scores + (i64t{row} * p.score_stride);
    const StreamView v{sc, wid, cnt, blk, (reinterpret_cast<uintptr_t>(sc) & 15U) == 0U};
    if (t == 0U)
        sh.emit_pos = 0, sh.cand_n = 0;
    __syncthreads();
    if (cnt <= keep) {
        emit_all_valid(sh, v);
    } else {
        build_hist_range(sh, v, {0U, 0U, 21U}, {0, cnt});
        find_hist_cut(sh, keep, 21U);
        if (sh.tot_valid <= keep) {
            emit_all_valid(sh, v);
        } else {
            const bool need_l2 = sh.hist[sh.pfx_cut] > kCandCap;
            __syncthreads();
            if (need_l2) {
                build_hist_range(sh, v, {0xffe00000U, sh.pfx_cut << 21U, 10U}, {0, cnt});
                find_hist_cut(sh, sh.need_cut, 10U);
            }
            const bool small_cut = sh.hist[sh.pfx_cut & 2047U] <= kCandCap;
            __syncthreads();
            if (small_cut) {
                collect_pass_range(sh, v, {sh.pfx_cut, sh.pfx_shift}, {0, cnt});
                finish_small_cut(sh);
            } else {
                finish_large_cut(sh, v, keep, out);
                return;
            }
        }
    }
    sort_and_store(sh, keep, out);
}
#if CUDART_VERSION >= 13000
__device__ void cluster_reduce_hist(StreamSmem& sh, i32t rank) {
    cg::cluster_group::sync();
    if (rank == 0) {
        const auto t = static_cast<i32t>(threadIdx.x);
        for (i32t i = t; i < kBins; i += kThr) {
            i32t sum = sh.hist[i];
    #pragma unroll
            for (i32t o = 1; o < kCl; ++o)
                sum += *cg::cluster_group::map_shared_rank(sh.hist + i, o);
            sh.hist[i] = sum;
        }
        __syncthreads();
    }
}
__device__ ElemRange cluster_slice(StreamView v, i32t rank) {
    if (!v.blk && v.aln) {
        const i32t n4 = v.cnt / 4;
        const i32t beg = static_cast<i32t>((i64t{n4} * rank) / kCl) * 4;
        const i32t end =
            rank + 1 == kCl ? v.cnt : static_cast<i32t>((i64t{n4} * (rank + 1)) / kCl) * 4;
        return {beg, end};
    }
    return {
        static_cast<i32t>((i64t{v.cnt} * rank) / kCl),
        static_cast<i32t>((i64t{v.cnt} * (rank + 1)) / kCl),
    };
}
__global__ void __attribute__((cluster_dims(kCl, 1, 1))) select_stream_cluster_k(IndexPlan p,
                                                                                 bool blk) {
    __shared__ StreamSmem sh;
    const auto b = static_cast<i32t>(cg::cluster_group::block_rank());
    const auto row = static_cast<i32t>(blockIdx.x / kCl);
    const auto t = static_cast<u32>(threadIdx.x);
    const i32t wid = min(p.spans[row].global_visible, p.score_stride);
    const i32t cnt = max(0, blk ? (wid + candidate_block_width - 1) / candidate_block_width : wid);
    const i32t keep = blk ? p.candidate_count : p.top_k;
    auto* out = (blk ? p.candidate_output : p.selected) + (i64t{row} * keep);
    if (b == 0) {
        for (u32 i = t; i < static_cast<u32>(keep); i += static_cast<u32>(kThr))
            out[i] = -1;
        if (t == 0U)
            sh.emit_pos = 0, sh.cand_n = 0;
        __syncthreads();
    }
    if (cnt == 0 || keep <= 0 || keep > kMaxKeep)
        return;
    const float* sc = p.scores + (i64t{row} * p.score_stride);
    const StreamView v{sc, wid, cnt, blk, (reinterpret_cast<uintptr_t>(sc) & 15U) == 0U};
    if (cnt <= keep) {
        if (b == 0)
            emit_all_valid(sh, v), sort_and_store(sh, keep, out);
        cg::cluster_group::sync();
        return;
    }
    const ElemRange rng = cluster_slice(v, b);
    build_hist_range(sh, v, {0U, 0U, 21U}, rng);
    cluster_reduce_hist(sh, b);
    if (b == 0)
        find_hist_cut(sh, keep, 21U);
    cg::cluster_group::sync();
    auto* r0 = cg::cluster_group::map_shared_rank(&sh, 0);
    const i32t tot_valid = r0->tot_valid;
    const u32 pfx1 = r0->pfx_cut;
    const i32t need1 = r0->need_cut;
    const bool need_l2 = tot_valid > keep && r0->hist[pfx1] > kCandCap;
    cg::cluster_group::sync();
    if (tot_valid <= keep) {
        if (b == 0)
            emit_all_valid(sh, v), sort_and_store(sh, keep, out);
        cg::cluster_group::sync();
        return;
    }
    if (need_l2) {
        build_hist_range(sh, v, {0xffe00000U, pfx1 << 21U, 10U}, rng);
        cluster_reduce_hist(sh, b);
        if (b == 0)
            find_hist_cut(sh, need1, 10U);
        cg::cluster_group::sync();
    }
    const PushCfg cfg{r0->pfx_cut, r0->pfx_shift};
    const bool small_cut = r0->hist[r0->pfx_cut & 2047U] <= kCandCap;
    cg::cluster_group::sync();
    if (small_cut) {
        collect_pass_range(*r0, v, cfg, rng);
        cg::cluster_group::sync();
        if (b == 0)
            finish_small_cut(sh), sort_and_store(sh, keep, out);
    } else if (b == 0) {
        finish_large_cut(sh, v, keep, out);
    }
    cg::cluster_group::sync();
}
bool cluster_supported() {
    static std::atomic<uint64_t> ready{0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess)
        return false;
    const uint64_t bit = dev >= 0 && dev < 64 ? (uint64_t{1} << static_cast<unsigned>(dev)) : 0;
    if (bit != 0 && (ready.load(std::memory_order_acquire) & bit) != 0)
        return true;
    int sup = 0;
    if (cudaDeviceGetAttribute(&sup, cudaDevAttrClusterLaunch, dev) != cudaSuccess || sup == 0)
        return false;
    if (bit != 0)
        ready.fetch_or(bit, std::memory_order_release);
    return true;
}
#endif
}
cudaError_t launch_stream_select(IndexPlan p, bool blk, cudaStream_t s) {
    const i32t keep = blk ? p.candidate_count : p.top_k;
    if (p.rows <= 0 || keep <= 0 || keep > kMaxKeep)
        return cudaErrorInvalidValue;
    const auto kp = static_cast<u32>(keep);
    if ((kp & (kp - 1U)) != 0U)
        return cudaErrorInvalidValue;
#if CUDART_VERSION >= 13000
    const i32t lim =
        blk ? (p.score_stride + candidate_block_width - 1) / candidate_block_width : p.score_stride;
    if (p.rows <= 8191 && lim >= 32768 && cluster_supported()) {
        select_stream_cluster_k<<<p.rows * kCl, kThr, 0, s>>>(p, blk);
        return cudaGetLastError();
    }
#endif
    select_stream_k<<<p.rows, kThr, 0, s>>>(p, blk);
    return cudaGetLastError();
}
}