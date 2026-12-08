#include "sglang/ops/detail/internal.h"
#include <climits>
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>
namespace sglang::deepseek_v41::detail {
namespace {
using u32 = uint32_t;
using i32t = int32_t;
using i64t = int64_t;
constexpr i32t kThr = 256, kBins = 2048, kGrps = 256, kCandCap = 2048, kMaxKeep = 2048;
constexpr u32 kFull = 0xffffffffU, kMaskKey = 0x007fffffU, kPosInfKey = 0xff800000U;
struct StreamView {
    const float* sc;
    i32t wid;
    i32t cnt;
    bool blk;
    bool aln;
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
__device__ __forceinline__ void hist_add(StreamSmem& sh, u32 k, HistFilter flt) {
    if (valid_key(k) && (k & flt.mask) == flt.match)
        atomicAdd(&sh.hist[(k >> flt.shift) & 2047U], 1);
}
__device__ void hist_vec4(StreamSmem& sh, const float* sc, i32t cnt, HistFilter flt) {
    const auto t = static_cast<i32t>(threadIdx.x);
    const auto* v4 = reinterpret_cast<const float4*>(sc);
    const i32t n4 = cnt / 4;
    for (i32t idx = t; idx < n4; idx += kThr) {
        const float4 f = v4[idx];
        hist_add(sh, ord_key(f.x), flt);
        hist_add(sh, ord_key(f.y), flt);
        hist_add(sh, ord_key(f.z), flt);
        hist_add(sh, ord_key(f.w), flt);
    }
    for (i32t i = (n4 * 4) + t; i < cnt; i += kThr)
        hist_add(sh, ord_key(sc[i]), flt);
}
__device__ void build_hist(StreamSmem& sh, StreamView v, HistFilter flt) {
    const auto t = static_cast<i32t>(threadIdx.x);
    for (i32t i = t; i < kBins; i += kThr)
        sh.hist[i] = 0;
    __syncthreads();
    if (!v.blk && v.aln) {
        hist_vec4(sh, v.sc, v.cnt, flt);
    } else {
        for (i32t i = t; i < v.cnt; i += kThr)
            hist_add(sh, ord_key(read_score(v, i)), flt);
    }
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
__device__ void collect_pass(StreamSmem& sh, StreamView v) {
    const auto t = static_cast<i32t>(threadIdx.x);
    const PushCfg cfg{sh.pfx_cut, sh.pfx_shift};
    if (!v.blk && v.aln) {
        const auto* v4 = reinterpret_cast<const float4*>(v.sc);
        const i32t n4 = v.cnt / 4;
        for (i32t idx = t; idx < n4; idx += kThr) {
            const float4 f = v4[idx];
            const i32t base = idx * 4;
            pass2_push(sh, ord_key(f.x), base, cfg);
            pass2_push(sh, ord_key(f.y), base + 1, cfg);
            pass2_push(sh, ord_key(f.z), base + 2, cfg);
            pass2_push(sh, ord_key(f.w), base + 3, cfg);
        }
        for (i32t i = (n4 * 4) + t; i < v.cnt; i += kThr)
            pass2_push(sh, ord_key(v.sc[i]), i, cfg);
    } else {
        for (i32t i = t; i < v.cnt; i += kThr)
            pass2_push(sh, ord_key(read_score(v, i)), i, cfg);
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
        build_hist(sh, v, {0U, 0U, 21U});
        find_hist_cut(sh, keep, 21U);
        if (sh.tot_valid <= keep) {
            emit_all_valid(sh, v);
        } else {
            const bool need_l2 = sh.hist[sh.pfx_cut] > kCandCap;
            __syncthreads();
            if (need_l2) {
                build_hist(sh, v, {0xffe00000U, sh.pfx_cut << 21U, 10U});
                find_hist_cut(sh, sh.need_cut, 10U);
            }
            const bool small_cut = sh.hist[sh.pfx_cut & 2047U] <= kCandCap;
            __syncthreads();
            if (small_cut) {
                collect_pass(sh, v);
                finish_small_cut(sh);
            } else {
                finish_large_cut(sh, v, keep, out);
                return;
            }
        }
    }
    const auto ep = static_cast<u32>(max(0, sh.emit_pos));
    for (u32 i = ep + t; i < static_cast<u32>(keep); i += static_cast<u32>(kThr))
        sh.out[i] = INT32_MAX;
    __syncthreads();
    bitonic_sort_smem(sh.out, keep);
    for (u32 i = t; i < static_cast<u32>(keep); i += static_cast<u32>(kThr))
        out[i] = sh.out[i] == INT32_MAX ? -1 : sh.out[i];
}
}
cudaError_t launch_stream_select(IndexPlan p, bool blk, cudaStream_t s) {
    const i32t keep = blk ? p.candidate_count : p.top_k;
    if (p.rows <= 0 || keep <= 0 || keep > kMaxKeep)
        return cudaErrorInvalidValue;
    const auto kp = static_cast<u32>(keep);
    if ((kp & (kp - 1U)) != 0U)
        return cudaErrorInvalidValue;
    select_stream_k<<<p.rows, kThr, 0, s>>>(p, blk);
    return cudaGetLastError();
}
}