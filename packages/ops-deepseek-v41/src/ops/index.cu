#include "sglang/ops_deepseek_v41/detail/ops.h"
#include "sglang/ops_deepseek_v41/detail/internal.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
namespace sglang::deepseek_v41 {
namespace {
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i32t = int32_t;
using i64t = int64_t;
using bf16 = __nv_bfloat16;
constexpr i32t kThreads = 256, kSelTile = 4096, kMaxVis = 1048576, kBudget = 64 * kMaxVis,
               kRestrW = max_candidate_blocks * candidate_block_width, kHeads = 32, kCbw = 8;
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
using Red = cub::BlockReduce<i32t, kThreads>;
using Scan = cub::BlockScan<i32t, kThreads>;
__device__ i32t idx_for(IndexPlan p, i32t row, i32t off) {
    if (p.candidates == nullptr)
        return off;
    const i32t b = p.candidates[(i64(row) * p.candidate_count) + (off / kCbw)];
    const i64t k = (i64(b) * kCbw) + (off % kCbw);
    return b < 0 || k > INT32_MAX ? -1 : i32(k);
}
struct RadixState {
    u32 thr;
    i32t ties;
};
struct SegPfx {
    i32t chosen, ties;
};
struct ParSel {
    RadixState* state;
    i32t* hist;
    i32t segs;
};
struct SelScores {
    const float* data;
    i32t width;
    bool blocks;
};
struct SegRange {
    i32t width, count, begin, end;
};
struct RowSeg {
    i32t row, seg;
};
__host__ __device__ i32t sel_cnt(i32t w, bool b) {
    return b ? (w + 7) / 8 : w;
}
__device__ i32t sel_wid(IndexPlan p, i32t row) {
    const i32t v = p.spans[row].global_visible;
    return v <= 0 || p.candidates == nullptr ? min(v, p.score_stride) : p.candidate_count * 8;
}
__device__ SegRange seg_range(IndexPlan p, RowSeg rs, bool blk) {
    const i32t w = sel_wid(p, rs.row);
    const i32t c = sel_cnt(w, blk);
    const i32t b = rs.seg * kSelTile;
    return {w, c, b, min(c, b + kSelTile)};
}
__host__ __device__ i32t keep_for(IndexPlan p, bool b) {
    return b ? p.candidate_count : p.top_k;
}
__device__ i32t* out_for(IndexPlan p, i32t r, bool b) {
    return (b ? p.candidate_output : p.selected) + (i64(r) * keep_for(p, b));
}
__device__ u32 ord_key(float s) {
    const u32 b = __float_as_uint(s == 0.0F ? 0.0F : s);
    return b ^ ((b >> 31U) != 0 ? kFull : 0x80000000U);
}
__device__ float sel_score(SelScores s, i32t i) {
    if (!s.blocks)
        return s.data[i];
    const i32t f = i * 8;
    const i32t e = min(f + 8, s.width);
    float m = s.data[f];
    for (i32t j = f + 1; j < e; ++j)
        m = fmaxf(m, s.data[j]);
    return e == s.width && m > -CUDART_INF_F ? CUDART_INF_F : m;
}
__device__ i32t* seg_hist(ParSel w, RowSeg rs) {
    return w.hist + (((i64(rs.row) * w.segs) + rs.seg) * kThreads);
}
__global__ void radix_hist_k(IndexPlan p, ParSel w, bool blk, u32 sh) {
    __shared__ i32t bins[kThreads];
    const RowSeg rs{i32(blockIdx.y), i32(blockIdx.x)};
    const auto r = seg_range(p, rs, blk);
    if (r.begin >= r.end || r.count <= keep_for(p, blk))
        return;
    const u32 lane = threadIdx.x % 32U;
    const u32 mask = sh == 24U ? 0U : kFull << (sh + 8U);
    const u32 thr = sh == 24U ? 0U : w.state[rs.row].thr;
    const SelScores sc{p.scores + (i64(rs.row) * p.score_stride), r.width, blk};
    bins[threadIdx.x] = 0, __syncthreads();
    for (i32t i = r.begin + i32(threadIdx.x); i < r.end; i += kThreads) {
        const u32 k = ord_key(sel_score(sc, i));
        const u32 act = __ballot_sync(__activemask(), as<int>((k & mask) == thr));
        if ((act & (1U << lane)) != 0U) {
            const u32 d = (k >> sh) & 255U;
            const u32 g = __match_any_sync(act, d);
            if (lane == as<u32>(__ffs(i32(g)) - 1))
                atomicAdd(&bins[d], __popc(g));
        }
    }
    __syncthreads(), seg_hist(w, rs)[threadIdx.x] = bins[threadIdx.x];
}
__global__ void radix_thr_k(IndexPlan p, ParSel w, bool blk, u32 sh) {
    __shared__ i32t bins[kThreads];
    const i32t row = i32(blockIdx.x);
    const i32t keep = keep_for(p, blk);
    const i32t cnt = sel_cnt(sel_wid(p, row), blk);
    if (cnt <= keep) {
        if (threadIdx.x == 0)
            w.state[row] = {ord_key(-CUDART_INF_F), 0};
        return;
    }
    i32t tot = 0;
    for (i32t i = 0, segs = (cnt + kSelTile - 1) / kSelTile; i < segs; ++i)
        tot += seg_hist(w, {row, i})[threadIdx.x];
    bins[threadIdx.x] = tot, __syncthreads();
    if (threadIdx.x == 0) {
        RadixState st = sh == 24U ? RadixState{0, keep} : w.state[row];
        i32t d = 255;
        while (d > 0 && st.ties > bins[d])
            st.ties -= bins[d--];
        w.state[row] = {st.thr | (as<u32>(d) << sh), st.ties};
    }
}
__global__ void count_sel_k(IndexPlan p, ParSel w, bool blk) {
    __shared__ Red::TempStorage tmp;
    const RowSeg rs{i32(blockIdx.y), i32(blockIdx.x)};
    const auto r = seg_range(p, rs, blk);
    if (r.begin >= r.end)
        return;
    const SelScores sc{p.scores + (i64(rs.row) * p.score_stride), r.width, blk};
    const u32 thr = w.state[rs.row].thr;
    SegPfx c{};
    for (i32t i = r.begin + i32(threadIdx.x); i < r.end; i += kThreads) {
        const float v = sel_score(sc, i);
        const u32 k = ord_key(v);
        c.chosen += as<int>(v > -CUDART_INF_F && k > thr),
            c.ties += as<int>(v > -CUDART_INF_F && k == thr);
    }
    c.chosen = Red(tmp).Sum(c.chosen), __syncthreads(), c.ties = Red(tmp).Sum(c.ties);
    if (threadIdx.x == 0)
        seg_hist(w, rs)[0] = c.chosen, seg_hist(w, rs)[1] = c.ties;
}
__global__ void prefix_sel_k(IndexPlan p, ParSel w, bool blk) {
    __shared__ Scan::TempStorage tmp;
    const i32t row = i32(blockIdx.x);
    const i32t seg = i32(threadIdx.x);
    const i32t keep = keep_for(p, blk);
    for (i32t i = seg; i < keep; i += kThreads)
        out_for(p, row, blk)[i] = -1;
    auto* h = seg < (sel_cnt(sel_wid(p, row), blk) + kSelTile - 1) / kSelTile
                  ? seg_hist(w, {row, seg})
                  : nullptr;
    SegPfx pfx{};
    Scan(tmp).ExclusiveSum(h == nullptr ? 0 : h[0], pfx.chosen), __syncthreads();
    Scan(tmp).ExclusiveSum(h == nullptr ? 0 : h[1], pfx.ties);
    if (h != nullptr)
        h[0] = pfx.chosen, h[1] = pfx.ties;
}
__global__ void emit_sel_k(IndexPlan p, ParSel w, bool blk) {
    __shared__ Scan::TempStorage tmp;
    const RowSeg rs{i32(blockIdx.y), i32(blockIdx.x)};
    const auto r = seg_range(p, rs, blk);
    if (r.begin >= r.end)
        return;
    const auto* h = seg_hist(w, rs);
    const i32t keep = keep_for(p, blk);
    const RadixState st = w.state[rs.row];
    const SelScores sc{p.scores + (i64(rs.row) * p.score_stride), r.width, blk};
    i32t wr = h[0] + min(h[1], st.ties);
    i32t seen = h[1];
    for (i32t base = r.begin; base < r.end && wr < keep; base += kThreads) {
        const i32t i = base + i32(threadIdx.x);
        const float v = i < r.end ? sel_score(sc, i) : -CUDART_INF_F;
        const u32 k = ord_key(v);
        const bool ok = v > -CUDART_INF_F;
        const bool eq = ok && k == st.thr;
        int2 pb{};
        Scan(tmp).ExclusiveSum(as<i32t>(eq), pb.x, pb.y), __syncthreads();
        const bool ch = ok && (k > st.thr || (eq && seen + pb.x < st.ties));
        seen += pb.y, Scan(tmp).ExclusiveSum(as<i32t>(ch), pb.x, pb.y), __syncthreads();
        if (ch)
            out_for(p, rs.row, blk)[wr + pb.x] = blk ? i : idx_for(p, rs.row, i);
        wr += pb.y;
    }
}
struct BitonicDir {
    u32 lane;
    u32 st0;
    bool a0;
    bool a1;
};
__device__ void bitonic_warp(i32t& v0, i32t& v1, BitonicDir d) {
    for (u32 step = d.st0; step > 0; step /= 2) {
        const i32t o0 = __shfl_xor_sync(kFull, v0, i32(step));
        const i32t o1 = __shfl_xor_sync(kFull, v1, i32(step));
        const bool lo = (d.lane & step) == 0U;
        v0 = (lo == d.a0) ? min(v0, o0) : max(v0, o0),
        v1 = (lo == d.a1) ? min(v1, o1) : max(v1, o1);
    }
}
__device__ void sort_pos512(i32t* pos) {
    const u32 t = threadIdx.x;
    const u32 lane = t & 31U;
    const u32 base = (t & ~31U) * 2U;
    i32t v0 = pos[base + lane];
    i32t v1 = pos[base + 32U + lane];
    for (u32 len = 2; len <= 32; len *= 2)
        bitonic_warp(v0, v1, {lane, len / 2, (lane & len) == 0U, ((32U + lane) & len) == 0U});
    auto f64 = [&](bool a) {
        const i32t mn = min(v0, v1);
        const i32t mx = max(v0, v1);
        v0 = a ? mn : mx, v1 = a ? mx : mn, bitonic_warp(v0, v1, {lane, 16U, a, a});
        pos[base + lane] = v0, pos[base + 32U + lane] = v1, __syncthreads();
    };
    f64((base & 64U) == 0U);
    for (u32 len = 128; len <= max_index_topk; len *= 2) {
        for (u32 step = len / 2; step >= 64; step /= 2) {
            for (u32 i = t; i < max_index_topk; i += kThreads)
                if (const u32 j = i ^ step; i < j) {
                    const i32t l = pos[i];
                    const i32t r = pos[j];
                    const bool asc = (i & len) == 0U;
                    pos[i] = asc ? min(l, r) : max(l, r), pos[j] = asc ? max(l, r) : min(l, r);
                }
            __syncthreads();
        }
        v0 = pos[base + lane], v1 = pos[base + 32U + lane], f64((base & len) == 0U);
    }
}
constexpr int kClBlocks = 8, kClWarps = kThreads / 32, kRowsPerBlk = 73728, kClCapMini = 65536,
              kClCapLow = kClBlocks * 24576, kClCap = kClBlocks * kRowsPerBlk, kSingleCap = 52224;
constexpr u32 kMaskKey = 0x007fffffU, kPosInfKey = 0xff800000U, kNoDigit = 256, kMask16 = 0x007fU,
              kPosInf16 = 0xff80U;
struct ClSel {
    i32t hist[kThreads], pos[max_index_topk];
    SegPfx warps[kClWarps];
    RadixState cutoff;
    Scan::TempStorage scan;
};
__device__ u16 ord_key16(float s) {
    const u32 h = __float_as_uint(s == 0.0F ? 0.0F : s) >> 16U;
    return as<u16>(h ^ ((h >> 15U) != 0U ? 0xffffU : 0x8000U));
}
__device__ void warp_hist_add(i32t* hist, u32 d, i32t t) {
    const u32 m = __match_any_sync(kFull, d);
    if (d != kNoDigit && t % 32 == __ffs(i32(m)) - 1)
        atomicAdd(hist + d, __popc(m));
}
__device__ RadixState pick_digit_par(ClSel& sh, RadixState st, u32 sf, i32t t) {
    const i32t v = sh.hist[255 - t];
    i32t pfx = 0;
    Scan(sh.scan).InclusiveSum(v, pfx);
    if (pfx >= st.ties && pfx - v < st.ties)
        sh.cutoff = {st.thr | (as<u32>(255 - t) << sf), st.ties - (pfx - v)};
    else if (t == 255 && pfx < st.ties)
        sh.cutoff = {st.thr, st.ties - pfx};
    __syncthreads();
    return sh.cutoff;
}
struct CutRange {
    i32t cnt;
    i32t keep;
};
__device__ RadixState cutoff_bf16(ClSel& sh, const u16* sk, CutRange r) {
    const i32t t = i32(threadIdx.x);
    RadixState cut = pick_digit_par(sh, {0U, r.keep}, 8U, t);
    sh.hist[t] = 0, __syncthreads();
    const u32 d0 = cut.thr >> 8U;
    for (i32t i = t; i < r.cnt / 4; i += kThreads) {
        const uint2 pk = rc<const uint2*>(sk)[i];
        const u32 ks[4] = {pk.x & 0xffffU, pk.x >> 16U, pk.y & 0xffffU, pk.y >> 16U};
        for (const u32 kv : ks)
            if ((kv >> 8U) == d0)
                atomicAdd(sh.hist + (kv & 255U), 1);
    }
    for (i32t i = ((r.cnt / 4) * 4) + t; i < r.cnt; i += kThreads)
        if ((u32{sk[i]} >> 8U) == d0)
            atomicAdd(sh.hist + (u32{sk[i]} & 255U), 1);
    __syncthreads();
    return pick_digit_par(sh, cut, 0U, t);
}
__device__ RadixState cutoff_u32(ClSel& sh, const u32* sk, CutRange r) {
    const i32t t = i32(threadIdx.x);
    RadixState cut{0U, r.keep};
    for (u32 pass = 0; pass < 4U; ++pass) {
        const u32 sf = 24U - (pass * 8U);
        const u32 mask = sf == 24U ? 0U : kFull << (sf + 8U);
        sh.hist[t] = 0, __syncthreads();
        for (i32t base = 0; base < r.cnt; base += kThreads) {
            const i32t i = base + t;
            const u32 d = i < r.cnt && (sk[i] & mask) == cut.thr ? (sk[i] >> sf) & 255U : kNoDigit;
            warp_hist_add(sh.hist, d, t);
        }
        __syncthreads(), cut = pick_digit_par(sh, cut, sf, t);
    }
    return cut;
}
__device__ void load_single_bf16(ClSel& sh, u16* sk16, const float* sc, i32t cnt, i32t t) {
    auto push4 = [&](i32t idx) {
        const float4 f = __ldg(rc<const float4*>(sc) + idx);
        const u16 k0 = ord_key16(f.x);
        const u16 k1 = ord_key16(f.y);
        const u16 k2 = ord_key16(f.z);
        const u16 k3 = ord_key16(f.w);
        rc<uint2*>(sk16)[idx] = {u32{k0} | (u32{k1} << 16U), u32{k2} | (u32{k3} << 16U)};
        warp_hist_add(sh.hist, u32{k0} >> 8U, t), warp_hist_add(sh.hist, u32{k1} >> 8U, t),
            warp_hist_add(sh.hist, u32{k2} >> 8U, t), warp_hist_add(sh.hist, u32{k3} >> 8U, t);
    };
    i32t base = 0;
    const i32t n4 = cnt / 4;
    for (; base + (kThreads * 2) <= n4; base += kThreads * 2)
        push4(base + t), push4(base + kThreads + t);
    for (; base < n4; base += kThreads) {
        const i32t i = base + t;
        u32 d0 = kNoDigit;
        u32 d1 = kNoDigit;
        u32 d2 = kNoDigit;
        u32 d3 = kNoDigit;
        if (i < n4) {
            const float4 f = __ldg(rc<const float4*>(sc) + i);
            const u16 k0 = ord_key16(f.x);
            const u16 k1 = ord_key16(f.y);
            const u16 k2 = ord_key16(f.z);
            const u16 k3 = ord_key16(f.w);
            rc<uint2*>(sk16)[i] = {u32{k0} | (u32{k1} << 16U), u32{k2} | (u32{k3} << 16U)};
            d0 = u32{k0} >> 8U, d1 = u32{k1} >> 8U, d2 = u32{k2} >> 8U, d3 = u32{k3} >> 8U;
        }
        warp_hist_add(sh.hist, d0, t), warp_hist_add(sh.hist, d1, t), warp_hist_add(sh.hist, d2, t),
            warp_hist_add(sh.hist, d3, t);
    }
    for (i32t j = ((cnt / 4) * 4) + t; j < cnt; j += kThreads)
        sk16[j] = ord_key16(sc[j]), atomicAdd(sh.hist + (u32{sk16[j]} >> 8U), 1);
}
struct SegSpan {
    i32t wb;
    i32t we;
};
template <bool Bf16> __device__ __forceinline__ u32 read_skey(const u32* skeys, i32t j) {
    return Bf16 ? u32{rc<const u16*>(skeys)[j]} : skeys[j];
}
template <bool Bf16>
__device__ SegPfx warp_seg_prefix(ClSel& sh, const u32* skeys, RadixState cut, SegSpan sp) {
    constexpr u32 kMk = Bf16 ? kMask16 : kMaskKey;
    constexpr u32 kPi = Bf16 ? kPosInf16 : kPosInfKey;
    const i32t t = i32(threadIdx.x);
    SegPfx cnts{};
    for (i32t j = sp.wb + (t % 32); j < sp.we; j += 32) {
        const u32 k = read_skey<Bf16>(skeys, j);
        const bool ok = k > kMk && k <= kPi;
        cnts.chosen += as<i32t>(ok && k > cut.thr), cnts.ties += as<i32t>(ok && k == cut.thr);
    }
    for (u32 s = 16U; s > 0U; s >>= 1U)
        cnts.chosen += __shfl_down_sync(kFull, cnts.chosen, i32(s)),
            cnts.ties += __shfl_down_sync(kFull, cnts.ties, i32(s));
    if (t % 32 == 0)
        sh.warps[t / 32] = cnts;
    __syncthreads();
    SegPfx off{};
    for (i32t o = 0; o < t / 32; ++o)
        off.chosen += sh.warps[o].chosen, off.ties += sh.warps[o].ties;
    return off;
}
template <bool Bf16>
__device__ void emit_single_rows(ClSel& sh, const u32* skeys, IndexPlan p, bool blk,
                                 RadixState cut) {
    const i32t row = i32(blockIdx.x);
    const i32t t = i32(threadIdx.x);
    const i32t cnt = max(0, sel_cnt(sel_wid(p, row), blk));
    const i32t keep = keep_for(p, blk);
    auto* out = out_for(p, row, blk);
    const i32t ws = ((cnt + (kClWarps * 32) - 1) / (kClWarps * 32)) * 32;
    const i32t wb = (t / 32) * ws;
    const i32t we = min(wb + ws, cnt);
    constexpr u32 kMk = Bf16 ? kMask16 : kMaskKey;
    constexpr u32 kPi = Bf16 ? kPosInf16 : kPosInfKey;
    SegPfx off = warp_seg_prefix<Bf16>(sh, skeys, cut, {wb, we});
    const u32 lane = threadIdx.x % 32U;
    const u32 earlier = (1U << lane) - 1U;
    i32t wr = off.chosen + min(off.ties, cut.ties);
    for (i32t base = wb; base < we && wr < keep; base += 32) {
        const i32t j = base + i32(lane);
        const u32 k = j < we ? read_skey<Bf16>(skeys, j) : kMk;
        const bool ok = k > kMk && k <= kPi;
        const bool eq = ok && k == cut.thr;
        const u32 eqs = __ballot_sync(kFull, as<int>(eq));
        const bool ch = (ok && k > cut.thr) || (eq && off.ties + __popc(eqs & earlier) < cut.ties);
        const u32 sel = __ballot_sync(kFull, as<int>(ch));
        if (ch) {
            const i32t val = (Bf16 || blk) ? j : idx_for(p, row, j);
            (Bf16 ? sh.pos : out)[wr + __popc(sel & earlier)] = val;
        }
        off.ties += __popc(eqs), wr += __popc(sel);
    }
}
template <bool Bf16> __device__ void init_single_sel(ClSel& sh, i32t* out, i32t keep) {
    const i32t t = i32(threadIdx.x);
    if constexpr (Bf16) {
        for (i32t i = t; i < max_index_topk; i += kThreads)
            sh.pos[i] = INT32_MAX;
        if (t < kThreads)
            sh.hist[t] = 0;
        __syncthreads();
    } else {
        for (i32t i = t; i < keep; i += kThreads)
            out[i] = -1;
    }
}
__device__ void finish_single_bf16(ClSel& sh, IndexPlan p, i32t* out, i32t keep) {
    const i32t row = i32(blockIdx.x);
    const i32t t = i32(threadIdx.x);
    __syncthreads();
    for (i32t j = t; j < keep; j += kThreads)
        if (const i32t loc = sh.pos[j]; loc != INT32_MAX) {
            const i32t val = idx_for(p, row, loc);
            sh.pos[j] = val < 0 ? INT32_MAX : val;
        }
    __syncthreads(), sort_pos512(sh.pos);
    for (i32t j = t; j < keep; j += kThreads)
        out[j] = sh.pos[j] == INT32_MAX ? -1 : sh.pos[j];
}
template <bool Bf16> __global__ void select_single_k(IndexPlan p, bool blk) {
    __shared__ ClSel sh;
    extern __shared__ u32 skeys[];
    const i32t row = i32(blockIdx.x);
    const i32t t = i32(threadIdx.x);
    const i32t wid = sel_wid(p, row);
    const i32t cnt = max(0, sel_cnt(wid, blk));
    const i32t keep = keep_for(p, blk);
    auto* out = out_for(p, row, blk);
    if (t >= kThreads)
        return;
    init_single_sel<Bf16>(sh, out, keep);
    if (cnt == 0 || cnt > (Bf16 ? kRestrW : kSingleCap)) {
        if constexpr (Bf16)
            for (i32t i = t; i < keep; i += kThreads)
                out[i] = -1;
        return;
    }
    if constexpr (Bf16) {
        load_single_bf16(sh, rc<u16*>(skeys), p.scores + (i64(row) * p.score_stride), cnt, t);
    } else {
        const SelScores sc{p.scores + (i64(row) * p.score_stride), wid, blk};
        for (i32t i = t; i < cnt; i += kThreads)
            skeys[i] = ord_key(sel_score(sc, i));
    }
    __syncthreads();
    RadixState cut{Bf16 ? kMask16 : kMaskKey, 0};
    if (cnt > keep)
        cut = Bf16 ? cutoff_bf16(sh, rc<const u16*>(skeys), {cnt, keep})
                   : cutoff_u32(sh, skeys, {cnt, keep});
    emit_single_rows<Bf16>(sh, skeys, p, blk, cut);
    if constexpr (Bf16)
        finish_single_bf16(sh, p, out, keep);
}
bool config_single() {
    static std::atomic<u64> ready{0};
    int dev = 0;
    int max_smem = 0;
    if (cudaGetDevice(&dev) != cudaSuccess)
        return false;
    const u64 bit = dev >= 0 && dev < 64 ? (u64{1} << as<unsigned>(dev)) : 0;
    if (bit != 0 && (ready.load(std::memory_order_acquire) & bit) != 0)
        return true;
    if (cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
            cudaSuccess ||
        as<size_t>(max_smem) < (as<size_t>(kSingleCap) * 4U) + sizeof(ClSel) ||
        cudaFuncSetAttribute(select_single_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kSingleCap * 4) != cudaSuccess)
        return false;
    return (bit != 0 ? ready.fetch_or(bit, std::memory_order_release) : 0ULL), true;
}
size_t sel_scratch_bytes(i32t r, i32t e) {
    return (as<size_t>(r) * sizeof(RadixState)) + (((as<size_t>(e) / kSelTile) + r) * kThreads * 4);
}
bool valid_plan(const uint8_t* q, const void* w, const IndexPlan& p, float sc) {
    return p.rows >= 0 && p.rows <= 65535 && p.heads == kHeads && p.top_k > 0 &&
           p.top_k <= max_index_topk && p.candidate_count >= 0 && p.page_rows > 0 &&
           p.candidate_count <= max_candidate_blocks && p.score_stride > 0 &&
           p.score_stride <= kMaxVis && sc > 0.0F && q != nullptr && w != nullptr &&
           p.spans != nullptr && p.keys != nullptr && p.pages != nullptr && p.scores != nullptr &&
           p.selected != nullptr &&
           (p.candidate_output == nullptr || (p.candidates == nullptr && p.candidate_count != 0)) &&
           (p.candidates == nullptr ||
            (p.candidate_count != 0 && p.score_stride >= p.candidate_count * 8));
}
#if CUDART_VERSION >= 13000
struct GraphDeps {
    cudaGraph_t parent;
    const cudaGraphNode_t* deps;
    const cudaGraphEdgeData* edges;
    size_t count;
};
__global__ void choose_selector_k(cudaGraphConditionalHandle route, IndexPlan p) {
    __shared__ Red::TempStorage tmp;
    const auto t = i32(threadIdx.x);
    i32t len = 0;
    for (i32t r = t; r < p.rows; r += kThreads)
        len = max(len, min(p.spans[r].global_visible, p.max_visible));
    const i32t pk = Red(tmp).Reduce(len, cuda::maximum<i32t>{});
    if (t == 0) {
        u32 branch = 3U;
        if (pk <= kClCapMini)
            branch = 0U;
        else if (pk <= kClCapLow)
            branch = 1U;
        else if (pk <= kClCap)
            branch = 2U;
        cudaGraphSetConditional(route, branch);
    }
}
template <class Fn> cudaError_t cap_branch(cudaStream_t bs, cudaGraph_t body, const Fn& fn) {
    if (const auto r = cudaStreamBeginCaptureToGraph(bs, body, nullptr, nullptr, 0,
                                                     cudaStreamCaptureModeThreadLocal);
        r != cudaSuccess)
        return r;
    const auto l = fn(bs);
    cudaGraph_t got{};
    const auto r = cudaStreamEndCapture(bs, &got);
    if (r != cudaSuccess)
        return r;
    return got == body ? l : cudaErrorUnknown;
}
template <class Mini, class Low, class High, class Stock>
cudaError_t capture_route(IndexPlan p, cudaStream_t stream, GraphDeps gd, const Mini& mini,
                          const Low& low, const High& high, const Stock& stock) {
    cudaGraphConditionalHandle handle{};
    if (const auto s = cudaGraphConditionalHandleCreate(&handle, gd.parent, 0, 0); s != cudaSuccess)
        return s;
    void* args[] = {&handle, &p};
    cudaGraphNodeParams sel{};
    cudaGraphNodeParams br{};
    sel.type = cudaGraphNodeTypeKernel, sel.kernel.gridDim = 1, sel.kernel.blockDim = kThreads,
    sel.kernel.kernelParams = args, sel.kernel.func = rc<void*>(rc<uintptr_t>(&choose_selector_k));
    cudaGraphNode_t pred{};
    cudaGraphNode_t disp{};
    if (const auto s = cudaGraphAddNode(&pred, gd.parent, gd.deps, gd.edges, gd.count, &sel);
        s != cudaSuccess)
        return s;
    br.type = cudaGraphNodeTypeConditional, br.conditional.handle = handle,
    br.conditional.type = cudaGraphCondTypeSwitch, br.conditional.size = 4;
    cudaStream_t bs{};
    auto st = cudaGraphAddNode(&disp, gd.parent, &pred, nullptr, 1, &br);
    st = st == cudaSuccess ? cudaStreamCreateWithFlags(&bs, cudaStreamNonBlocking) : st;
    st = st == cudaSuccess ? cap_branch(bs, br.conditional.phGraph_out[0], mini) : st;
    st = st == cudaSuccess ? cap_branch(bs, br.conditional.phGraph_out[1], low) : st;
    st = st == cudaSuccess ? cap_branch(bs, br.conditional.phGraph_out[2], high) : st;
    st = st == cudaSuccess ? cap_branch(bs, br.conditional.phGraph_out[3], stock) : st;
    if (bs != nullptr)
        if (const auto d = cudaStreamDestroy(bs); st == cudaSuccess)
            st = d;
    st = st == cudaSuccess ? cudaStreamUpdateCaptureDependencies(stream, &disp, nullptr, 1,
                                                                 cudaStreamSetCaptureDependencies)
                           : st;
    return st != cudaSuccess && ((disp != nullptr && cudaGraphDestroyNode(disp) != cudaSuccess) ||
                                 cudaGraphDestroyNode(pred) != cudaSuccess)
               ? cudaErrorStreamCaptureInvalidated
               : st;
}
bool compact_plan(const IndexPlan& p, float sc) {
    static const bool ok = [] {
        int d = 0;
        return cudaDriverGetVersion(&d) == cudaSuccess && d >= 13000;
    }();
    if (!ok || p.rows < 6 || p.rows > 384 || p.heads != kHeads || p.top_k != 512 ||
        p.candidates != nullptr || p.physical_map_offset >= 0 || p.paged64_keys == 0 ||
        p.physical_page_count <= 0 || p.keys == nullptr || p.pages == nullptr || sc != 1.0F / 64.0F)
        return false;
    return p.candidate_output != nullptr
               ? p.candidate_count == max_candidate_blocks && p.page_rows == 256 &&
                     p.max_visible == kMaxVis
               : p.candidate_count == 0 && p.page_rows == 128 && p.max_visible == kMaxVis / 2;
}
#endif
void launch_selection(IndexPlan p, bool blk, cudaStream_t stream) {
    const i32t lim = sel_cnt(p.score_stride, blk);
    const i32t kp = keep_for(p, blk);
    if (!blk && p.candidates != nullptr && p.candidate_count * 8 <= kRestrW) {
        select_single_k<true>
            <<<p.rows, kThreads, as<size_t>(std::max(1, p.candidate_count * 8)) * 2, stream>>>(
                p, false);
        return;
    }
    if (lim <= kSingleCap && config_single()) {
        select_single_k<false>
            <<<p.rows, kThreads, as<size_t>(std::max(1, lim)) * 4, stream>>>(p, blk);
        return;
    }
    if (p.candidates == nullptr && kp > 0 && kp <= 2048 &&
        (as<u32>(kp) & (as<u32>(kp) - 1U)) == 0U) {
        as<void>(detail::launch_stream_select(p, blk, stream));
        return;
    }
    const i32t segs = std::max(1, (lim + kSelTile - 1) / kSelTile);
    auto* st = as<RadixState*>(p.selection_scratch);
    const ParSel w{st, rc<i32t*>(st + p.rows), segs};
    const dim3 g(segs, p.rows);
    for (u32 pass = 0; pass < 4; ++pass)
        radix_hist_k<<<g, kThreads, 0, stream>>>(p, w, blk, 24U - (pass * 8U)),
            radix_thr_k<<<p.rows, kThreads, 0, stream>>>(p, w, blk, 24U - (pass * 8U));
    count_sel_k<<<g, kThreads, 0, stream>>>(p, w, blk);
    prefix_sel_k<<<p.rows, kThreads, 0, stream>>>(p, w, blk);
    emit_sel_k<<<g, kThreads, 0, stream>>>(p, w, blk);
}
cudaError_t select_index(const uint8_t* q, const void* w, IndexPlan p, float sc, size_t scratch,
                         cudaStream_t stream) {
    if (p.rows == 0)
        return cudaSuccess;
    if (!valid_plan(q, w, p, sc))
        return cudaErrorInvalidValue;
    const bool pg_ok = scratch != 0 && p.paged64_keys != 0 && p.physical_page_count > 0 &&
                       (p.page_rows == 128 || p.page_rows == 256) && p.top_k == 512;
    const size_t sb = as<size_t>(p.rows) * p.score_stride * sizeof(float);
    if (pg_ok && p.physical_map_offset >= 0 && p.candidates != nullptr &&
        p.score_stride == kRestrW && p.candidate_count == max_candidate_blocks && p.rows >= 24 &&
        p.rows <= 1024 && sc == 1.0F / 64.0F &&
        detail::restricted_index_workspace(p.rows) <= sb + scratch &&
        detail::restricted_index_supported())
        return detail::launch_restricted_index(q, w, p, stream);
    const bool pg_ok2 =
        p.score_stride >= 4096 && ((p.physical_map_offset >= 0 && p.rows >= 32 && p.rows <= 2048) ||
                                   (p.physical_map_offset < 0 && p.rows <= 384));
    if (pg_ok && p.candidates == nullptr && pg_ok2 && detail::paged_index_score_supported()) {
        if (const auto s = detail::launch_paged_index_score(q, w, p, sc, stream); s != cudaSuccess)
            return s;
    } else {
        detail::launch_mxfp4_score(q, w, p, sc, stream);
    }
    if (const auto s = cudaGetLastError(); s != cudaSuccess)
        return s;
    launch_selection(p, false, stream);
    if (const auto s = cudaGetLastError(); s != cudaSuccess)
        return s;
    if (p.candidate_output != nullptr)
        launch_selection(p, true, stream);
    return cudaGetLastError();
}
cudaError_t launch_bounded(const uint8_t* q, const void* w, IndexPlan p, float sc, void* ws,
                           cudaStream_t stream) {
    const bool restr = p.candidates != nullptr;
    const i32t stride = restr ? kRestrW : p.max_visible;
    auto bat = std::min(p.rows, kBudget / stride);
    if (bat < p.rows && bat >= 4)
        bat = (bat / 4) * 4;
    p.score_stride = stride, p.scores = as<float*>(ws),
    p.selection_scratch = p.scores + (i64(bat) * stride);
    const auto sb = sel_scratch_bytes(p.rows, i32(std::min(i64(p.rows) * stride, i64t{kBudget})));
    const auto* hw = as<const bf16*>(w);
    for (i32t f = 0; f < p.rows; f += bat) {
        IndexPlan t = p;
        t.rows = std::min(bat, p.rows - f), t.spans += f, t.selected += i64(f) * p.top_k;
        const auto coff = i64(f) * p.candidate_count;
        const auto hoff = i64(f) * p.heads;
        if (restr)
            t.candidates += coff;
        else if (t.candidate_output != nullptr)
            t.candidate_output += coff;
        if (const auto s = select_index(q + (hoff * index_row_bytes), hw + hoff, t, sc, sb, stream);
            s != cudaSuccess)
            return s;
    }
    return cudaSuccess;
}
}
size_t index_workspace(i32t rows, i32t max_visible, bool restricted) {
    if (rows <= 0 || rows > 65535 || max_visible <= 0 || max_visible > kMaxVis)
        return 0;
    const auto elems = std::min(i64(rows) * (restricted ? kRestrW : max_visible), i64t{kBudget});
    return (as<size_t>(elems) * sizeof(float)) + sel_scratch_bytes(rows, i32(elems));
}
cudaError_t index_select_bounded(const uint8_t* queries, const void* weights, IndexPlan plan,
                                 float weight_scale, void* workspace, cudaStream_t stream) {
    if (plan.rows == 0)
        return cudaSuccess;
    if (index_workspace(plan.rows, plan.max_visible, plan.candidates != nullptr) == 0 ||
        workspace == nullptr || queries == nullptr || weights == nullptr || plan.spans == nullptr ||
        plan.selected == nullptr)
        return cudaErrorInvalidValue;
    const auto stock = [&](cudaStream_t on) {
        return launch_bounded(queries, weights, plan, weight_scale, workspace, on);
    };
#if CUDART_VERSION >= 13000
    if (stream != nullptr && compact_plan(plan, weight_scale)) {
        cudaStreamCaptureStatus cap{};
        GraphDeps gd{};
        const auto insp = cudaStreamGetCaptureInfo(stream, &cap, nullptr, &gd.parent, &gd.deps,
                                                   &gd.edges, &gd.count);
        if (insp == cudaSuccess && cap == cudaStreamCaptureStatusActive) {
            auto st = cudaErrorNotSupported;
            if (config_single()) {
                auto mk = [&](i32t mv) {
                    auto cp = plan;
                    return cp.max_visible = mv, [&, cp](cudaStream_t on) {
                        return launch_bounded(queries, weights, cp, weight_scale, workspace, on);
                    };
                };
                st = capture_route(plan, stream, gd, mk(kClCapMini), mk(kClCapLow),
                                   mk(std::min(plan.max_visible, kClCap)), stock);
            }
            if (st == cudaSuccess || st == cudaErrorStreamCaptureInvalidated)
                return st;
            as<void>(cudaGetLastError());
        } else if (insp != cudaSuccess) {
            as<void>(cudaGetLastError());
        }
    }
#endif
    return stock(stream);
}
}
