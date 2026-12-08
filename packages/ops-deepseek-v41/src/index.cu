#include "sglang/ops/deepseek_v41.h"
#include "sglang/ops/detail/internal.h"
#include <algorithm>
#include <atomic>
#include <cooperative_groups.h>
#include <cstdint>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
namespace sglang::deepseek_v41 {
namespace {
using u32 = uint32_t;
using i32t = int32_t;
using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;
constexpr i32t kThreads = 256, kSelTile = 4096, kMaxVis = 1048576, kBudget = 16 * kMaxVis,
               kRestrW = max_candidate_blocks * candidate_block_width, kTileK = 128, kHeads = 32,
               kQTile = 6, kWords = index_width / 8, kWarp = 32, kScCols = kTileK / kWarp,
               kWideWorkers = 592, kTmemCols = 256, kWb = sizeof(unsigned),
               kSpB = index_subpage_rows * index_row_bytes,
               kSpV = index_subpage_rows * kWords * kWb, kVpr = kWords / 4;
constexpr u32 kFull = 0xffffffffU;
template <class T> __host__ __device__ constexpr i32t i32(T v) {
    return static_cast<i32t>(v);
}
template <class T> __host__ __device__ constexpr int64_t i64(T v) {
    return static_cast<int64_t>(v);
}
struct alignas(512) IndexOps {
    unsigned keys[kTileK][kWords], queries[kQTile * kHeads][kWords], key_sc[kWarp][kScCols],
        q_sc[2][kWarp][4];
    const unsigned* rec[kTileK];
};
struct ScoreTile {
    i32t first_q, q_cnt, first_k, width;
};
struct MmaTile {
    unsigned tmem;
    u32 bar;
    i32t cnt;
};
__device__ u32 swiz_w(u32 row, u32 w) {
    return w ^ (((row >> 1U) & 3U) * 4U);
}
__device__ i32t idx_for(IndexPlan p, i32t row, i32t off) {
    if (p.candidates == nullptr)
        return off;
    const i32t b = p.candidates[(i64(row) * p.candidate_count) + (off / candidate_block_width)];
    return b < 0 ? -1 : (b * candidate_block_width) + (off % candidate_block_width);
}
__device__ bool stage_keys(IndexOps& t, IndexPlan p, QuerySpan sp, ScoreTile st) {
    const auto tid = i32(threadIdx.x);
    const i32t k = st.first_k + tid;
    const unsigned* r = nullptr;
    unsigned sc = 0x7f7f7f7fU;
    if (const i32t key = k < st.width ? idx_for(p, st.first_q, k) : -1;
        key >= 0 && key < sp.global_visible) {
        const i32t pg = p.pages[i64(sp.page_offset) + (key / p.page_rows)];
        if (pg >= 0 && (p.physical_page_count <= 0 || pg < p.physical_page_count)) {
            const int64_t slot = (i64(pg) * p.page_rows) + (key % p.page_rows);
            if (p.paged64_keys == 0) {
                r = reinterpret_cast<const unsigned*>(p.keys + (slot * index_row_bytes));
                sc = r[kWords];
            } else {
                const auto* blk = reinterpret_cast<const unsigned*>(
                    p.keys + ((slot / index_subpage_rows) * kSpB));
                const auto loc = slot % index_subpage_rows;
                r = blk + (loc * kWords), sc = blk[(index_subpage_rows * int64_t{kWords}) + loc];
            }
        }
    }
    t.rec[tid] = r, t.key_sc[tid % kWarp][tid / kWarp] = sc;
    __syncthreads();
    for (i32t row = tid / kWords; row < kTileK; row += kTileK / kWords) {
        const auto* ptr = t.rec[row];
        const auto w = static_cast<u32>(tid % kWords);
        t.keys[row][swiz_w(static_cast<u32>(row), w)] = ptr == nullptr ? 0U : ptr[w];
    }
    return r != nullptr;
}
__device__ bool stage_dense_keys(IndexOps& t, IndexPlan p, QuerySpan sp, ScoreTile st) {
    const auto tid = i32(threadIdx.x);
    const i32t pg = p.pages[sp.page_offset + (st.first_k / p.page_rows)];
    const bool ok = pg >= 0 && (p.physical_page_count <= 0 || pg < p.physical_page_count);
    const bool valid = ok && st.first_k + tid < st.width;
    const auto slot0 = (i64(ok ? pg : 0) * p.page_rows) + (st.first_k % p.page_rows);
    const auto* base = p.keys + ((slot0 / index_subpage_rows) * kSpB);
    const auto soff =
        ((tid / index_subpage_rows) * kSpB) + kSpV + ((tid % index_subpage_rows) * kWb);
    t.key_sc[tid % kWarp][tid / kWarp] =
        valid ? *reinterpret_cast<const unsigned*>(base + soff) : 0x7f7f7f7fU;
    const auto vec = static_cast<u32>(tid % kVpr);
    for (i32t row = tid / kVpr; row < kTileK; row += kTileK / kVpr) {
        auto* dst = t.keys[row] + swiz_w(static_cast<u32>(row), vec * 4U);
        const auto off = ((row / index_subpage_rows) * kSpB) +
                         ((((row % index_subpage_rows) * kWords) + i32(vec * 4U)) * kWb);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(
                         static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                     "l"(base + off), "r"(ok && st.first_k + row < st.width ? 16 : 0)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    return valid;
}
__device__ void stage_queries(IndexOps& t, const unsigned* q, ScoreTile st) {
    const i32t tid = i32(threadIdx.x);
    const i32t cols = st.q_cnt * kHeads;
    for (i32t i = tid; i < cols; i += kTileK)
        t.q_sc[i / (4 * kWarp)][i % kWarp][(i / kWarp) % 4] =
            q[(i64((st.first_q * kHeads) + i) * (kWords + 1)) + kWords];
    for (i32t row = tid / kWords; row < cols; row += kTileK / kWords) {
        const auto w = static_cast<u32>(tid % kWords);
        t.queries[row][swiz_w(static_cast<u32>(row), w)] =
            q[(i64((st.first_q * kHeads) + row) * (kWords + 1)) + w];
    }
}
__device__ uint64_t mdesc(const unsigned* addr) {
    constexpr uint64_t kB = (4ULL << 61) | (1ULL << 46) |
                            (((8ULL * kWords * sizeof(unsigned)) / 16ULL) << 32) | (1ULL << 16);
    return kB | (__cvta_generic_to_shared(addr) >> 4);
}
__device__ void cp_scales(unsigned dst, const void* src) {
    const uint64_t d = (1ULL << 46) | (8ULL << 32) | (__cvta_generic_to_shared(src) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(dst), "l"(d) : "memory");
}
__device__ void multiply(IndexOps& t, MmaTile m) {
    const u32 desc = (1U << 27) | (1U << 23) | (1U << 10) | (1U << 7) |
                     (static_cast<u32>(m.cnt * kHeads / 8) << 17);
    const unsigned sa = m.tmem + (kQTile * kHeads);
    const unsigned sb = sa + 8;
    cp_scales(sa, t.key_sc), cp_scales(sb, t.q_sc[0]);
    if (m.cnt > 4)
        cp_scales(sb + 4, t.q_sc[1]);
#pragma unroll
    for (u32 p = 0; p < 2; ++p) {
        const u32 w = (p * kWords) / 2;
        asm volatile("{ .reg .pred acc;\nsetp.ne.u32 acc, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X "
                     "[%0], %1, %2, %3, [%4], [%5], acc; }" ::"r"(m.tmem),
                     "l"(mdesc(t.keys[0] + w)), "l"(mdesc(t.queries[0] + w)),
                     "r"(desc | (p << 30) | (p << 5)), "r"(sa), "r"(sb), "r"(p)
                     : "memory");
    }
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(m.bar)
                 : "memory");
}
__device__ float reduce_dots(const u32* dots, const bf16* rw, float sc, bool restr) {
    if (restr) {
        bf162 ev{};
        bf162 od{};
        const auto ps = __float2bfloat162_rn(sc);
        const auto* wp = reinterpret_cast<const bf162*>(rw);
        const auto pair = [&](i32t i) {
            return __floats2bfloat162_rn(fmaxf(__uint_as_float(dots[i]), 0.0F),
                                         fmaxf(__uint_as_float(dots[i + 1]), 0.0F));
        };
#pragma unroll
        for (i32t h = 0; h < kHeads; h += 4)
            ev = __hfma2(pair(h), __hmul2(wp[h / 2], ps), ev),
            od = __hfma2(pair(h + 2), __hmul2(wp[(h / 2) + 1], ps), od);
        const auto s = __hadd2_rn(ev, od);
        return __bfloat162float(__hadd_rn(s.x, s.y));
    }
    float s = 0.0F;
#pragma unroll
    for (i32t h = 0; h < kHeads; ++h)
        s = fmaf(fmaxf(__uint_as_float(dots[h]), 0.0F), __bfloat162float(rw[h]), s);
    return s * sc;
}
__device__ void store_scores(const bf16* w, IndexPlan p, u32 tmem, ScoreTile st, float sc,
                             bool restr, bool ok) {
    const i32t key = st.first_k + i32(threadIdx.x);
    const u32 lb = tmem + ((threadIdx.x / kWarp) << 21);
    for (i32t q = 0; q < st.q_cnt; ++q) {
        const i32t row = st.first_q + q;
        const i32t vis = p.spans[row].global_visible;
        const i32t wid =
            restr && vis > 0 ? p.candidate_count * candidate_block_width : min(vis, p.score_stride);
        u32 dots[kHeads];
        cuda::ptx::tcgen05_ld_32x32b(dots, lb + (q * kHeads));
        cuda::ptx::tcgen05_wait_ld();
        if (key < wid)
            p.scores[(i64(row) * p.score_stride) + key] =
                ok ? reduce_dots(dots, w + (i64(row) * kHeads), sc, restr) : -CUDART_INF_F;
    }
}
template <bool Restr>
__device__ void score_span(IndexOps& t, const u32* q, const bf16* w, IndexPlan p, QuerySpan sp,
                           ScoreTile st, MmaTile m, float sc, bool dense, u32& ph) {
    stage_queries(t, q, st);
    for (const auto step = i32(gridDim.x) * kTileK; st.first_k < st.width; st.first_k += step) {
        const bool ok = dense ? stage_dense_keys(t, p, sp, st) : stage_keys(t, p, sp, st);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (threadIdx.x == 0)
            multiply(t, m);
        asm volatile("{ .reg .pred r;\nW: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
                     "r, [%0], %1;\n@!r bra.uni W; }" ::"r"(m.bar),
                     "r"(ph)
                     : "memory");
        cuda::ptx::tcgen05_fence_after_thread_sync();
        store_scores(w, p, m.tmem, st, sc, Restr, ok);
        __syncthreads();
        ph ^= 1U;
    }
}
template <bool Restr>
__global__ __launch_bounds__(kTileK) void packed_score_k(const u32* q, const bf16* w, IndexPlan p,
                                                         float sc) {
    constexpr i32t kQt = Restr ? 1 : kQTile;
    __shared__ IndexOps t;
    __shared__ unsigned long long bar_mem;
    __shared__ u32 tmem;
    const i32t b = i32(blockIdx.y) * kQt;
    const i32t e = min(p.rows, b + kQt);
    const i32t fk = i32(blockIdx.x) * kTileK;
    i32t vis = 0;
    for (i32t r = b; r < e; ++r)
        vis = max(vis, p.spans[r].global_visible);
    if (vis == 0 || (!Restr && fk >= min(vis, p.score_stride)))
        return;
    const u32 bar = __cvta_generic_to_shared(&bar_mem);
    if (threadIdx.x == 0)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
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
        if constexpr (!Restr)
            while (n < e && p.spans[n].page_offset == sp.page_offset)
                sp.global_visible = max(sp.global_visible, p.spans[n++].global_visible);
        const i32t wid = Restr ? p.candidate_count * candidate_block_width
                               : min(sp.global_visible, p.score_stride);
        if (fk < wid)
            score_span<Restr>(t, q, w, p, sp, {f, n - f, fk, wid}, {tmem, bar, n - f}, sc, dense,
                              ph);
        f = n;
    }
    if (threadIdx.x < kWarp)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, tmem, kTmemCols);
}
void launch_mxfp4(const uint8_t* queries, const void* weights, IndexPlan p, float sc,
                  cudaStream_t stream) {
    const auto* q = reinterpret_cast<const u32*>(queries);
    const auto* w = static_cast<const bf16*>(weights);
    const i32t kt = (p.score_stride + kTileK - 1) / kTileK;
    if (p.candidates != nullptr)
        packed_score_k<true><<<dim3(kt, p.rows), kTileK, 0, stream>>>(q, w, p, sc);
    else
        packed_score_k<false><<<dim3(std::min(kt, kWideWorkers), (p.rows + kQTile - 1) / kQTile),
                                kTileK, 0, stream>>>(q, w, p, sc);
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
__host__ __device__ i32t sel_cnt(i32t w, bool blk) {
    return blk ? (w + candidate_block_width - 1) / candidate_block_width : w;
}
__device__ i32t sel_wid(IndexPlan p, i32t row) {
    const i32t v = p.spans[row].global_visible;
    return v <= 0 || p.candidates == nullptr ? min(v, p.score_stride)
                                             : p.candidate_count * candidate_block_width;
}
__device__ SegRange seg_range(IndexPlan p, RowSeg rs, bool blk) {
    const i32t w = sel_wid(p, rs.row);
    const i32t c = sel_cnt(w, blk);
    const i32t b = rs.seg * kSelTile;
    return {w, c, b, min(c, b + kSelTile)};
}
__device__ i32t keep_for(IndexPlan p, bool blk) {
    return blk ? p.candidate_count : p.top_k;
}
__device__ i32t* out_for(IndexPlan p, i32t row, bool blk) {
    return (blk ? p.candidate_output : p.selected) + (i64(row) * keep_for(p, blk));
}
__device__ u32 ord_key(float s) {
    const u32 b = __float_as_uint(s == 0.0F ? 0.0F : s);
    return b ^ ((b >> 31U) != 0 ? kFull : 0x80000000U);
}
__device__ float sel_score(SelScores s, i32t i) {
    if (!s.blocks)
        return s.data[i];
    const i32t f = i * candidate_block_width;
    const i32t e = min(f + candidate_block_width, s.width);
    float m = s.data[f];
    for (i32t j = f + 1; j < e; ++j)
        m = fmaxf(m, s.data[j]);
    return e == s.width && m > -CUDART_INF_F ? CUDART_INF_F : m;
}
__device__ RadixState pick_digit(const i32t* bins, RadixState st, u32 sh) {
    i32t d = 255;
    while (d > 0 && st.ties > bins[d])
        st.ties -= bins[d--];
    return {st.thr | (static_cast<u32>(d) << sh), st.ties};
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
    bins[threadIdx.x] = 0;
    __syncthreads();
    for (i32t base = r.begin; base < r.end; base += kThreads) {
        const i32t i = base + i32(threadIdx.x);
        const u32 k = i < r.end ? ord_key(sel_score(sc, i)) : 0U;
        const unsigned act = __ballot_sync(kFull, static_cast<int>(i < r.end && (k & mask) == thr));
        if ((act & (1U << lane)) != 0U) {
            const unsigned d = (k >> sh) & 255U;
            const unsigned g = __match_any_sync(act, d);
            if (lane == static_cast<u32>(__ffs(i32(g)) - 1))
                atomicAdd(&bins[d], __popc(g));
        }
    }
    __syncthreads();
    seg_hist(w, rs)[threadIdx.x] = bins[threadIdx.x];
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
    bins[threadIdx.x] = tot;
    __syncthreads();
    if (threadIdx.x == 0)
        w.state[row] = pick_digit(bins, sh == 24U ? RadixState{0, keep} : w.state[row], sh);
}
__global__ void count_sel_k(IndexPlan p, ParSel w, bool blk) {
    __shared__ cub::BlockReduce<i32t, kThreads>::TempStorage tmp;
    const RowSeg rs{i32(blockIdx.y), i32(blockIdx.x)};
    const auto r = seg_range(p, rs, blk);
    if (r.begin >= r.end)
        return;
    const SelScores sc{p.scores + (i64(rs.row) * p.score_stride), r.width, blk};
    const auto thr = w.state[rs.row].thr;
    SegPfx c{};
    for (i32t i = r.begin + i32(threadIdx.x); i < r.end; i += kThreads) {
        const float v = sel_score(sc, i);
        const u32 k = ord_key(v);
        c.chosen += static_cast<int>(v > -CUDART_INF_F && k > thr),
            c.ties += static_cast<int>(v > -CUDART_INF_F && k == thr);
    }
    c.chosen = cub::BlockReduce<i32t, kThreads>(tmp).Sum(c.chosen);
    __syncthreads();
    c.ties = cub::BlockReduce<i32t, kThreads>(tmp).Sum(c.ties);
    if (threadIdx.x == 0)
        seg_hist(w, rs)[0] = c.chosen, seg_hist(w, rs)[1] = c.ties;
}
__global__ void prefix_sel_k(IndexPlan p, ParSel w, bool blk) {
    __shared__ cub::BlockScan<i32t, kThreads>::TempStorage tmp;
    const i32t row = i32(blockIdx.x);
    const i32t seg = i32(threadIdx.x);
    const i32t keep = keep_for(p, blk);
    auto* out = out_for(p, row, blk);
    for (i32t i = seg; i < keep; i += kThreads)
        out[i] = -1;
    auto* h = seg < (sel_cnt(sel_wid(p, row), blk) + kSelTile - 1) / kSelTile
                  ? seg_hist(w, {row, seg})
                  : nullptr;
    SegPfx pfx{};
    cub::BlockScan<i32t, kThreads>(tmp).ExclusiveSum(h == nullptr ? 0 : h[0], pfx.chosen);
    __syncthreads();
    cub::BlockScan<i32t, kThreads>(tmp).ExclusiveSum(h == nullptr ? 0 : h[1], pfx.ties);
    if (h != nullptr)
        h[0] = pfx.chosen, h[1] = pfx.ties;
}
__global__ void emit_sel_k(IndexPlan p, ParSel w, bool blk) {
    __shared__ cub::BlockScan<i32t, kThreads>::TempStorage tmp;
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
    auto* dst = out_for(p, rs.row, blk);
    for (i32t base = r.begin; base < r.end && wr < keep; base += kThreads) {
        const i32t i = base + i32(threadIdx.x);
        const float v = i < r.end ? sel_score(sc, i) : -CUDART_INF_F;
        const u32 k = ord_key(v);
        const bool ok = v > -CUDART_INF_F;
        const bool eq = ok && k == st.thr;
        int2 pb{};
        cub::BlockScan<i32t, kThreads>(tmp).ExclusiveSum(static_cast<i32t>(eq), pb.x, pb.y);
        __syncthreads();
        const bool ch = ok && (k > st.thr || (eq && seen + pb.x < st.ties));
        seen += pb.y;
        cub::BlockScan<i32t, kThreads>(tmp).ExclusiveSum(static_cast<i32t>(ch), pb.x, pb.y);
        __syncthreads();
        if (ch)
            dst[wr + pb.x] = blk ? i : idx_for(p, rs.row, i);
        wr += pb.y;
    }
}
__device__ void bitonic_step(i32t* pos, uint2 ls) {
    for (u32 i = threadIdx.x; i < max_index_topk; i += kThreads) {
        if (const u32 j = i ^ ls.y; i < j) {
            const i32t l = pos[i];
            const i32t r = pos[j];
            const bool asc = (i & ls.x) == 0;
            pos[i] = asc ? min(l, r) : max(l, r), pos[j] = asc ? max(l, r) : min(l, r);
        }
    }
    __syncthreads();
}
__global__ void order_pos_k(IndexPlan p) {
    __shared__ i32t pos[max_index_topk];
    auto* out = p.selected + (i64(blockIdx.x) * p.top_k);
    if (p.spans[blockIdx.x].global_visible <= 0)
        return;
    for (auto i = i32(threadIdx.x); i < max_index_topk; i += kThreads) {
        const i32t id = i < p.top_k ? out[i] : -1;
        pos[i] = id < 0 ? INT32_MAX : id;
    }
    __syncthreads();
    for (u32 len = 2; len <= max_index_topk; len *= 2)
        for (u32 step = len / 2; step > 0; step /= 2)
            bitonic_step(pos, {len, step});
    for (auto i = i32(threadIdx.x); i < p.top_k; i += kThreads)
        out[i] = pos[i] == INT32_MAX ? -1 : pos[i];
}
constexpr int kClBlocks = 8, kClWarps = kThreads / 32, kRowsPerBlk = 24576,
              kClCap = kClBlocks * kRowsPerBlk, kSingleCap = 32768;
constexpr u32 kMaskKey = 0x007fffffU, kPosInfKey = 0xff800000U, kNoDigit = 256;
struct ClSel {
    i32t shards[kClWarps][kThreads], hist[kThreads];
    SegPfx warps[kClWarps], total;
    RadixState cutoff;
};
__device__ bool valid_key(u32 k) {
    return k > kMaskKey && k <= kPosInfKey;
}
__device__ void add_pfx(SegPfx& a, SegPfx b) {
    a.chosen += b.chosen, a.ties += b.ties;
}
__device__ void cl_hist(ClSel& sh, const u32* keys, i32t local, u32 thr, u32 sf) {
    const auto t = i32(threadIdx.x);
    const u32 mask = sf == 24U ? 0U : kFull << (sf + 8U);
    for (auto& sd : sh.shards)
        sd[t] = 0;
    __syncthreads();
    for (i32t base = 0; base < local; base += kThreads) {
        const i32t i = base + t;
        const u32 k = i < local ? keys[i] : 0U;
        const u32 d = i < local && (k & mask) == thr ? (k >> sf) & 255U : kNoDigit;
        const u32 m = __match_any_sync(kFull, d);
        if (d != kNoDigit && t % 32 == __ffs(i32(m)) - 1)
            atomicAdd(sh.shards[t / 32] + d, __popc(m));
    }
    __syncthreads();
    i32t sum = 0;
    for (const auto& sd : sh.shards)
        sum += sd[t];
    sh.hist[t] = sum;
}
struct SingleCut {
    i32t cnt, keep, t;
};
__device__ RadixState find_single_cutoff(ClSel& sh, const u32* skeys, SingleCut c) {
    RadixState cut{kMaskKey, 0};
    if (c.cnt <= c.keep)
        return cut;
    cut = {0, c.keep};
    for (u32 pass = 0; pass < 4; ++pass) {
        const u32 sf = 24U - (pass * 8U);
        cl_hist(sh, skeys, c.cnt, cut.thr, sf);
        __syncthreads();
        if (c.t == 0)
            sh.cutoff = pick_digit(sh.hist, cut, sf);
        __syncthreads();
        cut = sh.cutoff;
    }
    return cut;
}
__global__ void select_single_k(IndexPlan p, bool blk) {
    __shared__ ClSel sh;
    extern __shared__ u32 skeys[];
    const i32t row = i32(blockIdx.x);
    const i32t t = i32(threadIdx.x);
    const i32t wid = sel_wid(p, row);
    const i32t cnt = max(0, sel_cnt(wid, blk));
    const i32t keep = keep_for(p, blk);
    auto* out = out_for(p, row, blk);
    for (i32t i = t; i < keep; i += kThreads)
        out[i] = -1;
    if (cnt == 0 || cnt > kSingleCap)
        return;
    const SelScores sc{p.scores + (i64(row) * p.score_stride), wid, blk};
    for (i32t i = t; i < cnt; i += kThreads)
        skeys[i] = ord_key(sel_score(sc, i));
    __syncthreads();
    const RadixState cut = find_single_cutoff(sh, skeys, {cnt, keep, t});
    const i32t ws = ((cnt + (kClWarps * 32) - 1) / (kClWarps * 32)) * 32;
    const i32t wb = (t / 32) * ws;
    const i32t we = min(wb + ws, cnt);
    SegPfx cnts{};
    for (i32t base = wb; base < we; base += 32) {
        const i32t i = base + (t % 32);
        const u32 k = i < we ? skeys[i] : kMaskKey;
        const bool ok = valid_key(k);
        cnts.chosen += __popc(__ballot_sync(kFull, static_cast<int>(ok && k > cut.thr)));
        cnts.ties += __popc(__ballot_sync(kFull, static_cast<int>(ok && k == cut.thr)));
    }
    if (t % 32 == 0)
        sh.warps[t / 32] = cnts;
    __syncthreads();
    SegPfx off{};
    for (i32t o = 0; o < t / 32; ++o)
        add_pfx(off, sh.warps[o]);
    const u32 lane = threadIdx.x % 32U;
    const u32 earlier = (1U << lane) - 1U;
    i32t wr = off.chosen + min(off.ties, cut.ties);
    for (i32t base = wb; base < we && wr < keep; base += 32) {
        const i32t i = base + i32(lane);
        const u32 k = i < we ? skeys[i] : kMaskKey;
        const bool ok = valid_key(k);
        const bool eq = ok && k == cut.thr;
        const u32 eqs = __ballot_sync(kFull, static_cast<int>(eq));
        const bool ch = (ok && k > cut.thr) || (eq && off.ties + __popc(eqs & earlier) < cut.ties);
        const u32 sel = __ballot_sync(kFull, static_cast<int>(ch));
        if (ch)
            out[wr + __popc(sel & earlier)] = blk ? i : idx_for(p, row, i);
        off.ties += __popc(eqs), wr += __popc(sel);
    }
}
bool config_single() {
    static std::atomic<uint64_t> ready{0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess)
        return false;
    const uint64_t bit = dev >= 0 && dev < 64 ? (uint64_t{1} << static_cast<unsigned>(dev)) : 0;
    if (bit != 0 && (ready.load(std::memory_order_acquire) & bit) != 0)
        return true;
    int max_smem = 0;
    if (cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
            cudaSuccess ||
        max_smem < static_cast<int>(kSingleCap * sizeof(u32)) ||
        cudaFuncSetAttribute(select_single_k, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kSingleCap * sizeof(u32)) != cudaSuccess)
        return false;
    if (bit != 0)
        ready.fetch_or(bit, std::memory_order_release);
    return true;
}
size_t sel_scratch_bytes(i32t rows, i32t elems) {
    return (static_cast<size_t>(rows) * sizeof(RadixState)) +
           (((static_cast<size_t>(elems) / kSelTile) + rows) * kThreads * sizeof(i32t));
}
bool valid_plan(const uint8_t* q, const void* w, const IndexPlan& p, float sc) {
    return p.rows >= 0 && p.rows <= 65535 && p.heads == kHeads && p.top_k > 0 &&
           p.top_k <= max_index_topk && p.candidate_count >= 0 &&
           p.candidate_count <= max_candidate_blocks && p.page_rows > 0 && p.score_stride > 0 &&
           p.score_stride <= kMaxVis && sc > 0.0F && q != nullptr && w != nullptr &&
           p.spans != nullptr && p.keys != nullptr && p.pages != nullptr && p.scores != nullptr &&
           p.selected != nullptr &&
           (p.candidate_output == nullptr || (p.candidates == nullptr && p.candidate_count != 0)) &&
           (p.candidates == nullptr ||
            (p.candidate_count != 0 &&
             p.score_stride >= p.candidate_count * candidate_block_width));
}
#if CUDART_VERSION >= 13000
namespace cg = cooperative_groups;
struct ClSpan {
    i32t first, local, keep;
};
struct GraphDeps {
    cudaGraph_t parent;
    const cudaGraphNode_t* deps;
    const cudaGraphEdgeData* edges;
    size_t count;
};
__device__ __forceinline__ RadixState cl_cutoff(ClSel& sh, const u32* keys, ClSpan sp) {
    const auto t = i32(threadIdx.x);
    RadixState cut{0, sp.keep};
    for (u32 pass = 0; pass < 4; ++pass) {
        const u32 sf = 24U - (pass * 8U);
        cl_hist(sh, keys, sp.local, cut.thr, sf), cg::cluster_group::sync();
        if (cg::cluster_group::block_rank() == 0) {
            i32t sum = sh.hist[t];
            for (i32t o = 1; o < kClBlocks; ++o)
                sum += *cg::cluster_group::map_shared_rank(sh.hist + t, o);
            sh.hist[t] = sum, __syncthreads();
            if (t == 0)
                sh.cutoff = pick_digit(sh.hist, cut, sf);
        }
        cg::cluster_group::sync(), cut = *cg::cluster_group::map_shared_rank(&sh.cutoff, 0),
                                   cg::cluster_group::sync();
    }
    return cut;
}
__device__ void cl_emit(const u32* keys, ClSpan sp, int2 wrng, RadixState cut, SegPfx off,
                        i32t* out) {
    const u32 lane = threadIdx.x % 32U;
    const u32 earlier = (1U << lane) - 1U;
    i32t wr = off.chosen + min(off.ties, cut.ties);
    for (i32t base = wrng.x; base < wrng.y && wr < sp.keep; base += 32) {
        const i32t i = base + i32(lane);
        const u32 k = i < wrng.y ? keys[i] : kMaskKey;
        const bool ok = valid_key(k);
        const bool eq = ok && k == cut.thr;
        const u32 eqs = __ballot_sync(kFull, static_cast<int>(eq));
        const bool ch = (ok && k > cut.thr) || (eq && off.ties + __popc(eqs & earlier) < cut.ties);
        const u32 sel = __ballot_sync(kFull, static_cast<int>(ch));
        if (ch)
            out[wr + __popc(sel & earlier)] = sp.first + i;
        off.ties += __popc(eqs), wr += __popc(sel);
    }
}
__global__ void __attribute__((cluster_dims(kClBlocks, 1, 1))) select_cluster_k(IndexPlan p,
                                                                                bool blk) {
    __shared__ ClSel sh;
    extern __shared__ u32 ckeys[];
    const i32t b = i32(cg::cluster_group::block_rank());
    const i32t row = i32(blockIdx.x / kClBlocks);
    const i32t t = i32(threadIdx.x);
    const i32t wid = sel_wid(p, row);
    const i32t cnt = max(0, sel_cnt(wid, blk));
    const i32t keep = keep_for(p, blk);
    auto* out = out_for(p, row, blk);
    if (b == 0)
        for (i32t i = t; i < keep; i += kThreads)
            out[i] = -1;
    if (cnt == 0)
        return;
    if (cnt > kClCap) {
        asm volatile("trap;");
        return;
    }
    const i32t ws = ((cnt + (kClBlocks * kClWarps * 32) - 1) / (kClBlocks * kClWarps * 32)) * 32;
    const ClSpan sp{b * ws * kClWarps, max(0, min(ws * kClWarps, cnt - (b * ws * kClWarps))), keep};
    const SelScores sc{p.scores + (i64(row) * p.score_stride), wid, blk};
    for (i32t i = t; i < sp.local; i += kThreads)
        ckeys[i] = ord_key(sel_score(sc, sp.first + i));
    __syncthreads();
    const RadixState cut = cnt > keep ? cl_cutoff(sh, ckeys, sp) : RadixState{kMaskKey, 0};
    const i32t wb = (t / 32) * ws;
    const i32t we = min(wb + ws, sp.local);
    SegPfx cnts{};
    for (i32t base = wb; base < we; base += 32) {
        const i32t i = base + (t % 32);
        const u32 k = i < we ? ckeys[i] : kMaskKey;
        const bool ok = valid_key(k);
        cnts.chosen += __popc(__ballot_sync(kFull, static_cast<int>(ok && k > cut.thr)));
        cnts.ties += __popc(__ballot_sync(kFull, static_cast<int>(ok && k == cut.thr)));
    }
    if (t % 32 == 0)
        sh.warps[t / 32] = cnts;
    __syncthreads();
    if (t == 0) {
        SegPfx tot{};
        for (const auto& wp : sh.warps)
            add_pfx(tot, wp);
        sh.total = tot;
    }
    cg::cluster_group::sync();
    SegPfx off{};
    for (i32t o = 0; o < b; ++o)
        add_pfx(off, *cg::cluster_group::map_shared_rank(&sh.total, o));
    for (i32t o = 0; o < t / 32; ++o)
        add_pfx(off, sh.warps[o]);
    cl_emit(ckeys, sp, {wb, we}, cut, off, out), cg::cluster_group::sync();
}
__global__ void choose_selector_k(cudaGraphConditionalHandle route, IndexPlan p) {
    __shared__ cub::BlockReduce<i32t, kThreads>::TempStorage tmp;
    const auto t = i32(threadIdx.x);
    i32t len = 0;
    for (i32t r = t; r < p.rows; r += kThreads)
        len = max(len, min(p.spans[r].global_visible, p.max_visible));
    const i32t peak = cub::BlockReduce<i32t, kThreads>(tmp).Reduce(len, cuda::maximum<i32t>{});
    if (t == 0)
        cudaGraphSetConditional(route, peak <= kClCap ? 0U : 1U);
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
template <class Compact, class Stock>
cudaError_t capture_route(IndexPlan p, cudaStream_t stream, GraphDeps gd, const Compact& compact,
                          const Stock& stock) {
    cudaGraphConditionalHandle handle{};
    if (const auto s = cudaGraphConditionalHandleCreate(&handle, gd.parent, 0, 0); s != cudaSuccess)
        return s;
    void* args[] = {&handle, &p};
    cudaGraphNodeParams sel{};
    cudaGraphNodeParams br{};
    sel.type = cudaGraphNodeTypeKernel,
    sel.kernel.func = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(&choose_selector_k)),
    sel.kernel.gridDim = 1, sel.kernel.blockDim = kThreads, sel.kernel.kernelParams = args;
    cudaGraphNode_t pred{};
    cudaGraphNode_t disp{};
    if (const auto s = cudaGraphAddNode(&pred, gd.parent, gd.deps, gd.edges, gd.count, &sel);
        s != cudaSuccess)
        return s;
    br.type = cudaGraphNodeTypeConditional, br.conditional.handle = handle,
    br.conditional.type = cudaGraphCondTypeSwitch, br.conditional.size = 2;
    cudaStream_t bs{};
    auto st = cudaGraphAddNode(&disp, gd.parent, &pred, nullptr, 1, &br);
    st = st == cudaSuccess ? cudaStreamCreateWithFlags(&bs, cudaStreamNonBlocking) : st;
    st = st == cudaSuccess ? cap_branch(bs, br.conditional.phGraph_out[0], compact) : st;
    st = st == cudaSuccess ? cap_branch(bs, br.conditional.phGraph_out[1], stock) : st;
    if (bs != nullptr) {
        const auto d = cudaStreamDestroy(bs);
        st = st == cudaSuccess ? d : st;
    }
    st = st == cudaSuccess ? cudaStreamUpdateCaptureDependencies(stream, &disp, nullptr, 1,
                                                                 cudaStreamSetCaptureDependencies)
                           : st;
    if (st != cudaSuccess && ((disp != nullptr && cudaGraphDestroyNode(disp) != cudaSuccess) ||
                              cudaGraphDestroyNode(pred) != cudaSuccess))
        return cudaErrorStreamCaptureInvalidated;
    return st;
}
bool compact_plan(const IndexPlan& p, float sc) {
    static const bool ok = [] {
        int d = 0;
        return cudaDriverGetVersion(&d) == cudaSuccess && d >= 13000;
    }();
    if (!ok || p.rows < 6 || p.rows > 144 || p.heads != kHeads || p.top_k != 512 ||
        p.candidates != nullptr || p.physical_map_offset >= 0 || p.paged64_keys == 0 ||
        p.physical_page_count <= 0 || p.keys == nullptr || p.pages == nullptr || sc != 1.0F / 64.0F)
        return false;
    return p.candidate_output != nullptr
               ? p.candidate_count == max_candidate_blocks && p.page_rows == 256 &&
                     p.max_visible == kMaxVis
               : p.candidate_count == 0 && p.page_rows == 128 && p.max_visible == kMaxVis / 2;
}
bool config_cluster() {
    static std::atomic<uint64_t> ready{0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess)
        return false;
    const uint64_t bit = dev >= 0 && dev < 64 ? (uint64_t{1} << static_cast<unsigned>(dev)) : 0;
    if (bit != 0 && (ready.load(std::memory_order_acquire) & bit) != 0)
        return true;
    int sup = 0;
    if (cudaDeviceGetAttribute(&sup, cudaDevAttrClusterLaunch, dev) != cudaSuccess || sup == 0 ||
        cudaFuncSetAttribute(select_cluster_k, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kRowsPerBlk * sizeof(u32)) != cudaSuccess)
        return false;
    if (bit != 0)
        ready.fetch_or(bit, std::memory_order_release);
    return true;
}
#endif
void launch_selection(IndexPlan p, bool blk, cudaStream_t stream) {
    const i32t lim = sel_cnt(p.score_stride, blk);
    if (lim <= kSingleCap && config_single()) {
        const size_t smem = static_cast<size_t>(std::max(1, lim)) * sizeof(u32);
        select_single_k<<<p.rows, kThreads, smem, stream>>>(p, blk);
        if (p.candidates != nullptr)
            order_pos_k<<<p.rows, kThreads, 0, stream>>>(p);
        return;
    }
#if CUDART_VERSION >= 13000
    if (lim <= kClCap && p.candidates == nullptr && config_cluster()) {
        const i32t per = std::min(kRowsPerBlk, ((lim + 2047) / 2048) * 256);
        select_cluster_k<<<p.rows * kClBlocks, kThreads,
                           static_cast<size_t>(std::max(1, per)) * sizeof(u32), stream>>>(p, blk);
        return;
    }
#endif
    const i32t segs = std::max(1, (lim + kSelTile - 1) / kSelTile);
    auto* st = static_cast<RadixState*>(p.selection_scratch);
    const ParSel w{st, reinterpret_cast<i32t*>(st + p.rows), segs};
    const dim3 g(segs, p.rows);
    for (u32 pass = 0; pass < 4; ++pass) {
        const u32 sh = 24U - (pass * 8U);
        radix_hist_k<<<g, kThreads, 0, stream>>>(p, w, blk, sh),
            radix_thr_k<<<p.rows, kThreads, 0, stream>>>(p, w, blk, sh);
    }
    count_sel_k<<<g, kThreads, 0, stream>>>(p, w, blk),
        prefix_sel_k<<<p.rows, kThreads, 0, stream>>>(p, w, blk),
        emit_sel_k<<<g, kThreads, 0, stream>>>(p, w, blk);
    if (p.candidates != nullptr)
        order_pos_k<<<p.rows, kThreads, 0, stream>>>(p);
}
cudaError_t select_index(const uint8_t* q, const void* w, IndexPlan p, float sc, size_t scratch,
                         cudaStream_t stream) {
    if (p.rows == 0)
        return cudaSuccess;
    if (!valid_plan(q, w, p, sc))
        return cudaErrorInvalidValue;
    const bool pg_ok = scratch != 0 && p.paged64_keys != 0 && p.physical_page_count > 0 &&
                       (p.page_rows == 128 || p.page_rows == 256) && p.top_k == 512;
    const size_t sb = static_cast<size_t>(p.rows) * p.score_stride * sizeof(float);
    if (pg_ok && p.candidates != nullptr && p.candidate_count == max_candidate_blocks &&
        p.score_stride == kRestrW && p.rows >= 24 && p.rows <= 144 && sc == 1.0F / 64.0F &&
        detail::restricted_index_workspace(p.rows) <= sb + scratch &&
        detail::restricted_index_supported())
        return detail::launch_restricted_index(q, w, p, stream);
    if (pg_ok && p.physical_map_offset >= 0 && p.rows >= 32 && p.rows <= 256 &&
        p.score_stride >= 16384 && p.candidates == nullptr && p.candidate_output == nullptr &&
        detail::paged_index_score_supported()) {
        if (const auto s = detail::launch_paged_index_score(q, w, p, sc, stream); s != cudaSuccess)
            return s;
    } else {
        launch_mxfp4(q, w, p, sc, stream);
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
                           cudaStream_t stream, [[maybe_unused]] bool cl_prod) {
    const bool restr = p.candidates != nullptr;
    const i32t stride = restr ? kRestrW : p.max_visible;
    auto bat = std::min(p.rows, kBudget / stride);
    if (bat < p.rows && bat >= 4)
        bat = (bat / 4) * 4;
    p.score_stride = stride, p.scores = static_cast<float*>(ws),
    p.selection_scratch = p.scores + (i64(bat) * stride);
    const auto sb =
        sel_scratch_bytes(p.rows, i32(std::min(i64(p.rows) * stride, int64_t{kBudget})));
    const auto* hw = static_cast<const bf16*>(w);
    for (i32t f = 0; f < p.rows; f += bat) {
        IndexPlan t = p;
        t.rows = std::min(bat, p.rows - f), t.spans += f, t.selected += i64(f) * p.top_k;
        const auto coff = i64(f) * p.candidate_count;
        const auto hoff = i64(f) * p.heads;
        if (restr)
            t.candidates += coff;
        else if (t.candidate_output != nullptr)
            t.candidate_output += coff;
#if CUDART_VERSION >= 13000
        if (cl_prod) {
            launch_mxfp4(q + (hoff * index_row_bytes), hw + hoff, t, sc, stream);
            select_cluster_k<<<t.rows * kClBlocks, kThreads, kRowsPerBlk * sizeof(u32), stream>>>(
                t, false);
            select_cluster_k<<<t.rows * kClBlocks, kThreads,
                               (kRowsPerBlk / candidate_block_width) * sizeof(u32), stream>>>(t,
                                                                                              true);
            if (const auto s = cudaGetLastError(); s != cudaSuccess)
                return s;
            continue;
        }
#endif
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
    const auto st = restricted ? kRestrW : max_visible;
    const auto elems = std::min(i64(rows) * st, int64_t{kBudget});
    return (static_cast<size_t>(elems) * sizeof(float)) + sel_scratch_bytes(rows, i32(elems));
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
        return launch_bounded(queries, weights, plan, weight_scale, workspace, on, false);
    };
#if CUDART_VERSION >= 13000
    if (stream != nullptr && compact_plan(plan, weight_scale)) {
        cudaStreamCaptureStatus cap{};
        GraphDeps gd{};
        const auto insp = cudaStreamGetCaptureInfo(stream, &cap, nullptr, &gd.parent, &gd.deps,
                                                   &gd.edges, &gd.count);
        if (insp == cudaSuccess && cap == cudaStreamCaptureStatusActive) {
            const bool prod = plan.candidate_output != nullptr;
            auto st = cudaErrorNotSupported;
            if (config_single() && config_cluster()) {
                auto sp = plan;
                sp.max_visible = kClCap;
                st = capture_route(
                    plan, stream, gd,
                    [&](cudaStream_t on) {
                        return launch_bounded(queries, weights, sp, weight_scale, workspace, on,
                                              prod);
                    },
                    stock);
            }
            if (st == cudaSuccess || st == cudaErrorStreamCaptureInvalidated)
                return st;
            static_cast<void>(cudaGetLastError());
        } else if (insp != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
        }
    }
#endif
    return stock(stream);
}
}
