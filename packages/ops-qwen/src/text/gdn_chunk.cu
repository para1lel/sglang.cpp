#include "sglang/text/gdn/gdn_chunk.cuh"
#include "sglang/ops/sm100_host.h"
#include <algorithm>
#include <mma.h>
#include <type_traits>
namespace sglang::gdn_chunk {
namespace {
namespace mma = nvcuda::wmma;
using sz = std::size_t;
constexpr int D = text_gdn_head_dim;
constexpr int warps = 4;
constexpr int threads = warps * 32;
constexpr int T = rows / tile;
constexpr int KS = D + (tile / 2);
constexpr int VE = sizeof(uint4) / sizeof(Bf16);
static_assert(D == warps * 2 * tile);
struct ChunkRows {
    int first, valid;
};
struct PreparedMatrices {
    Bf16 *inverse, *scores;
};
struct PrepareWarp {
    int warp, lane;
};
using ARow = mma::fragment<mma::matrix_a, tile, tile, tile, Bf16, mma::row_major>;
using BCol = mma::fragment<mma::matrix_b, tile, tile, tile, Bf16, mma::col_major>;
using Acc = mma::fragment<mma::accumulator, tile, tile, tile, float>;
template <typename S, int PrepThr>
__device__ __forceinline__ void stage_qk(Bf16* dst, const Bf16* conv, ChunkRows rng, int qkh) {
    constexpr int vpr = D / VE;
    for (int v = static_cast<int>(threadIdx.x); v < 2 * rows * vpr; v += PrepThr) {
        const int row = v / vpr;
        const int pos = row % rows;
        const int comp = (v % vpr) * VE;
        uint4 val{};
        if (pos < rng.valid) {
            const auto idx = static_cast<sz>(rng.first) + pos;
            val = *reinterpret_cast<const uint4*>(conv + idx * S::qkv_width +
                                                  (row / rows) * S::qk_width + qkh * D + comp);
        }
        *reinterpret_cast<uint4*>(dst + (static_cast<sz>(row) * KS) + comp) = val;
    }
}
template <int Stride>
__device__ __forceinline__ void store_grouped_matrices(Matrices& m, PreparedMatrices st, int thr) {
    __syncthreads();
    static_assert(rows % 2 == 0 && Stride % 2 == 0);
    for (int i = thr * 2; i < rows * rows; i += 2 * threads) {
        const int off = (i / rows * Stride) + (i % rows);
        *reinterpret_cast<__nv_bfloat162*>(m.inverse + i) =
            *reinterpret_cast<const __nv_bfloat162*>(st.inverse + off);
        *reinterpret_cast<__nv_bfloat162*>(m.scores + i) =
            *reinterpret_cast<const __nv_bfloat162*>(st.scores + off);
    }
}
template <int SH>
__device__ __forceinline__ void segment_qk_dots(const Bf16* qk, float* dots, int warp) {
    for (int task = warp; task < 2 * T * T; task += warps * SH) {
        const int pl = task / (T * T);
        const int tgt = (task / T % T) * tile;
        const int src = (task % T) * tile;
        if (src > tgt)
            continue;
        Acc res;
        mma::fill_fragment(res, 0.0F);
#pragma unroll
        for (int k = 0; k < D; k += tile) {
            ARow lhs;
            BCol rhs;
            mma::load_matrix_sync(lhs, qk + (static_cast<sz>((pl * rows) + tgt) * KS) + k, KS);
            mma::load_matrix_sync(rhs, qk + (static_cast<sz>(rows + src) * KS) + k, KS);
            mma::mma_sync(res, lhs, rhs, res);
        }
        mma::store_matrix_sync(dots + (static_cast<sz>((pl * rows) + tgt) * rows) + src, res, rows,
                               mma::mem_row_major);
    }
}
template <int Stride>
__device__ __forceinline__ void invert_lower(const float (&lower)[rows][rows], PreparedMatrices st,
                                             PrepareWarp p) {
    for (int i = (p.warp * 32) + p.lane; i < rows * rows; i += threads)
        if (i / rows < i % rows)
            st.scores[(i / rows * Stride) + (i % rows)] = __float2bfloat16(0.0F);
    __syncthreads();
    for (int col = p.warp; col < rows; col += warps) {
        float inv = p.lane == col ? 1.0F : 0.0F;
        for (int piv = col; piv < rows - 1; ++piv) {
            const float solved = __shfl_sync(0xffffffffU, inv, piv);
            if (p.lane > piv)
                inv = fmaf(-lower[piv][p.lane], solved, inv);
        }
        st.inverse[(p.lane * Stride) + col] = __float2bfloat16(inv);
    }
}
template <typename S, int SH>
__device__ __forceinline__ void prepare_segment(int count, const Bf16* conv, const float2* gates,
                                                Matrices* mats) {
    const int first = static_cast<int>(blockIdx.y * rows);
    if (first >= count)
        return;
    __shared__ alignas(32) Bf16 qk[2 * rows * KS];
    __shared__ alignas(32) float dots[2 * rows * rows];
    __shared__ float lower[SH][rows][rows];
    __shared__ float decay[SH][rows];
    __shared__ float beta[SH][rows];
    const int fh = blockIdx.x * SH;
    const int valid = min(count - first, rows);
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const auto lane = threadIdx.x % 32;
    auto* chunk = mats + blockIdx.y * S::value_heads + fh;
    stage_qk<S, threads * SH>(qk, conv, {first, valid}, fh / S::heads_per_qk);
    if (warp < SH) {
        const auto g = lane < static_cast<unsigned>(valid)
                           ? gates[(first + lane) * S::value_heads + fh + warp]
                           : make_float2(1.0F, 0.0F);
        decay[warp][lane] = g.x;
        beta[warp][lane] = g.y;
        chunk[warp].beta[lane] = g.y;
    }
    __syncthreads();
    segment_qk_dots<SH>(qk, dots, warp);
    __syncthreads();
    constexpr bool grp = SH > 1;
    constexpr int stride = rows + (grp ? 2 : 0);
    constexpr int psz = rows * stride;
    static_assert(2 * SH * psz <= 2 * rows * KS);
    if (warp < SH) {
        auto& m = chunk[warp];
        auto* sc = grp ? qk + (static_cast<sz>(warp) * psz) : m.scores;
        float prod = 1.0F;
        for (int src = static_cast<int>(lane); src >= 0; --src) {
            const auto idx = (lane * rows) + static_cast<unsigned>(src);
            lower[warp][src][lane] = src < static_cast<int>(lane)
                                         ? prod * beta[warp][lane] * dots[(rows * rows) + idx]
                                         : 0.0F;
            sc[(lane * stride) + src] = __float2bfloat16(prod * dots[idx]);
            if (lane == rows - 1)
                m.tail[src] = prod;
            prod *= decay[warp][src];
        }
        m.initial[lane] = prod;
    }
    const int vh = grp ? warp / warps : 0;
    const int hw = warp % warps;
    auto& m = chunk[vh];
    PreparedMatrices st{m.inverse, m.scores};
    if constexpr (grp) {
        const auto h = static_cast<sz>(vh);
        st = {qk + ((SH + h) * psz), qk + (h * psz)};
    }
    invert_lower<stride>(lower[vh], st, {hw, static_cast<int>(lane)});
    if constexpr (grp)
        store_grouped_matrices<stride>(m, st, (hw * 32) + static_cast<int>(lane));
}
template <typename S = GdnFull, int SH = 1>
__global__ void prepare(int count, const Bf16* conv, const float2* gates, Matrices* mats) {
    prepare_segment<S, SH>(count, conv, gates, mats);
}
template <typename S = GdnFull>
__global__ void prepare_segments(const __grid_constant__ Segments segs) {
    const auto& s = segs.values[blockIdx.z];
    prepare_segment<S, S::heads_per_qk>(s.count, s.convolved, s.gates, s.matrices);
}
namespace warp_mma {
constexpr int C = 8;
constexpr int block_warps = 8;
constexpr int block_threads = block_warps * 32;
constexpr int MS = rows + VE;
constexpr int KT = D / tile;
constexpr int vsw = 4;
using Pair = __nv_bfloat162;
struct OperandA {
    unsigned int f[4];
};
struct OperandB {
    unsigned int f[2];
};
struct Result {
    float f[4]{};
};
struct Stage {
    alignas(32) Bf16 qk[2 * rows * KS];
    alignas(32) Bf16 inverse[rows * MS];
    alignas(32) Bf16 scores[rows * MS];
    float initial[rows], tail[rows], beta[rows];
};
struct PipelinedStage : Stage {
    alignas(32) Bf16 values[rows * vsw * C];
    alignas(32) Bf16 scaled[rows * KS];
};
struct SolveInputs {
    const Bf16 *matrix, *operand;
};
struct ChunkPlacement {
    ChunkRows range;
    int head, first_feature;
};
struct StateUpdate {
    const Bf16 *scaled_keys, *corrections;
    float retention;
};
constexpr int dynamic_bytes = 2 * sizeof(Stage);
constexpr int two_frame_bytes = 2 * sizeof(PipelinedStage);
template <bool Trans, int Stride>
__device__ __forceinline__ OperandA load_a(const Bf16* data, int lane) {
    const int mat = lane / 8;
    const int row = (lane % 8) + (8 * (Trans ? mat / 2 : mat % 2));
    const int col = 8 * (Trans ? mat % 2 : mat / 2);
    const auto addr = static_cast<unsigned>(
        __cvta_generic_to_shared(data + (static_cast<sz>(row) * Stride) + col));
    OperandA op{};
    auto& f = op.f;
    if constexpr (Trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
                     : "r"(addr));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
                     : "r"(addr));
    return op;
}
__device__ __forceinline__ OperandB load_b(const Bf16* data, int lane) {
    const auto addr =
        static_cast<unsigned>(__cvta_generic_to_shared(data + (static_cast<sz>(lane % 16) * C)));
    OperandB op{};
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(op.f[0]), "=r"(op.f[1])
                 : "r"(addr));
    return op;
}
__device__ __forceinline__ void accumulate(Result& r, OperandA a, OperandB b) {
    auto& f = r.f;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(f[0]), "+f"(f[1]), "+f"(f[2]), "+f"(f[3])
                 : "r"(a.f[0]), "r"(a.f[1]), "r"(a.f[2]), "r"(a.f[3]), "r"(b.f[0]), "r"(b.f[1]));
}
__device__ __forceinline__ int rrow(int lane, int e) {
    return (lane / 4) + ((e / 2) * 8);
}
__device__ __forceinline__ int rcol(int lane, int e) {
    return ((lane % 4) * 2) + (e % 2);
}
__device__ __forceinline__ void store_bf16(Bf16* dst, Result r, int lane) {
    const int col = rcol(lane, 0);
#pragma unroll
    for (int e = 0; e < 4; e += 2)
        *reinterpret_cast<Pair*>(dst + (static_cast<sz>(rrow(lane, e)) * C) + col) =
            __floats2bfloat162_rn(r.f[e], r.f[e + 1]);
}
__device__ __forceinline__ void project(const Stage& st, const Bf16* state, int lane,
                                        Result (&proj)[2 * T]) {
#pragma unroll
    for (int k = 0; k < KT; ++k) {
        const auto rhs = load_b(state + (static_cast<sz>(k) * tile * C), lane);
#pragma unroll
        for (int t = 0; t < 2 * T; ++t)
            accumulate(proj[t],
                       load_a<false, KS>(st.qk + (static_cast<sz>(t) * tile * KS) +
                                             (static_cast<sz>(k) * tile),
                                         lane),
                       rhs);
    }
}
__device__ __forceinline__ void solve(SolveInputs in, int lane, Result (&res)[T]) {
#pragma unroll
    for (int s = 0; s < T; ++s) {
        const auto rhs = load_b(in.operand + (static_cast<sz>(s) * tile * C), lane);
#pragma unroll
        for (int t = s; t < T; ++t)
            accumulate(res[t],
                       load_a<false, MS>(in.matrix + (static_cast<sz>(t) * tile * MS) +
                                             (static_cast<sz>(s) * tile),
                                         lane),
                       rhs);
    }
}
__device__ __forceinline__ void copy_async(Bf16* dst, const Bf16* src, int bytes) {
    const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(bytes)
                 : "memory");
}
template <typename S, int BW, typename Frame>
__device__ __forceinline__ void prefetch(Frame& dst, const Matrices& mat, const Bf16* conv,
                                         ChunkPlacement p, int thr) {
    constexpr int vpr = D / VE;
    for (int v = thr; v < 2 * rows * vpr; v += BW * 32) {
        const int row = v / vpr;
        const int pos = row % rows;
        const int col = (v % vpr) * VE;
        const int feat = (row / rows) * S::qk_width + p.head / S::heads_per_qk * D + col;
        const auto off = static_cast<sz>(p.range.first) + min(pos, p.range.valid - 1);
        copy_async(dst.qk + row * KS + col, conv + off * S::qkv_width + feat,
                   pos < p.range.valid ? sizeof(uint4) : 0);
    }
    if constexpr (std::is_same_v<Frame, PipelinedStage>) {
        static_assert(BW == vsw);
        constexpr int w = BW * C;
        constexpr int vecs = w / VE;
        static_assert(rows * vecs == BW * 32);
        const int pos = thr / vecs;
        const int comp = (thr % vecs) * VE;
        const auto off = static_cast<sz>(p.range.first) + min(pos, p.range.valid - 1);
        copy_async(dst.values + pos * w + comp,
                   conv + off * S::qkv_width + 2 * S::qk_width + p.first_feature + comp,
                   pos < p.range.valid ? sizeof(uint4) : 0);
    }
    for (int i = thr * VE; i < rows * rows; i += BW * 32 * VE) {
        const int off = (i / rows * MS) + (i % rows);
        copy_async(dst.inverse + off, mat.inverse + i, sizeof(uint4));
        copy_async(dst.scores + off, mat.scores + i, sizeof(uint4));
    }
    if (thr < rows) {
        dst.initial[thr] = mat.initial[thr];
        dst.tail[thr] = mat.tail[thr];
        dst.beta[thr] = mat.beta[thr];
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ float2 unpack_pair(const Bf16* src) {
    const auto bits = *reinterpret_cast<const unsigned*>(src);
    return {
        __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(bits))),
        __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(bits >> 16))),
    };
}
template <bool Grp, int BW>
__device__ __forceinline__ void scale_keys(const Stage& st, Bf16* sk, int thr) {
    constexpr int el = Grp ? 2 : 1;
    for (int i = el * thr; i < rows * D; i += el * BW * 32) {
        const int pos = i / D;
        const int off = (pos * KS) + (i % D);
        const auto* key = &st.qk[(rows * KS) + off];
        const float tail = st.tail[pos];
        if constexpr (Grp) {
            const auto k = unpack_pair(key);
            *reinterpret_cast<Pair*>(sk + off) = __floats2bfloat162_rn(tail * k.x, tail * k.y);
        } else {
            sk[off] = __float2bfloat16(tail * __bfloat162float(*key));
        }
    }
}
template <typename S, int BW>
__device__ __forceinline__ void stage_tiles(int count, int head, int ff, const Bf16* conv,
                                            const Matrices* mats, PipelinedStage* frames) {
    constexpr int pt = BW * 32;
    const int thr = threadIdx.x - pt;
    for (int ch = 0; ch < (count + rows - 1) / rows; ++ch) {
        const int first = ch * rows;
        auto& f = frames[ch % 2];
        prefetch<S, BW>(f, mats[ch * S::value_heads + head], conv,
                        {{first, min(count - first, rows)}, head, ff}, thr);
        asm volatile("cp.async.wait_group 0; bar.sync 1, %0;" ::"n"(pt) : "memory");
        scale_keys<true, BW>(f, f.scaled, thr);
        asm volatile("bar.sync 2;" ::: "memory");
    }
}
template <typename S, bool Grp, typename Frame>
__device__ __forceinline__ void write_residual(const Frame& st, const Bf16* conv,
                                               const Result (&proj)[2 * T], ChunkRows rng, int feat,
                                               int lane, Bf16* work) {
#pragma unroll
    for (int task = 0; task < T; ++task) {
        Result res;
#pragma unroll
        for (int e = 0; e < 4; e += Grp ? 2 : 1) {
            const int pos = (task * tile) + rrow(lane, e);
            if (pos >= rng.valid)
                continue;
            const auto* tgt = conv + (static_cast<sz>(rng.first) + pos) * S::qkv_width +
                              2 * S::qk_width + feat + rcol(lane, e);
            if constexpr (std::is_same_v<Frame, PipelinedStage>)
                tgt = st.values + pos * (vsw * C) + (threadIdx.x / 32) * C + rcol(lane, e);
            const float b = st.beta[pos];
            const float init = st.initial[pos];
            const auto& p = proj[T + task];
            if constexpr (Grp) {
                const auto v = unpack_pair(tgt);
                res.f[e] = b * (v.x - (init * p.f[e]));
                res.f[e + 1] = b * (v.y - (init * p.f[e + 1]));
            } else {
                res.f[e] = b * (__bfloat162float(*tgt) - init * p.f[e]);
            }
        }
        store_bf16(work + (static_cast<sz>(task) * tile * C), res, lane);
    }
}
template <typename S, bool Grp>
__device__ __forceinline__ void write_observable(const Stage& st, const Bf16* work,
                                                 const Result (&proj)[2 * T], ChunkRows rng,
                                                 int feat, int lane, Bf16* obs) {
    Result out[T];
    solve({st.scores, work}, lane, out);
#pragma unroll
    for (int task = 0; task < T; ++task) {
#pragma unroll
        for (int e = 0; e < 4; e += Grp ? 2 : 1) {
            const int pos = (task * tile) + rrow(lane, e);
            if (pos >= rng.valid)
                continue;
            constexpr float qs = 0.08838834764831845F;
            const float v0 = fmaf(st.initial[pos], proj[task].f[e], out[task].f[e]);
            auto* dst =
                obs + (static_cast<sz>(rng.first) + pos) * S::value_width + feat + rcol(lane, e);
            if constexpr (Grp) {
                const float v1 = fmaf(st.initial[pos], proj[task].f[e + 1], out[task].f[e + 1]);
                *reinterpret_cast<Pair*>(dst) = __floats2bfloat162_rn(qs * v0, qs * v1);
            } else {
                *dst = __float2bfloat16(qs * v0);
            }
        }
    }
}
__device__ __forceinline__ void advance_state(StateUpdate u, int lane, Result (&acc)[KT]) {
#pragma unroll
    for (auto& r : acc) {
#pragma unroll
        for (auto& v : r.f)
            v *= u.retention;
    }
#pragma unroll
    for (int s = 0; s < T; ++s) {
        const auto rhs = load_b(u.corrections + (static_cast<sz>(s) * tile * C), lane);
#pragma unroll
        for (int k = 0; k < KT; ++k)
            accumulate(acc[k],
                       load_a<true, KS>(u.scaled_keys + (static_cast<sz>(s) * tile * KS) +
                                            (static_cast<sz>(k) * tile),
                                        lane),
                       rhs);
    }
}
__device__ __forceinline__ void store_carry(float* dst, int lane, const Result (&acc)[KT]) {
#pragma unroll
    for (int k = 0; k < KT; ++k) {
#pragma unroll
        for (int e = 0; e < 4; ++e)
            dst[(rcol(lane, e) * D) + (k * tile) + rrow(lane, e)] = acc[k].f[e];
    }
}
__device__ __forceinline__ void store_checkpoints(const gdn_prefill::Checkpoints& cp, int& next,
                                                  int last, int feat, int lane,
                                                  const Result (&acc)[KT]) {
    while (next < cp.count && cp.values[next].rows <= last)
        store_carry(cp.values[next++].state.recurrent + (static_cast<sz>(feat) * D), lane, acc);
}
template <typename S, bool Grp, int BW, typename Frame>
__device__ __forceinline__ void wait_and_prefetch(Frame* frames, Bf16* sk, int count,
                                                  ChunkPlacement p, const Bf16* conv,
                                                  const Matrices* mats) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int ch = p.range.first / rows;
    if (const int nxt = p.range.first + rows; nxt < count)
        prefetch<S, BW>(frames[(ch + 1) % 2], mats[(ch + 1) * S::value_heads + p.head], conv,
                        {{nxt, min(count - nxt, rows)}, p.head, p.first_feature},
                        static_cast<int>(threadIdx.x));
    scale_keys<Grp, BW>(frames[ch % 2], sk, static_cast<int>(threadIdx.x));
}
__device__ __forceinline__ void load_carry(const float* carry, int lane, Bf16* state,
                                           Result (&acc)[KT]) {
#pragma unroll
    for (int k = 0; k < KT; ++k) {
#pragma unroll
        for (int e = 0; e < 4; ++e)
            acc[k].f[e] = carry[(rcol(lane, e) * D) + (k * tile) + rrow(lane, e)];
        store_bf16(state + (static_cast<sz>(k) * tile * C), acc[k], lane);
    }
}
__device__ __forceinline__ void store_state_tiles(Bf16* state, int lane, const Result (&acc)[KT]) {
#pragma unroll
    for (int k = 0; k < KT; ++k)
        store_bf16(state + (static_cast<sz>(k) * tile * C), acc[k], lane);
}
template <typename S, bool Grp, int BW = block_warps, typename Frame = Stage, bool Pipe = false,
          bool Snap = false>
__device__ __forceinline__ void recur_segment(int count, const Bf16* conv, const Matrices* mats,
                                              float* rec, Bf16* obs,
                                              const gdn_prefill::Checkpoints* cp = nullptr) {
    alignas(32) extern __shared__ unsigned char dynamic_frames[];
    auto* frames = reinterpret_cast<Frame*>(dynamic_frames);
    __shared__ alignas(32) Bf16 sk[rows * KS];
    __shared__ alignas(32) Bf16 states[BW][D * C];
    __shared__ alignas(32) Bf16 workspace[BW][rows * C];
    const int thr = static_cast<int>(threadIdx.x);
    const int warp = thr / 32;
    const int lane = thr % 32;
    const int head = static_cast<int>(blockIdx.x);
    const int ff = (head * D) + (blockIdx.y * BW * C);
    if constexpr (Pipe) {
        if (warp >= BW) {
            stage_tiles<S, BW>(count, head, ff, conv, mats, frames);
            return;
        }
    } else {
        prefetch<S, BW>(frames[0], mats[head], conv, {{0, min(count, rows)}, head, ff}, thr);
    }
    const int feat = ff + (warp * C);
    auto* carry = rec + (static_cast<sz>(feat) * D);
    auto* state = states[warp];
    auto* work = workspace[warp];
    Result acc[KT];
    int next_cp = 0;
    load_carry(carry, lane, state, acc);
    for (int first = 0; first < count; first += rows) {
        const int valid = min(count - first, rows);
        const auto& st = frames[(first / rows) % 2];
        if constexpr (Pipe)
            asm volatile("bar.sync 2;" ::: "memory");
        else
            wait_and_prefetch<S, Grp, BW>(frames, sk, count, {{first, valid}, head, ff}, conv,
                                          mats);
        Result proj[2 * T];
        project(st, state, lane, proj);
        write_residual<S, Grp>(st, conv, proj, {first, valid}, feat, lane, work);
        __syncwarp();
        Result corr[T];
        solve({st.inverse, work}, lane, corr);
        __syncwarp();
#pragma unroll
        for (int t = 0; t < T; ++t)
            store_bf16(work + (static_cast<sz>(t) * tile * C), corr[t], lane);
        __syncwarp();
        if (!Snap || obs != nullptr)
            write_observable<S, Grp>(st, work, proj, {first, valid}, feat, lane, obs);
        if constexpr (Snap)
            store_checkpoints(*cp, next_cp, first + valid - 1, feat, lane, acc);
        if constexpr (Pipe) {
            advance_state({st.scaled, work, st.initial[rows - 1]}, lane, acc);
        } else {
            __syncthreads();
            advance_state({sk, work, st.initial[rows - 1]}, lane, acc);
        }
        if constexpr (Snap)
            store_checkpoints(*cp, next_cp, first + valid, feat, lane, acc);
        if (first + rows < count)
            store_state_tiles(state, lane, acc);
    }
    store_carry(carry, lane, acc);
}
template <typename S = GdnFull, int BW = block_warps, bool Vec = false, bool Pipe = false>
__global__ void recur_warp(int count, const Bf16* conv, const Matrices* mats, float* rec,
                           Bf16* obs) {
    using Frame = std::conditional_t<Pipe, PipelinedStage, Stage>;
    recur_segment<S, Vec, BW, Frame, Pipe>(count, conv, mats, rec, obs);
}
template <typename S, int BW, bool Vec, bool Pipe>
__global__ void recur_warp_checkpoints(int count, const Bf16* conv, const Matrices* mats,
                                       float* rec, Bf16* obs,
                                       const __grid_constant__ gdn_prefill::Checkpoints pts) {
    using Frame = std::conditional_t<Pipe, PipelinedStage, Stage>;
    recur_segment<S, Vec, BW, Frame, Pipe, true>(count, conv, mats, rec, obs, &pts);
}
template <typename S = GdnFull>
__global__ __launch_bounds__(block_threads,
                             3) void recur_segments(const __grid_constant__ Segments segs) {
    const auto& s = segs.values[blockIdx.z];
    recur_segment<S, true>(s.count, s.convolved, s.matrices, s.recurrent, s.observable);
}
template <typename S>
__global__ __launch_bounds__(block_threads, 3) void recur_segment_checkpoints(
    const __grid_constant__ Segments segs, const __grid_constant__ SegmentCheckpoints pts) {
    const auto& s = segs.values[blockIdx.z];
    recur_segment<S, true, block_warps, Stage, false, true>(
        s.count, s.convolved, s.matrices, s.recurrent, s.observable, &pts.values[blockIdx.z]);
}
}
template <typename S = GdnFull> inline sz scratch_bytes(int count) {
    return static_cast<sz>((count + rows - 1) / rows) * S::value_heads * sizeof(Matrices);
}
}
template <typename S> bool eligible(int count, const void* scratch, sz bytes) {
    return count >= min_count && scratch && bytes >= scratch_bytes<S>(count) &&
           reinterpret_cast<std::uintptr_t>(scratch) % alignof(Matrices) == 0;
}
template <typename S, bool Grouped, bool Pipe = false> static Launch recurrence_launch(bool cp) {
    constexpr bool loc = std::is_same_v<S, GdnLocal>;
    constexpr int w = Grouped || !loc ? warp_mma::block_warps : 4;
    constexpr int h = Grouped || Pipe ? S::heads_per_qk : 1;
    const void* prep = Grouped ? reinterpret_cast<const void*>(prepare_segments<S>)
                               : reinterpret_cast<const void*>(prepare<S, h>);
    const void* rec = nullptr;
    if constexpr (Grouped)
        rec = cp ? reinterpret_cast<const void*>(warp_mma::recur_segment_checkpoints<S>)
                 : reinterpret_cast<const void*>(warp_mma::recur_segments<S>);
    else
        rec = cp ? reinterpret_cast<const void*>(warp_mma::recur_warp_checkpoints<S, w, loc, Pipe>)
                 : reinterpret_cast<const void*>(warp_mma::recur_warp<S, w, loc, Pipe>);
    return {
        prep,
        rec,
        h,
        D / (warp_mma::C * w),
        w * (Pipe ? 64 : 32),
        Pipe ? warp_mma::two_frame_bytes : warp_mma::dynamic_bytes,
    };
}
template <typename S> cudaError_t configure(Launch& launch, bool grouped, bool stage_v, bool cp) {
    if (grouped)
        launch = recurrence_launch<S, true>(cp);
    else if constexpr (std::is_same_v<S, GdnLocal>)
        launch = stage_v ? recurrence_launch<S, false, true>(cp) : recurrence_launch<S, false>(cp);
    else
        launch = recurrence_launch<S, false>(cp);
    return sm100_host::configure_dynamic_smem(launch.recurrent, launch.shared_bytes);
}
template <typename S>
static cudaError_t enqueue_chunk(Segments& segs, gdn_prefill::SegmentExtent ext, const Launch& k,
                                 cudaStream_t st, SegmentCheckpoints* pts, bool grouped) {
    auto& s = segs.values[0];
    auto* conv = static_cast<void*>(&s.convolved);
    auto* mats = static_cast<void*>(&s.matrices);
    void* prep_args[] = {&s.count, conv, static_cast<void*>(&s.gates), mats};
    void* rec_args[] = {
        &s.count,
        conv,
        mats,
        static_cast<void*>(&s.recurrent),
        static_cast<void*>(&s.observable),
        pts ? &pts->values[0] : nullptr,
    };
    void* batch_args[] = {&segs, pts};
    const auto chunks = (ext.max_rows + rows - 1) / rows;
    if (const auto err = cudaLaunchKernel(
            k.prepare, dim3(S::value_heads / k.shared_heads, chunks, ext.count),
            dim3(threads * k.shared_heads), grouped ? batch_args : prep_args, 0, st);
        err != cudaSuccess)
        return err;
    return cudaLaunchKernel(k.recurrent, dim3(S::value_heads, k.value_tiles, ext.count),
                            dim3(k.threads), grouped ? batch_args : rec_args, k.shared_bytes, st);
}
template <typename S>
static Segment interior_prefix(const Segment& seg, TextGdnPrefillCheckpoint pt) {
    if (pt.rows >= seg.count || pt.rows % rows == 0)
        return {};
    const int first = pt.rows / rows * rows;
    return {
        pt.rows - first,
        seg.convolved + static_cast<sz>(first) * S::qkv_width,
        seg.gates + first * S::value_heads,
        seg.matrices,
        pt.state.recurrent,
        nullptr,
    };
}
template <typename S>
cudaError_t launch(Segments& segs, gdn_prefill::SegmentExtent ext, const Launch& k, cudaStream_t st,
                   SegmentCheckpoints* cp) {
    const bool grp = ext.count > 1;
    if (const auto err = enqueue_chunk<S>(segs, ext, k, st, cp, grp); err != cudaSuccess || !cp)
        return err;
    SegmentCheckpoints empty{};
    const int cnt = grp ? text_gdn_max_prefill_checkpoints : cp->values[0].count;
    for (int i = 0; i < cnt; ++i) {
        Segments pf{};
        gdn_prefill::SegmentExtent pend{};
        for (int l = 0; l < ext.count; ++l) {
            const auto& pts = cp->values[l];
            if (i < pts.count) {
                if (const auto p = interior_prefix<S>(segs.values[l], pts.values[i]);
                    p.count != 0) {
                    pf.values[pend.count++] = p;
                    pend.max_rows = std::max(pend.max_rows, p.count);
                }
            }
        }
        if (pend.count != 0)
            if (const auto err = enqueue_chunk<S>(pf, pend, k, st, &empty, grp); err != cudaSuccess)
                return err;
    }
    return cudaSuccess;
}
template bool eligible<GdnFull>(int, const void*, sz);
template bool eligible<GdnLocal>(int, const void*, sz);
template cudaError_t configure<GdnFull>(Launch&, bool, bool, bool);
template cudaError_t configure<GdnLocal>(Launch&, bool, bool, bool);
template cudaError_t launch<GdnFull>(Segments&, gdn_prefill::SegmentExtent, const Launch&,
                                     cudaStream_t, SegmentCheckpoints*);
template cudaError_t launch<GdnLocal>(Segments&, gdn_prefill::SegmentExtent, const Launch&,
                                      cudaStream_t, SegmentCheckpoints*);
}
