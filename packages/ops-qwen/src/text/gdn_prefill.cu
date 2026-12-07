#include "sglang/decoder_cuda.cuh"
#include "sglang/text/gdn/gdn_chunk.cuh"
#include "sglang/text/gdn_local.h"
#include "sglang/text/text_cuda_primitives.cuh"
#include <algorithm>
#include <cstddef>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <type_traits>
namespace sglang {
namespace {
using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;
using sz = std::size_t;
using gdn_prefill::Checkpoints;
using gdn_prefill::SegmentCheckpoints;
using gdn_prefill::SegmentExtent;
constexpr int W = 32;
constexpr int D = text_gdn_head_dim;
constexpr int K = D / W;
constexpr int v_rpb = 8;
constexpr int rec_thr = v_rpb * W;
constexpr int v_bph = D / v_rpb;
constexpr int conv_thr = 128;
constexpr int conv_taps = text_gdn_history_taps + 1;
constexpr int pf_rpb = 4;
constexpr float eps = 1.0e-6F;
constexpr float q_scale = 0.08838834764831845F;
constexpr int pair_thr = rec_thr / 2;
constexpr int pair_min_rows = 32;
constexpr int tile_rows = 8;
constexpr int v_pairs = v_rpb / 2;
constexpr int fin_hpb = 4;
constexpr int fin_thr = fin_hpb * W;
static_assert(rec_thr == 2 * D && D % W == 0 && conv_thr == D && conv_taps == 4);
static_assert(
    sizeof(TextGdnMode) == 4 && sizeof(TextGdnWeights) == 32 && alignof(TextGdnWeights) == 8 &&
    sizeof(TextGdnState) == 16 && alignof(TextGdnState) == 8 &&
    sizeof(TextGdnPrefillCheckpoint) == 24 && offsetof(TextGdnPrefillCheckpoint, state) == 8 &&
    sizeof(TextGdnPrefillCheckpoints) == 16 && offsetof(TextGdnPrefillCheckpoints, size) == 8 &&
    std::is_trivially_copyable_v<TextGdnWeights> && std::is_trivially_copyable_v<TextGdnState> &&
    std::is_trivially_copyable_v<decoder::GdnPrefillSegment> &&
    sizeof(decoder::GdnPrefillSegment) == 120 && alignof(decoder::GdnPrefillSegment) == 8 &&
    offsetof(decoder::GdnPrefillSegment, state) == 40 &&
    offsetof(decoder::GdnPrefillSegment, output) == 72 &&
    offsetof(decoder::GdnPrefillSegment, checkpoints) == 104);
struct GateParams {
    float neg_a, dt_bias;
};
struct OrderedQK {
    const float *keys, *queries;
    int stride;
};
struct RawInput {
    const bf16 *qkv, *history;
};
struct RowChannel {
    int row, channel;
};
struct Segment {
    int rows;
    const bf16 *qkv, *z, *b, *a;
    TextGdnState state;
    bf16* workspace;
    float2* gates;
    TextFp8Activation output;
};
struct Segments {
    Segment values[decoder::max_gdn_prefill_segments];
};
struct GdnFinish {
    const bf16 *qkv, *z, *norm, *observable;
    bf16 *history, *output;
};
struct GdnQuantizedInput {
    const bf16 *qkv, *z, *norm, *observable;
};
template <bool G> using LaunchSegments = std::conditional_t<G, Segments, Segment>;
template <bool G> using LaunchCheckpoints = std::conditional_t<G, SegmentCheckpoints, Checkpoints>;
template <bool G>
using PrefillStatus = std::conditional_t<G, std::optional<cudaError_t>, cudaError_t>;
struct NoCheckpoints {};
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = W / 2; off > 0; off /= 2)
        v += __shfl_xor_sync(0xffffffffU, v, off);
    return v;
}
__device__ __forceinline__ float sigmoid(float v) {
    return 1.0F / (1.0F + expf(-v));
}
__device__ __forceinline__ float2 gated_decay(GateParams w, const bf162& in) {
    const float x = __bfloat162float(in.x) + w.dt_bias;
    return {
        expf(w.neg_a * (fmaxf(x, 0.0F) + log1pf(expf(-fabsf(x))))),
        sigmoid(__bfloat162float(in.y)),
    };
}
__device__ __forceinline__ float ordered_row(float (&st)[K], OrderedQK qk, float2 g, float tgt) {
    float pred = 0.0F;
#pragma unroll
    for (int p = 0; p < K; ++p) {
        st[p] *= g.x;
        pred = fmaf(st[p], qk.keys[static_cast<sz>(p) * qk.stride], pred);
    }
    const float corr = g.y * (tgt - warp_sum(pred));
    float res = 0.0F;
#pragma unroll
    for (int p = 0; p < K; ++p) {
        const auto idx = static_cast<sz>(p) * qk.stride;
        st[p] = fmaf(corr, qk.keys[idx], st[p]);
        res = fmaf(st[p], qk.queries[idx], res);
    }
    return warp_sum(res);
}
__device__ __forceinline__ bf16 finish_value(float2 vr, const bf162& nz) {
    const float g = __bfloat162float(nz.y);
    return __float2bfloat16(vr.x * vr.y * __bfloat162float(nz.x) * (g * sigmoid(g)));
}
__device__ __forceinline__ float finish_rms(const bf16* obs, float (&vals)[K]) {
    float sq = 0.0F;
#pragma unroll
    for (int p = 0; p < K; ++p) {
        vals[p] = __bfloat162float(obs[static_cast<sz>(p) * W]);
        sq += warp_sum(vals[p] * vals[p]);
    }
    return rsqrtf((sq / D) + eps);
}
__device__ __forceinline__ void store_checkpoint(const Checkpoints& cp, int& next, RowChannel pt,
                                                 const float (&st)[K]) {
    if (next < cp.count && cp.values[next].rows == pt.row) {
        auto* dst = cp.values[next++].state.recurrent + pt.channel;
#pragma unroll
        for (int p = 0; p < K; ++p)
            dst[static_cast<sz>(p) * W] = st[p];
    }
}
template <typename S> __device__ bf16 raw_sample(RawInput in, int row, int ch) {
    return row < 0 ? in.history[(ch * text_gdn_history_taps) + row + text_gdn_history_taps]
                   : in.qkv[(static_cast<sz>(row) * S::qkv_width) + ch];
}
template <typename S, int Rows>
__device__ __forceinline__ void convolve_rows(RawInput in, const bf16* w, RowChannel pt,
                                              bf16 (&mixed)[Rows]) {
    const auto* t = w + (static_cast<sz>(pt.channel) * conv_taps);
    const float w0 = __bfloat162float(t[0]);
    const float w1 = __bfloat162float(t[1]);
    const float w2 = __bfloat162float(t[2]);
    const float w3 = __bfloat162float(t[3]);
    float s0 = __bfloat162float(raw_sample<S>(in, pt.row - 3, pt.channel));
    float s1 = __bfloat162float(raw_sample<S>(in, pt.row - 2, pt.channel));
    float s2 = __bfloat162float(raw_sample<S>(in, pt.row - 1, pt.channel));
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float cur = __bfloat162float(raw_sample<S>(in, pt.row + r, pt.channel));
        const float v = fmaf(cur, w3, fmaf(s2, w2, fmaf(s1, w1, fmaf(s0, w0, 0.0F))));
        mixed[r] = __float2bfloat16(v * sigmoid(v));
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
}
template <typename S, int Rows, bool Norm>
__device__ __forceinline__ void prepare_rows(const Segment& seg, TextGdnWeights w) {
    constexpr int cb = S::qkv_width / conv_thr;
    constexpr int bpg = cb + Norm;
    constexpr int warps = conv_thr / W;
    const int first = (blockIdx.x / bpg) * Rows;
    const int blk = blockIdx.x % bpg;
    const int feat = static_cast<int>(threadIdx.x);
    if (blk == cb) {
        if (feat < S::value_heads) {
            const GateParams gw{
                -expf(__bfloat162float(w.a_log[feat])),
                __bfloat162float(w.dt_bias[feat]),
            };
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const int idx = (first + r) * S::value_heads + feat;
                seg.gates[idx] = gated_decay(gw, {seg.a[idx], seg.b[idx]});
            }
        }
        return;
    }
    const int ch = (blk * conv_thr) + feat;
    bf16 mixed[Rows];
    convolve_rows<S>({seg.qkv, seg.state.history}, w.convolution, {first, ch}, mixed);
    if (Norm && ch < 2 * S::qk_width) {
        __shared__ float wsq[Rows][warps];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float c = __bfloat162float(mixed[r]);
            const float p = warp_sum(c * c);
            if (feat % W == 0)
                wsq[r][feat / W] = p;
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float sq = 0.0F;
#pragma unroll
            for (int wi = 0; wi < warps; ++wi)
                sq += wsq[r][wi];
            mixed[r] = __float2bfloat16(__bfloat162float(mixed[r]) * rsqrtf(sq + eps));
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r)
        seg.workspace[static_cast<sz>(first + r) * S::qkv_width + ch] = mixed[r];
}
template <typename S> __device__ void finish_history(int n, RawInput in, bf16* hist, int feat) {
#pragma unroll
    for (int t = 0; t < text_gdn_history_taps; ++t)
        hist[(feat * text_gdn_history_taps) + t] =
            raw_sample<S>(in, n - text_gdn_history_taps + t, feat);
}
template <typename S, int Rows, bool Grouped, bool Norm = true>
__global__ void gdn_prefill_prepare(const __grid_constant__ LaunchSegments<Grouped> segs,
                                    TextGdnWeights w) {
    if constexpr (Grouped) {
        const auto& seg = segs.values[blockIdx.z];
        if (static_cast<int>(blockIdx.x) < seg.rows / Rows * (S::qkv_width / conv_thr + Norm))
            prepare_rows<S, Rows, Norm>(seg, w);
    } else {
        prepare_rows<S, Rows, Norm>(segs, w);
    }
}
template <typename S, bool Grouped>
__global__ void gdn_checkpoint_history(const __grid_constant__ LaunchSegments<Grouped> segs,
                                       const __grid_constant__ LaunchCheckpoints<Grouped> checks) {
    const Segment* seg = nullptr;
    const Checkpoints* pts = nullptr;
    if constexpr (Grouped) {
        seg = &segs.values[blockIdx.z];
        pts = &checks.values[blockIdx.z];
        if (static_cast<int>(blockIdx.y) >= pts->count)
            return;
    } else {
        seg = &segs;
        pts = &checks;
    }
    const auto& pt = pts->values[blockIdx.y];
    finish_history<S>(pt.rows, {seg->qkv, seg->state.history}, pt.state.history,
                      (static_cast<int>(blockIdx.x) * conv_thr) + static_cast<int>(threadIdx.x));
}
template <typename S, bool Round>
__device__ __forceinline__ OrderedQK normalize_ordered_qk(const bf16* mixed, int qkh, GateParams gw,
                                                          const Segment& seg, int gidx,
                                                          float2& gate) {
    __shared__ float qk[2][D];
    __shared__ float wsq[rec_thr / W];
    __shared__ float2 sg;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % W;
    const int pl = t / D;
    const int ch = t % D;
    const float c = __bfloat162float(mixed[(pl * S::qk_width) + (qkh * D) + ch]);
    const float p = warp_sum(c * c);
    if (lane == 0)
        wsq[t / W] = p;
    if (t == 0)
        sg = gated_decay(gw, {seg.a[gidx], seg.b[gidx]});
    __syncthreads();
    float sq = 0.0F;
#pragma unroll
    for (int k = 0; k < K; ++k)
        sq += wsq[(pl * K) + k];
    float norm = c * rsqrtf(sq + eps);
    if constexpr (Round)
        norm = __bfloat162float(__float2bfloat16(norm));
    qk[pl][ch] = pl == 0 ? norm * q_scale : norm;
    __syncthreads();
    gate = sg;
    return {&qk[1][lane], &qk[0][lane], W};
}
template <typename S, bool Snap, bool Prep = true, bool Round = true>
__device__ __forceinline__ void recur_ordered(const Segment& seg, TextGdnWeights w, bf16* obs,
                                              const Checkpoints* cp) {
    const int head = static_cast<int>(blockIdx.x / v_bph);
    const int qkh = head / S::heads_per_qk;
    const int lane = static_cast<int>(threadIdx.x % W);
    const int val =
        ((static_cast<int>(blockIdx.x) % v_bph) * v_rpb) + (static_cast<int>(threadIdx.x) / W);
    const int feat = (head * D) + val;
    const int q_off = (qkh * D) + lane;
    const int st_off = (feat * D) + lane;
    auto* st = seg.state.recurrent + st_off;
    GateParams gw{};
    if constexpr (!Prep)
        gw = {-expf(__bfloat162float(w.a_log[head])), __bfloat162float(w.dt_bias[head])};
    float sk[K];
    int next_cp = 0;
#pragma unroll
    for (int p = 0; p < K; ++p)
        sk[p] = st[static_cast<sz>(p) * W];
    for (int r = 0; r < seg.rows; ++r) {
        const auto* mixed = seg.workspace + static_cast<sz>(r) * S::qkv_width;
        const int gidx = r * S::value_heads + head;
        float keys[K];
        float queries[K];
        OrderedQK in{};
        float2 gate;
        if constexpr (Prep) {
            gate = seg.gates[gidx];
#pragma unroll
            for (int p = 0; p < K; ++p) {
                const int k = q_off + (p * W);
                keys[p] = __bfloat162float(mixed[S::qk_width + k]);
                queries[p] = __bfloat162float(mixed[k]) * q_scale;
            }
            in = {keys, queries, 1};
        } else {
            in = normalize_ordered_qk<S, Round>(mixed, qkh, gw, seg, gidx, gate);
        }
        const float sum =
            ordered_row(sk, in, gate, __bfloat162float(mixed[2 * S::qk_width + feat]));
        if (lane == 0)
            obs[static_cast<sz>(r) * S::value_width + feat] = __float2bfloat16(sum);
        if constexpr (Snap)
            store_checkpoint(*cp, next_cp, {r + 1, st_off}, sk);
        if constexpr (!Prep)
            __syncthreads();
    }
#pragma unroll
    for (int p = 0; p < K; ++p)
        st[static_cast<sz>(p) * W] = sk[p];
}
template <typename S, bool Round>
__global__ void gdn_recur(const __grid_constant__ Segment seg, TextGdnWeights w, bf16* obs) {
    recur_ordered<S, false, false, Round>(seg, w, obs, nullptr);
}
__device__ float2 mul2(float2 v, float f) {
    asm("{ .reg .b64 p, fs; mov.b64 p, {%0,%1}; mov.b64 fs, {%2,%2}; "
        "mul.rn.f32x2 p, p, fs; mov.b64 {%0,%1}, p; }"
        : "+f"(v.x), "+f"(v.y)
        : "f"(f));
    return v;
}
__device__ float2 fma2(float2 v, float f, float2 a) {
    asm("{ .reg .b64 p, fs, s; mov.b64 p, {%2,%3}; mov.b64 fs, {%4,%4}; mov.b64 s, {%0,%1}; "
        "fma.rn.f32x2 s, p, fs, s; mov.b64 {%0,%1}, s; }"
        : "+f"(a.x), "+f"(a.y)
        : "f"(v.x), "f"(v.y), "f"(f));
    return a;
}
__device__ float2 add2(float2 v, float2 a) {
    asm("{ .reg .b64 p, s; mov.b64 p, {%2,%3}; mov.b64 s, {%0,%1}; "
        "add.rn.f32x2 s, p, s; mov.b64 {%0,%1}, s; }"
        : "+f"(a.x), "+f"(a.y)
        : "f"(v.x), "f"(v.y));
    return a;
}
__device__ float2 warp_sum2(float2 v) {
    for (int off = W / 2; off > 0; off /= 2)
        v = add2(v,
                 {__shfl_xor_sync(0xffffffffU, v.x, off), __shfl_xor_sync(0xffffffffU, v.y, off)});
    return v;
}
__device__ __forceinline__ void store_paired_carry(float* base, const float2 (&st)[K]) {
#pragma unroll
    for (int p = 0; p < K; ++p) {
        const auto k = static_cast<sz>(p) * W;
        base[k] = st[p].x;
        base[D + k] = st[p].y;
    }
}
struct PairedTile {
    int first;
    int cnt;
    int head;
    int qkh;
    int ff;
};
template <typename S, int Vph>
__device__ __forceinline__ void stage_paired_tile(const bf16* conv, const float2* gates,
                                                  PairedTile t, uint4 (&pqk)[tile_rows][2][Vph],
                                                  float2 (&tg)[tile_rows],
                                                  bf162 (&tt)[tile_rows][v_pairs]) {
    const int thr = static_cast<int>(threadIdx.x);
    constexpr int vpr = 2 * Vph;
#pragma unroll
    for (int i = thr; i < tile_rows * vpr; i += pair_thr)
        if (const int lr = i / vpr; lr < t.cnt) {
            const int pl = i / Vph % 2;
            const auto* m = conv + (static_cast<sz>(t.first) + lr) * S::qkv_width;
            pqk[lr][pl][i % Vph] =
                reinterpret_cast<const uint4*>(m + pl * S::qk_width + t.qkh * D)[i % Vph];
        }
    if (thr < t.cnt * v_pairs) {
        const int lr = thr / v_pairs;
        const int pr = thr % v_pairs;
        const int r = t.first + lr;
        tt[lr][pr] = reinterpret_cast<const bf162*>(conv + static_cast<sz>(r) * S::qkv_width +
                                                    2 * S::qk_width + t.ff)[pr];
        if (pr == 0)
            tg[lr] = gates[r * S::value_heads + t.head];
    }
    __syncthreads();
}
template <typename S, bool Snap>
__device__ __forceinline__ void recur_ordered_paired(int rows, const bf16* conv,
                                                     const float2* gates, float* rec, bf16* obs,
                                                     const Checkpoints* cp) {
    constexpr int vph = D / (sizeof(uint4) / sizeof(bf16));
    __shared__ uint4 pqk[tile_rows][2][vph];
    __shared__ float2 tg[tile_rows];
    __shared__ bf162 tt[tile_rows][v_pairs];
    const int head = static_cast<int>(blockIdx.x / v_bph);
    const int qkh = head / S::heads_per_qk;
    const int thr = static_cast<int>(threadIdx.x);
    const int lane = thr % W;
    const int warp = thr / W;
    const int ff = (head * D) + ((static_cast<int>(blockIdx.x) % v_bph) * v_rpb);
    const int feat = ff + (2 * warp);
    const int st_off = (feat * D) + lane;
    auto* st0 = rec + st_off;
    float2 sk[K];
    int next_cp = 0;
#pragma unroll
    for (int p = 0; p < K; ++p) {
        const auto k = static_cast<sz>(p) * W;
        sk[p] = {st0[k], st0[D + k]};
    }
    for (int first = 0; first < rows; first += tile_rows) {
        const int cnt = min(tile_rows, rows - first);
        stage_paired_tile<S>(conv, gates, {first, cnt, head, qkh, ff}, pqk, tg, tt);
        for (int lr = 0; lr < cnt; ++lr) {
            const auto* qbf = reinterpret_cast<const bf16*>(pqk[lr][0]);
            const auto* kbf = reinterpret_cast<const bf16*>(pqk[lr][1]);
            const auto g = tg[lr];
            float keys[K];
            float queries[K];
            float2 pred{0.0F, 0.0F};
#pragma unroll
            for (int p = 0; p < K; ++p) {
                const int k = (p * W) + lane;
                keys[p] = __bfloat162float(kbf[k]);
                queries[p] = __bfloat162float(qbf[k]) * q_scale;
                sk[p] = mul2(sk[p], g.x);
                pred = fma2(sk[p], keys[p], pred);
            }
            const float2 pv = warp_sum2(pred);
            const auto corr = mul2(add2(__bfloat1622float2(tt[lr][warp]), {-pv.x, -pv.y}), g.y);
            float2 res{0.0F, 0.0F};
#pragma unroll
            for (int p = 0; p < K; ++p) {
                sk[p] = fma2(corr, keys[p], sk[p]);
                res = fma2(sk[p], queries[p], res);
            }
            const float2 out = warp_sum2(res);
            if (lane == 0)
                reinterpret_cast<bf162*>(obs +
                                         (static_cast<sz>(first) + lr) * S::value_width)[feat / 2] =
                    __float22bfloat162_rn(out);
            if constexpr (Snap)
                if (next_cp < cp->count && cp->values[next_cp].rows == first + lr + 1)
                    store_paired_carry(cp->values[next_cp++].state.recurrent + st_off, sk);
        }
        __syncthreads();
    }
    store_paired_carry(st0, sk);
}
template <typename S, bool Paired, bool Snap>
__global__ void gdn_prefill_recur(
    const __grid_constant__ Segment seg, bf16* obs,
    const __grid_constant__ std::conditional_t<Snap, Checkpoints, NoCheckpoints> pts) {
    const Checkpoints* cp = nullptr;
    if constexpr (Snap)
        cp = &pts;
    if constexpr (Paired)
        recur_ordered_paired<S, Snap>(seg.rows, seg.workspace, seg.gates, seg.state.recurrent, obs,
                                      cp);
    else
        recur_ordered<S, Snap>(seg, {}, obs, cp);
}
template <typename S> __global__ void gdn_finish(int rows, GdnFinish f) {
    const int nb = rows * S::value_heads;
    const int ch = static_cast<int>(threadIdx.x);
    const int blk = static_cast<int>(blockIdx.x);
    if (blk >= nb) {
        finish_history<S>(rows, {f.qkv, f.history}, f.history, ((blk - nb) * D) + ch);
        return;
    }
    __shared__ float wsq[K];
    const sz idx = (static_cast<sz>(blk) * D) + ch;
    const float v = __bfloat162float(f.observable[idx]);
    const float p = warp_sum(v * v);
    if (ch % W == 0)
        wsq[ch / W] = p;
    __syncthreads();
    float sq = 0.0F;
#pragma unroll
    for (const float ws : wsq)
        sq += ws;
    f.output[idx] = finish_value({v, rsqrtf((sq / D) + eps)}, {f.norm[ch], f.z[idx]});
}
template <typename S> __host__ __device__ constexpr int quantized_finish_blocks(int rows) {
    return rows * (S::value_heads / fin_hpb) + S::qkv_width / fin_thr;
}
template <typename S>
__device__ __forceinline__ void gdn_write_quantized(int rows, GdnQuantizedInput in, TextGdnState st,
                                                    TextFp8Activation out) {
    static_assert(D == text_fp8_group_size && S::value_heads % fin_hpb == 0);
    const int nb = rows * (S::value_heads / fin_hpb);
    const int blk = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    if (blk >= nb) {
        finish_history<S>(rows, {in.qkv, st.history}, st.history, ((blk - nb) * fin_thr) + t);
        return;
    }
    const int lane = t % W;
    const int grp = (blk * fin_hpb) + (t / W);
    const auto off = (static_cast<sz>(grp) * D) + lane;
    float vals[K];
    const float inv = finish_rms(in.observable + off, vals);
    float mx = 0.0F;
#pragma unroll
    for (int p = 0; p < K; ++p) {
        vals[p] = __bfloat162float(finish_value(
            {vals[p], inv}, {in.norm[lane + (p * W)], in.z[off + (static_cast<sz>(p) * W)]}));
        mx = fmaxf(mx, fabsf(vals[p]));
    }
    const float amax = text_kernel::warp_max(mx);
    float recip = 0.0F;
    if (lane == 0) {
        const float sc = __fdiv_rn(fmaxf(text_kernel::quant_epsilon, amax), text_kernel::fp8_max);
        out.scales[grp] = sc;
        recip = __fdiv_rn(1.0F, sc);
    }
    recip = __shfl_sync(text_kernel::warp_mask, recip, 0);
#pragma unroll
    for (int p = 0; p < K; ++p)
        out.values[off + (static_cast<sz>(p) * W)] =
            __nv_cvt_float_to_fp8(vals[p] * recip, __NV_SATFINITE, __NV_E4M3);
}
template <typename S>
__global__ void gdn_finish_quantized(int rows, GdnQuantizedInput in, TextGdnState st,
                                     TextFp8Activation out) {
    gdn_write_quantized<S>(rows, in, st, out);
}
template <typename S>
__global__ void gdn_finish_segments(const __grid_constant__ Segments segs, const bf16* norm) {
    const auto& seg = segs.values[blockIdx.z];
    if (static_cast<int>(blockIdx.x) < quantized_finish_blocks<S>(seg.rows)) {
        const auto* obs = seg.workspace + static_cast<sz>(seg.rows) * S::qkv_width;
        gdn_write_quantized<S>(seg.rows, {seg.qkv, seg.z, norm, obs}, seg.state, seg.output);
    }
}
bool pack_checkpoints(int rows, TextGdnState active, TextGdnPrefillCheckpoints in,
                      Checkpoints& res) {
    if (in.size < 0 || in.size > text_gdn_max_prefill_checkpoints ||
        (in.size != 0 && (in.data == nullptr)))
        return false;
    int prev = 0;
    res.count = 0;
    for (int i = 0; i < in.size; ++i) {
        const auto& pt = in.data[i];
        if (pt.rows <= prev || pt.rows > rows || (pt.state.history == nullptr) ||
            (pt.state.recurrent == nullptr) || pt.state.history == active.history ||
            pt.state.recurrent == active.recurrent)
            return false;
        for (int j = 0; j < res.count; ++j)
            if (pt.state.history == res.values[j].state.history ||
                pt.state.recurrent == res.values[j].state.recurrent)
                return false;
        res.values[res.count++] = pt;
        prev = pt.rows;
    }
    return true;
}
template <typename S>
cudaError_t launch_prepare(Segments& segs, SegmentExtent ext, TextGdnWeights w, bool norm,
                           cudaStream_t st) {
    const bool four = norm && ext.max_rows >= gdn_chunk::min_count && ext.max_rows % pf_rpb == 0;
    const int grps = four ? ext.max_rows / pf_rpb : ext.max_rows;
    const dim3 grid(grps * (S::qkv_width / conv_thr + norm), 1, ext.count);
    if (!norm)
        gdn_prefill_prepare<S, 1, false, false><<<grid, conv_thr, 0, st>>>(segs.values[0], w);
    else if (ext.count > 1)
        gdn_prefill_prepare<S, pf_rpb, true><<<grid, conv_thr, 0, st>>>(segs, w);
    else if (four)
        gdn_prefill_prepare<S, pf_rpb, false><<<grid, conv_thr, 0, st>>>(segs.values[0], w);
    else
        gdn_prefill_prepare<S, 1, false><<<grid, conv_thr, 0, st>>>(segs.values[0], w);
    return cudaGetLastError();
}
template <typename S>
cudaError_t launch_history(Segments& segs, int count, SegmentCheckpoints& cp, cudaStream_t st) {
    int pts = 0;
    for (int i = 0; i < count; ++i)
        pts = std::max(pts, cp.values[i].count);
    const dim3 grid(S::qkv_width / conv_thr, pts, count);
    if (count > 1)
        gdn_checkpoint_history<S, true><<<grid, conv_thr, 0, st>>>(segs, cp);
    else
        gdn_checkpoint_history<S, false><<<grid, conv_thr, 0, st>>>(segs.values[0], cp.values[0]);
    return cudaGetLastError();
}
template <typename S>
cudaError_t launch_recur(Segment& seg, TextGdnMode mode, TextGdnWeights w, bf16* obs,
                         cudaStream_t st, Checkpoints* cp) {
    constexpr int blk = S::value_heads * v_bph;
    const bool paired = seg.gates && seg.rows >= pair_min_rows &&
                        reinterpret_cast<std::uintptr_t>(seg.workspace) % alignof(uint4) == 0;
    if (!seg.gates) {
        if (mode == TextGdnMode::prefill)
            gdn_recur<S, true><<<blk, rec_thr, 0, st>>>(seg, w, obs);
        else
            gdn_recur<S, false><<<blk, rec_thr, 0, st>>>(seg, w, obs);
    } else if (paired) {
        if (cp)
            gdn_prefill_recur<S, true, true><<<blk, pair_thr, 0, st>>>(seg, obs, *cp);
        else
            gdn_prefill_recur<S, true, false><<<blk, pair_thr, 0, st>>>(seg, obs, NoCheckpoints{});
    } else if (cp) {
        gdn_prefill_recur<S, false, true><<<blk, rec_thr, 0, st>>>(seg, obs, *cp);
    } else {
        gdn_prefill_recur<S, false, false><<<blk, rec_thr, 0, st>>>(seg, obs, NoCheckpoints{});
    }
    return cudaGetLastError();
}
template <typename S> sz workspace_bytes(int rows) {
    if constexpr (std::is_same_v<S, GdnFull>)
        return text_gdn_workspace_bytes(rows);
    else
        return text_gdn_local_workspace_bytes(rows);
}
template <typename S, bool Grouped>
PrefillStatus<Grouped> submit_prefill(Segments& segs, gdn_chunk::Segments& chunk, SegmentExtent ext,
                                      const gdn_chunk::Launch& kernels, SegmentCheckpoints* pts,
                                      TextGdnWeights w, TextGdnMode mode, bf16* out_bf16, bool prep,
                                      cudaStream_t st) {
    auto& first = segs.values[0];
    auto err = launch_prepare<S>(segs, ext, w, prep, st);
    if (err != cudaSuccess)
        return err;
    if (!prep && pts)
        if (err = launch_history<S>(segs, ext.count, *pts, st); err != cudaSuccess)
            return err;
    auto& obs = chunk.values[0].observable;
    err = kernels.recurrent
              ? gdn_chunk::launch<S>(chunk, ext, kernels, st, pts)
              : launch_recur<S>(first, mode, w, obs, st, pts ? &pts->values[0] : nullptr);
    if (err != cudaSuccess)
        return err;
    if (prep && pts)
        if (err = launch_history<S>(segs, ext.count, *pts, st); err != cudaSuccess)
            return err;
    if (out_bf16) {
        const int blk = first.rows * S::value_heads + S::qkv_width / D;
        gdn_finish<S><<<dim3(blk), dim3(D), 0, st>>>(
            first.rows, {first.qkv, first.z, w.norm, obs, first.state.history, out_bf16});
        return cudaGetLastError();
    }
    const dim3 blk(quantized_finish_blocks<S>(ext.max_rows), 1, ext.count);
    if constexpr (Grouped)
        gdn_finish_segments<S><<<blk, dim3(fin_thr), 0, st>>>(segs, w.norm);
    else
        gdn_finish_quantized<S><<<blk, dim3(fin_thr), 0, st>>>(
            first.rows, {first.qkv, first.z, w.norm, obs}, first.state, first.output);
    return cudaGetLastError();
}
template <typename S>
bool valid_gdn_segment(const decoder::GdnPrefillSegment& s, bool prep, const bf16* out_bf16) {
    return workspace_bytes<S>(s.rows) != 0 && s.qkv != nullptr && s.z != nullptr &&
           s.b != nullptr && s.a != nullptr && s.workspace != nullptr &&
           s.state.history != nullptr && s.state.recurrent != nullptr &&
           (!prep || s.gates != nullptr) &&
           (out_bf16 != nullptr || (s.output.values != nullptr && s.output.scales != nullptr));
}
template <typename S, bool Grouped>
bool pack_gdn_segment(const decoder::GdnPrefillSegment& s, bool prep, const bf16* out_bf16,
                      Segment& seg, gdn_chunk::Segment& cseg,
                      std::optional<SegmentCheckpoints>& pts, int i, bool& chunked) {
    if (!valid_gdn_segment<S>(s, prep, out_bf16))
        return false;
    const bool elig = prep && gdn_chunk::eligible<S>(s.rows, s.chunk_scratch, s.chunk_bytes);
    if (Grouped && (!elig || s.rows % pf_rpb != 0 ||
                    reinterpret_cast<std::uintptr_t>(s.workspace) % alignof(uint4) != 0))
        return false;
    if (s.checkpoints.size != 0) {
        if (!pts)
            pts.emplace();
        if (!pack_checkpoints(s.rows, s.state, s.checkpoints, pts->values[i]))
            return false;
    }
    chunked &= elig;
    seg = {s.rows, s.qkv, s.z, s.b, s.a, s.state, s.workspace, s.gates, s.output};
    auto* obs = s.workspace + static_cast<sz>(s.rows) * S::qkv_width;
    cseg = {
        s.rows,
        s.workspace,
        s.gates,
        static_cast<gdn_chunk::Matrices*>(s.chunk_scratch),
        s.state.recurrent,
        obs,
    };
    return true;
}
template <typename S, bool Grouped = false>
PrefillStatus<Grouped> prefill_segments(const decoder::GdnPrefillSegment* in, int count,
                                        TextGdnWeights w, cudaStream_t st, bf16* out_bf16 = nullptr,
                                        TextGdnMode mode = TextGdnMode::prefill, bool prep = true) {
    const bool bad_w =
        w.convolution == nullptr || w.a_log == nullptr || w.dt_bias == nullptr || w.norm == nullptr;
    if (in == nullptr || count > decoder::max_gdn_prefill_segments || bad_w ||
        (mode != TextGdnMode::prefill && mode != TextGdnMode::decode))
        return cudaErrorInvalidValue;
    Segments segs{};
    gdn_chunk::Segments chunk{};
    std::optional<SegmentCheckpoints> pts;
    SegmentExtent ext{count, 0};
    bool chunked = prep;
    for (int i = 0; i < count; ++i) {
        if (!pack_gdn_segment<S, Grouped>(in[i], prep, out_bf16, segs.values[i], chunk.values[i],
                                          pts, i, chunked))
            return cudaErrorInvalidValue;
        ext.max_rows = std::max(ext.max_rows, in[i].rows);
    }
    gdn_chunk::Launch kernels{};
    if (chunked)
        if (const auto err =
                gdn_chunk::configure<S>(kernels, Grouped, ext.max_rows >= 1024, pts.has_value());
            err != cudaSuccess)
            return err;
    if constexpr (Grouped)
        if (kernels.recurrent == nullptr)
            return std::nullopt;
    return submit_prefill<S, Grouped>(segs, chunk, ext, kernels, pts ? &*pts : nullptr, w, mode,
                                      out_bf16, prep, st);
}
template <typename S>
cudaError_t forward_gdn(int rows, TextGdnMode mode, const bf16* qkv, const bf16* z, const bf16* b,
                        const bf16* a, TextGdnWeights w, TextGdnState state, bf16* ws, sz bytes,
                        bf16* out, cudaStream_t st, TextGdnPrefillCheckpoints cp) {
    if (rows == 0)
        return cp.size == 0 ? cudaSuccess : cudaErrorInvalidValue;
    if (!out || bytes < workspace_bytes<S>(rows) || (cp.size != 0 && mode != TextGdnMode::prefill))
        return cudaErrorInvalidValue;
    const decoder::GdnPrefillSegment in{rows, qkv, z, b, a, state, ws, {}, {}, nullptr, 0, cp};
    return prefill_segments<S>(&in, 1, w, st, out, mode, false);
}
}
cudaError_t decoder::tensor_core_prefill_gdn(int rows, const bf16* qkv, const bf16* z,
                                             const bf16* b, const bf16* a, TextGdnWeights w,
                                             TextGdnState state, bf16* ws, float2* gates,
                                             TextFp8Activation out, cudaStream_t st, void* scratch,
                                             sz bytes, TextGdnPrefillCheckpoints cp) {
    const GdnPrefillSegment in{rows, qkv, z, b, a, state, ws, gates, out, scratch, bytes, cp};
    return prefill_segments<GdnFull>(&in, 1, w, st);
}
cudaError_t decoder::tensor_core_prefill_gdn_local(int rows, const bf16* qkv, const bf16* z,
                                                   const bf16* b, const bf16* a, TextGdnWeights w,
                                                   TextGdnState state, bf16* ws, float2* gates,
                                                   TextFp8Activation out, cudaStream_t st,
                                                   void* scratch, sz bytes,
                                                   TextGdnPrefillCheckpoints cp) {
    const GdnPrefillSegment in{rows, qkv, z, b, a, state, ws, gates, out, scratch, bytes, cp};
    return prefill_segments<GdnLocal>(&in, 1, w, st);
}
std::optional<cudaError_t> decoder::tensor_core_prefill_gdn_group(const GdnPrefillSegment* in,
                                                                  int count, TextGdnWeights w,
                                                                  cudaStream_t st) {
    return count < 2 ? std::optional<cudaError_t>{cudaErrorInvalidValue}
                     : prefill_segments<GdnFull, true>(in, count, w, st);
}
std::optional<cudaError_t> decoder::tensor_core_prefill_gdn_group_local(const GdnPrefillSegment* in,
                                                                        int count, TextGdnWeights w,
                                                                        cudaStream_t st) {
    return count < 2 ? std::optional<cudaError_t>{cudaErrorInvalidValue}
                     : prefill_segments<GdnLocal, true>(in, count, w, st);
}
cudaError_t text_gdn_forward(int n, TextGdnMode mode, const bf16* qkv, const bf16* z, const bf16* b,
                             const bf16* a, TextGdnWeights w, TextGdnState state, bf16* ws,
                             sz bytes, bf16* out, cudaStream_t st, TextGdnPrefillCheckpoints cp) {
    return forward_gdn<GdnFull>(n, mode, qkv, z, b, a, w, state, ws, bytes, out, st, cp);
}
cudaError_t text_gdn_forward_local(int n, TextGdnMode mode, const bf16* qkv, const bf16* z,
                                   const bf16* b, const bf16* a, TextGdnWeights w,
                                   TextGdnState state, bf16* ws, sz bytes, bf16* out,
                                   cudaStream_t st, TextGdnPrefillCheckpoints cp) {
    return forward_gdn<GdnLocal>(n, mode, qkv, z, b, a, w, state, ws, bytes, out, st, cp);
}
}
