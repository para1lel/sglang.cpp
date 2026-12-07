#include "sglang/ops/verify_launch.h"
#include "sglang/text/gqa/decode_kernels.cuh"
#include <algorithm>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
namespace sglang {
namespace {
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;
using bf16 = __nv_bfloat16;
using sz = std::size_t;
using pd = std::ptrdiff_t;
constexpr int G = mxfp8_group_size, MG = mxfp8_groups, D = mxfp8_head_dim, P = mxfp8_page_size;
constexpr int Q = mxfp8_queries_per_kv_head, RT = gqa_device::replay_tile;
constexpr int VRC = gqa_device::vector_replay_channels, RC = gqa_device::replay_channels;
}
namespace gqa_device {
__device__ __inline_hint__ float decode(Mxfp8Element e) {
    __nv_fp8_e4m3 v{};
    v.__x = e.payload;
    return ldexpf(static_cast<float>(v), static_cast<int>(e.exponent) - 127);
}
__device__ __inline_hint__ float warp_sum(float v) {
    for (int d = G / 2; d > 0; d /= 2)
        v += __shfl_down_sync(warp_mask, v, d);
    return v;
}
__device__ __inline_hint__ float decode_e8m0(u8 payload, u8 exp) {
    if (exp == 255)
        return decode({payload, exp});
    __nv_fp8_e4m3 v{};
    v.__x = payload;
    return __fmul_rn(static_cast<float>(v),
                     __uint_as_float(exp == 0 ? 0x00400000U : static_cast<unsigned>(exp) << 23));
}
__device__ __inline_hint__ float warp_max(float v) {
    for (int d = G / 2; d > 0; d /= 2)
        v = fmaxf(v, __shfl_down_sync(warp_mask, v, d));
    return v;
}
__device__ __inline_hint__ void load_query(int qh, const bf16* qs, QueryLane l, float (&q)[MG]) {
#pragma unroll
    for (int g = 0; g < MG; ++g)
        q[g] = __bfloat162float(qs[row_offset(0, qh, l.head) + (static_cast<sz>(g) * G) + l.lane]);
}
template <int H>
static __device__ __inline_hint__ void attention_scores(Mxfp8KvCache c, int pg, int tok, int kvh,
                                                        int lane, const float (*q)[MG],
                                                        float (&dots)[H]) {
    const auto pay = payload_offset(c.kv_heads, pg, tok, kvh) + lane;
    const auto sc = scale_offset(c.kv_heads, {pg, tok, kvh});
#pragma unroll
    for (int g = 0; g < MG; ++g) {
        const float k =
            decode_e8m0(c.key_payload[pay + (static_cast<sz>(g) * G)], c.key_scales[sc + g]);
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float prod = warp_sum(q[h][g] * k);
            if (lane == 0)
                dots[h] += prod;
        }
    }
}
template <int H>
__device__ __inline_hint__ void exact_scores(Mxfp8KvCache c, const i32* pages, int last,
                                             const bf16* qs, decoder::ExactGqaWorkspace ws) {
    static_assert(Q % H == 0);
    const int th = static_cast<int>(threadIdx.x);
    const int lane = th % G;
    const int head0 = static_cast<int>(blockIdx.y) * H;
    const int heads = gqa_query_heads(c.kv_heads);
    const int first = (static_cast<int>(blockIdx.x) * score_warps) + (th / G);
    if (head0 >= heads || first > last)
        return;
    float q[H][MG];
#pragma unroll
    for (int h = 0; h < H; ++h)
        load_query(heads, qs, {head0 + h, lane}, q[h]);
    auto* sc = ws.scores + (static_cast<pd>(head0) * ws.capacity);
    const int stride = static_cast<int>(gridDim.x) * score_warps;
    for (int i = first; i <= last; i += stride) {
        float dots[H]{};
        attention_scores(c, pages[i / P], i % P, head0 / Q, lane, q, dots);
        if (lane == 0) {
#pragma unroll
            for (int h = 0; h < H; ++h)
                sc[(h * ws.capacity) + i] = dots[h] * softmax_scale;
        }
    }
}
template __device__ void exact_scores<1>(Mxfp8KvCache, const i32*, int, const bf16*,
                                         decoder::ExactGqaWorkspace);
template __device__ void exact_scores<2>(Mxfp8KvCache, const i32*, int, const bf16*,
                                         decoder::ExactGqaWorkspace);
__device__ __inline_hint__ void load_replay_values(Mxfp8KvCache c, int pg, int tok, int kvh,
                                                   ReplayValueTile r, float (&vals)[RT][VRC]) {
    constexpr int vecs = VRC / 4;
    constexpr int sc_st = (P / G) * MG;
    const int pay_st = c.kv_heads * D;
    const int vec = static_cast<int>(threadIdx.x) % vecs;
    const auto pay = payload_offset(c.kv_heads, pg, tok, kvh) + static_cast<sz>(r.group * VRC);
    const auto sc = scale_offset(c.kv_heads, {pg, tok, kvh, r.group});
#pragma unroll
    for (int i = static_cast<int>(threadIdx.x) / vecs; i < RT; i += vector_replay_threads / vecs) {
        if (i >= r.count)
            continue;
        const auto pk = *reinterpret_cast<const u32*>(c.value_payload + pay +
                                                      static_cast<pd>((i * pay_st) + (vec * 4)));
        const auto ex = c.value_scales[sc + static_cast<sz>(i * sc_st)];
        *reinterpret_cast<float4*>(&vals[i][static_cast<pd>(vec * 4)]) =
            make_float4(decode_e8m0(pk, ex), decode_e8m0(pk >> 8, ex), decode_e8m0(pk >> 16, ex),
                        decode_e8m0(pk >> 24, ex));
    }
}
template <bool Unit>
__device__ __inline_hint__ float
replay_vector_channel(const float (&vals)[RT][VRC], const float2* w, ReplayChannel ch, float acc) {
#pragma unroll 8
    for (int i = 0; i < ch.count; ++i)
        acc = fmaf(w[i].y, vals[i][ch.lane], Unit ? acc : w[i].x * acc);
    return acc;
}
__device__ __inline_hint__ bool replay_tile_weights(float score, float2* w, int n, int lane,
                                                    float& mx) {
    const bool unit = isfinite(mx) && (__all_sync(warp_mask, int{score <= mx}) != 0);
    float pfx = fmaxf(mx, score);
    if (unit) {
        if (lane < n)
            w[lane] = {1.0F, expf(score - pfx)};
        return true;
    }
#pragma unroll
    for (int off = 1; off < RT; off *= 2) {
        const float prev = __shfl_up_sync(warp_mask, pfx, off);
        if (lane >= off)
            pfx = fmaxf(prev, pfx);
    }
    const float prev = __shfl_up_sync(warp_mask, pfx, 1);
    if (lane < n)
        w[lane] = {expf((lane == 0 ? mx : prev) - pfx), expf(score - pfx)};
    mx = __shfl_sync(warp_mask, pfx, RT - 1);
    return false;
}
__device__ __inline_hint__ float replay_tile_mass(float m, const float2* w, int n) {
#pragma unroll 8
    for (int i = 0; i < n; ++i)
        m = fmaf(w[i].x, m, w[i].y);
    return m;
}
template <int H>
__device__ __inline_hint__ void vector_replay_body(Mxfp8KvCache c, const i32* pages, int last,
                                                   decoder::ExactGqaWorkspace ws, bf16* out,
                                                   int head, int grp) {
    static_assert(Q % H == 0);
    __shared__ alignas(16) float vals[RT][VRC];
    __shared__ float2 w[H][RT];
    __shared__ float denom[H];
    const int th = static_cast<int>(threadIdx.x);
    const int wp = th / G;
    const int lane = th % G;
    const int qh = head + min(wp, H - 1);
    const auto* sc = ws.scores + (static_cast<pd>(qh) * ws.capacity);
    float mx = -CUDART_INF_F;
    float mass = 0.0F;
    float acc = 0.0F;
    for (int first = 0; first <= last; first += RT) {
        const int n = min(RT, last - first + 1);
        load_replay_values(c, pages[first / P], first % P, head / Q, {grp, n}, vals);
        const bool unit = wp < H ? replay_tile_weights(lane < n ? sc[first + lane] : -CUDART_INF_F,
                                                       w[wp], n, lane, mx)
                                 : false;
        __syncthreads();
        if (wp < H)
            acc = unit ? replay_vector_channel<true>(vals, w[wp], {n, lane}, acc)
                       : replay_vector_channel<false>(vals, w[wp], {n, lane}, acc);
        if (wp == H && lane < H) {
            mass = replay_tile_mass(mass, w[lane], n);
            denom[lane] = mass;
        }
        __syncthreads();
    }
    if (wp < H)
        out[row_offset(0, gqa_query_heads(c.kv_heads), qh) + (static_cast<sz>(grp) * VRC) + lane] =
            __float2bfloat16_rn(acc / denom[wp]);
}
template __device__ void vector_replay_body<1>(Mxfp8KvCache, const i32*, int,
                                               decoder::ExactGqaWorkspace, bf16*, int, int);
template __device__ void vector_replay_body<2>(Mxfp8KvCache, const i32*, int,
                                               decoder::ExactGqaWorkspace, bf16*, int, int);
template __device__ float replay_vector_channel<true>(const float (&)[RT][VRC], const float2*,
                                                      ReplayChannel, float);
template __device__ float replay_vector_channel<false>(const float (&)[RT][VRC], const float2*,
                                                       ReplayChannel, float);
__device__ __noinline__ void ordered_replay(Mxfp8KvCache c, const i32* pages, int last,
                                            const bf16* qs, bf16* out) {
    __shared__ float2 w[RT];
    __shared__ float denom, vals[RT][RC], tsc[RT];
    const int qh = static_cast<int>(blockIdx.x);
    const int qhs = gqa_query_heads(c.kv_heads);
    if (qh >= qhs)
        return;
    const int kvh = qh / Q;
    const int th = static_cast<int>(threadIdx.x);
    const int col = th % RC;
    const int ch = (static_cast<int>(blockIdx.y) * RC) + col;
    const int lane = th % G;
    float q[MG];
    load_query(qhs, qs, {qh, lane}, q);
    float mx = -CUDART_INF_F;
    float wsum = 0.0F;
    float acc = 0.0F;
    const int pay_st = c.kv_heads * D;
    constexpr int sc_st = (P / G) * MG;
    for (int first = 0; first <= last; first += RT) {
        const int n = min(RT, last - first + 1);
        const int pg = pages[first / P];
        const int tok = first % P;
        for (int i = th / G; i < n; i += score_warps) {
            float dot[1]{};
            attention_scores(c, pg, tok + i, kvh, lane, &q, dot);
            if (lane == 0)
                tsc[i] = dot[0] * softmax_scale;
        }
        __syncthreads();
        const auto pay = payload_offset(c.kv_heads, pg, tok, kvh) + ch;
        const auto sc = scale_offset(c.kv_heads, {pg, tok, kvh, ch / G});
#pragma unroll
        for (int i = th / RC; i < RT; i += replay_threads / RC) {
            if (i < n)
                vals[i][col] = decode_e8m0(c.value_payload[pay + static_cast<sz>(i * pay_st)],
                                           c.value_scales[sc + static_cast<sz>(i * sc_st)]);
        }
        if (th < G)
            replay_tile_weights(th < n ? tsc[th] : -CUDART_INF_F, w, n, th, mx);
        __syncthreads();
        if (th < RC) {
#pragma unroll 4
            for (int i = 0; i < n; ++i)
                acc = fmaf(w[i].y, vals[i][col], w[i].x * acc);
        }
        if (th == 0) {
            wsum = replay_tile_mass(wsum, w, n);
            denom = wsum;
        }
        __syncthreads();
    }
    if (th < RC)
        out[row_offset(0, qhs, qh) + ch] = __float2bfloat16_rn(acc / denom);
}
}
namespace {
using namespace gqa_device;
using namespace gqa_decode;
constexpr int split_warps = 8;
template <typename T> __device__ auto deref(T v) {
    if constexpr (std::is_pointer_v<T>)
        return *v;
    else
        return v;
}
__device__ const i32* page_ptr(const i32* p) {
    return p;
}
__device__ const i32* page_ptr(const Mxfp8PageTable* p) {
    return p->device_pages;
}
template <bool Skip, typename Pos, typename Cache, typename Pages, typename Scores>
__global__ void exact_scores_kernel(Cache c, Pages p, Pos pos, const bf16* qs, Scores sc, int end) {
    const int last = position_value(pos);
    if constexpr (Skip)
        if (decoder::target_split_position(last, end))
            return;
    exact_scores<1>(deref(c), page_ptr(p), last, qs, deref(sc));
}
template <bool Skip, typename Pos, typename Cache, typename Pages, typename Scores>
__global__ void vector_replay_kernel(Cache c, Pages p, Pos pos, Scores sc, bf16* out, int end) {
    const auto cv = deref(c);
    const int last = position_value(pos);
    if constexpr (Skip)
        if (decoder::target_split_position(last, end))
            return;
    const int head = static_cast<int>(blockIdx.x);
    if (head < gqa_query_heads(cv.kv_heads))
        vector_replay_body<1>(cv, page_ptr(p), last, deref(sc), out, head, blockIdx.y);
}
template <bool Skip = false, typename Pos, typename Cache, typename Pages, typename Scores>
cudaError_t launch_exact_attention(Cache c, Pages p, Pos pos, const bf16* qs, bf16* out, Scores ws,
                                   cudaStream_t stream, int end = 0) {
    int cap = 0;
    if constexpr (std::is_pointer_v<Scores>)
        cap = ws ? text_attention_max_tokens : 0;
    else
        cap = ws.scores ? ws.capacity : 0;
    if (!qs || !out || cap <= 0 || cap > text_attention_max_tokens)
        return cudaErrorInvalidValue;
    int qh = mxfp8_query_heads;
    if constexpr (!std::is_pointer_v<Cache>)
        qh = gqa_query_heads(c.kv_heads);
    const int blks = std::min(32, (cap + score_warps - 1) / score_warps);
    exact_scores_kernel<Skip, Pos, Cache, Pages, Scores>
        <<<dim3(blks, qh), score_warps * G, 0, stream>>>(c, p, pos, qs, ws, end);
    if (const auto s = cudaGetLastError(); s != cudaSuccess)
        return s;
    vector_replay_kernel<Skip, Pos, Cache, Pages, Scores>
        <<<dim3(qh, D / VRC), vector_replay_threads, 0, stream>>>(c, p, pos, ws, out, end);
    return cudaGetLastError();
}
template <int Stride>
__device__ void combine_weights(int ch, const Partial* part, float mx, float (&w)[Stride],
                                int splits, float& total) {
    float gm = mx;
    for (int off = 16; off > 0; off /= 2)
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffU, gm, off));
    const float d = mx - gm;
    float wt = 0.0F;
    if (ch < splits)
        wt = d < -126.0F ? CUDART_NAN_F : exp2f(d);
    float contrib = ch < splits ? wt * part[ch].mass : 0.0F;
    for (int off = 16; off > 0; off /= 2)
        contrib += __shfl_xor_sync(0xffffffffU, contrib, off);
    if (ch < Stride)
        w[ch] = wt;
    if (ch == 0)
        total = contrib;
}
template <int Fixed = 0>
__device__ inline bool combine_head(const decoder::PagedDecodeLane& lane, int head) {
    constexpr int stride = Fixed ? Fixed : max_splits;
    static_assert(stride <= 32);
    __shared__ float w[stride];
    __shared__ float total;
    const int ch = static_cast<int>(threadIdx.x);
    const int splits = Fixed ? Fixed : split_count(lane.position);
    auto* part = partials<stride>(lane.buffers.scratch, head);
    const float mx = ch < splits ? part[ch].maximum : -CUDART_INF_F;
    const bool bad = __syncthreads_or(ch < splits && !isfinite(mx)) != 0;
    if (bad) {
        if (ch == 0)
            part[0].maximum = CUDART_NAN_F;
        return false;
    }
    if (ch < 32)
        combine_weights<stride>(ch, part, mx, w, splits, total);
    __syncthreads();
    float num = 0.0F;
    for (int s = 0; s < splits; ++s)
        num = fmaf(w[s], part[s].value[ch], num);
    const auto res = __float2bfloat16_rn(num / total);
    const bool bad_out = __syncthreads_or(!(total > 0.0F) || !isfinite(total) || !isfinite(num) ||
                                          !isfinite(__bfloat162float(res))) != 0;
    if (!bad_out) {
        lane.buffers.output[(static_cast<sz>(head) * D) + ch] = res;
        return true;
    }
    if (ch == 0)
        part[0].maximum = CUDART_NAN_F;
    return false;
}
__device__ void wide_decode_head(decoder::PagedDecodeLane in, int head) {
    __shared__ double sc[G], w[G], hist, mass;
    const int th = static_cast<int>(threadIdx.x);
    const int wp = th / G;
    const int lane = th % G;
    const int kvh = head / Q;
    float q[MG];
    load_query(gqa_query_heads(in.cache.kv_heads), in.buffers.queries, {head, lane}, q);
    double mx = -CUDART_INF;
    double val = 0.0;
    double den = 0.0;
    for (int first = 0; first <= in.position; first += G) {
        const int n = min(G, in.position + 1 - first);
        const int pg = in.pages.device_pages[first / P];
        const int slot = first % P;
        for (int i = wp; i < n; i += split_warps) {
            double dot = 0.0;
            const auto data = payload_offset(in.cache.kv_heads, pg, slot + i, kvh) + lane;
            const auto s = scale_offset(in.cache.kv_heads, {pg, slot + i, kvh});
#pragma unroll
            for (int g = 0; g < MG; ++g)
                dot += static_cast<double>(q[g]) *
                       decode_e8m0(in.cache.key_payload[data + (static_cast<sz>(g) * G)],
                                   in.cache.key_scales[s + g]);
            for (int d = G / 2; d > 0; d /= 2)
                dot += __shfl_down_sync(warp_mask, dot, d);
            if (lane == 0)
                sc[i] = dot * softmax_scale;
        }
        __syncthreads();
        if (th == 0) {
            double nxt = mx;
            for (int i = 0; i < n; ++i)
                nxt = fmax(nxt, sc[i]);
            hist = exp(mx - nxt);
            den *= hist;
            for (int i = 0; i < n; ++i) {
                w[i] = exp(sc[i] - nxt);
                den += w[i];
            }
            mass = den;
            mx = nxt;
        }
        __syncthreads();
        val *= hist;
        for (int i = 0; i < n; ++i) {
            const auto data = payload_offset(in.cache.kv_heads, pg, slot + i, kvh) + th;
            const auto s = scale_offset(in.cache.kv_heads, {pg, slot + i, kvh, wp});
            val = fma(w[i],
                      static_cast<double>(
                          decode_e8m0(in.cache.value_payload[data], in.cache.value_scales[s])),
                      val);
        }
        __syncthreads();
    }
    in.buffers.output[(head * D) + th] = __double2bfloat16(val / mass);
}
template <typename Binding, int Fixed = 0, bool AllowShort = false>
__global__ void target_split_combine(const __grid_constant__ Binding b) {
    const auto lane = resolve(b);
    if ((!AllowShort && !decoder::target_split_position(lane.position, b.end)) || !readable(lane))
        return;
    const int head = static_cast<int>(blockIdx.x);
    if (head >= gqa_query_heads(lane.cache.kv_heads))
        return;
    if (!tensor_aligned(lane) || !combine_head<Fixed>(lane, head))
        wide_decode_head(lane, head);
}
cudaError_t launch_target_split(TargetLane lane, cudaStream_t stream) {
    if (const auto s = launch(lane, stream); s != cudaSuccess)
        return s;
    const int h = (lane.bound.position != nullptr) ? mxfp8_query_heads
                                                   : gqa_query_heads(lane.eager.cache.kv_heads);
    target_split_combine<<<h, D, 0, stream>>>(lane);
    return cudaGetLastError();
}
template <typename Batch, bool AllowShort = false>
cudaError_t launch_target_batch_combine(const Batch& b, int n, cudaStream_t stream) {
    int kvh = 0;
    if constexpr (std::is_same_v<Batch, EagerTargetBatch>)
        kvh = b.lanes[0].cache.kv_heads;
    else
        kvh = b.kv_heads;
    target_split_combine<Batch, 0, AllowShort>
        <<<dim3(gqa_query_heads(kvh), 1, n), D, 0, stream>>>(b);
    return cudaGetLastError();
}
template <typename Batch>
cudaError_t launch_target_batch(const Batch& b, int n, cudaStream_t stream) {
    const auto s = launch(b, n, stream);
    return s == cudaSuccess ? launch_target_batch_combine(b, n, stream) : s;
}
bool valid_lane(const decoder::PagedDecodeLane& l, int end) {
    return decoder::target_split_position(l.position, end) && readable(l) &&
           valid_buffers(l.buffers);
}
bool valid_binding(const decoder::BoundPagedDecodeLane& l, bool req_sc = true) {
    return (l.cache != nullptr) && (l.pages != nullptr) && (l.position != nullptr) &&
           (!req_sc || (l.scores != nullptr)) && valid_buffers(l.buffers);
}
template <typename Batch>
cudaError_t combine_long(const Batch& b, int splits, dim3 grid, cudaStream_t stream) {
    static_assert(long_min_position >= (max_splits - 1) * min_split_chunks * split_chunk_tokens);
    if (splits == long_single_rank_splits)
        target_split_combine<Batch, long_single_rank_splits><<<grid, D, 0, stream>>>(b);
    else if (splits == long_rank_wide_splits)
        target_split_combine<Batch, long_rank_wide_splits><<<grid, D, 0, stream>>>(b);
    else
        target_split_combine<Batch, max_splits><<<grid, D, 0, stream>>>(b);
    return cudaGetLastError();
}
template <typename Batch>
cudaError_t launch_short_batch(const Batch& b, int n, cudaStream_t stream) {
    const auto s = launch_short(b, n, stream);
    return s == cudaSuccess ? launch_target_batch_combine<Batch, true>(b, n, stream) : s;
}
}
namespace gqa_device {
cudaError_t launch_draft_range_scores(Mxfp8KvCache c, const i32* pages, int n, const bf16* qs,
                                      decoder::ExactGqaWorkspace ws, cudaStream_t stream) {
    const int blks = std::min(32, (n + score_warps - 1) / score_warps);
    exact_scores_kernel<false, int, Mxfp8KvCache, const i32*, decoder::ExactGqaWorkspace>
        <<<dim3(blks, gqa_query_heads(c.kv_heads)), score_warps * G, 0, stream>>>(c, pages, n - 1,
                                                                                  qs, ws, 0);
    return cudaGetLastError();
}
cudaError_t launch_draft_vector_attention(Mxfp8KvCache c, const i32* pages, int pos, const bf16* qs,
                                          bf16* out, decoder::ExactGqaWorkspace ws,
                                          cudaStream_t stream) {
    return launch_exact_attention(c, pages, pos, qs, out, ws, stream);
}
cudaError_t combine_target_batch(const EagerTargetBatch& b, int n, cudaStream_t stream) {
    return launch_target_batch_combine(b, n, stream);
}
}
cudaError_t decoder::vector_decode_gqa_attention(Mxfp8KvCache c, Mxfp8PageTable p, int pos,
                                                 const bf16* qs, bf16* out, ExactGqaWorkspace ws,
                                                 cudaStream_t stream) {
    return (pos < 0 || pos >= ws.capacity || !cache_covers(c, p, ws.capacity))
               ? cudaErrorInvalidValue
               : launch_exact_attention(c, p.device_pages, pos, qs, out, ws, stream);
}
cudaError_t decoder::vector_decode_gqa_attention(Mxfp8KvCache c, Mxfp8PageTable p, const int* pos,
                                                 const bf16* qs, bf16* out, ExactGqaWorkspace ws,
                                                 cudaStream_t stream) {
    return ((pos == nullptr) || !cache_covers(c, p, ws.capacity))
               ? cudaErrorInvalidValue
               : launch_exact_attention(c, p.device_pages, pos, qs, out, ws, stream);
}
cudaError_t decoder::vector_decode_gqa_attention(const Mxfp8KvCache* c, const Mxfp8PageTable* p,
                                                 const int* pos, const bf16* qs, bf16* out,
                                                 const ExactGqaWorkspace* ws, cudaStream_t stream) {
    return ((c == nullptr) || (p == nullptr) || (pos == nullptr))
               ? cudaErrorInvalidValue
               : launch_exact_attention(c, p, pos, qs, out, ws, stream);
}
cudaError_t decoder::target_split_gqa(PagedDecodeLane l, cudaStream_t stream, int end) {
    return !valid_lane(l, end) ? cudaErrorInvalidValue
                               : launch_target_split(TargetLane{.eager = l, .end = end}, stream);
}
cudaError_t decoder::target_split_gqa(BoundPagedDecodeLane l, cudaStream_t stream, int end) {
    if (!valid_binding(l))
        return cudaErrorInvalidValue;
    const auto s = launch_target_split(TargetLane{.bound = l, .end = end}, stream);
    return s == cudaSuccess
               ? launch_exact_attention<true>(l.cache, l.pages, l.position, l.buffers.queries,
                                              l.buffers.output, l.scores, stream, end)
               : s;
}
cudaError_t decoder::target_split_gqa(const BoundPagedDecodeLane* lanes, int n, int end,
                                      cudaStream_t stream) {
    if ((lanes == nullptr) || n < 1 || n > text_gdn_max_verify_rows)
        return cudaErrorInvalidValue;
    TargetBatch b{{}, end};
    for (int i = 0; i < n; ++i) {
        if (!valid_binding(lanes[i]))
            return cudaErrorInvalidValue;
        b.lanes[i] = lanes[i];
    }
    auto s = launch_target_batch(b, n, stream);
    for (int i = 0; i < n && s == cudaSuccess; ++i)
        s = launch_exact_attention<true>(lanes[i].cache, lanes[i].pages, lanes[i].position,
                                         lanes[i].buffers.queries, lanes[i].buffers.output,
                                         lanes[i].scores, stream, end);
    return s;
}
cudaError_t decoder::target_split_gqa_graph(const BoundPagedDecodeLane* lanes, int n,
                                            SplitVariant var, int kvh, cudaStream_t stream) {
    if ((lanes == nullptr) || n < 1 || n > target_split_eager_max_rows)
        return cudaErrorInvalidValue;
    TargetBatch b{{}, text_attention_max_tokens, var != SplitVariant::multi_stage, kvh};
    for (int i = 0; i < n; ++i) {
        if (!valid_binding(lanes[i], false))
            return cudaErrorInvalidValue;
        b.lanes[i] = lanes[i];
    }
    if (var == SplitVariant::reuse) {
        if (n != target_split_eager_max_rows)
            return cudaErrorInvalidValue;
        const auto s = try_launch_reuse(b, kvh, stream);
        if (!s)
            return cudaErrorNotSupported;
        return *s == cudaSuccess ? launch_target_batch_combine(b, n, stream) : *s;
    }
    return launch_target_batch(b, n, stream);
}
cudaError_t decoder::target_split_gqa(const PagedDecodeLane* lanes, int n, int end,
                                      cudaStream_t stream) {
    if ((lanes == nullptr) || n < 1 || n > target_split_eager_max_rows ||
        (n > text_gdn_max_verify_rows && end != text_attention_max_tokens))
        return cudaErrorInvalidValue;
    for (int i = 0; i < n; ++i)
        if (!valid_lane(lanes[i], end))
            return cudaErrorInvalidValue;
    if (n == target_split_eager_max_rows) {
        EagerTargetBatch b{{}, end};
        std::copy_n(lanes, n, b.lanes);
        if (const auto s = try_launch_reuse(b, n, stream))
            return *s == cudaSuccess ? launch_target_batch_combine(b, n, stream) : *s;
    }
    const int w = split_variant(lanes, n, end, false) == SplitVariant::multi_stage
                      ? text_gdn_max_verify_rows
                      : n;
    for (int off = 0; off < n; off += w) {
        const int szn = std::min(w, n - off);
        EagerTargetBatch b{{}, end};
        std::copy_n(lanes + off, szn, b.lanes);
        if (const auto s = launch_target_batch(b, szn, stream); s != cudaSuccess)
            return s;
    }
    return cudaSuccess;
}
cudaError_t decoder::target_short_split_gqa(const PagedDecodeLane* lanes, int n,
                                            cudaStream_t stream) {
    if ((lanes == nullptr) || n < 1 || n > target_split_eager_max_rows)
        return cudaErrorInvalidValue;
    EagerTargetBatch b{{}, text_attention_max_tokens};
    std::copy_n(lanes, n, b.lanes);
    return launch_short_batch(b, n, stream);
}
cudaError_t decoder::target_short_split_gqa(const BoundPagedDecodeLane* lanes, int n, int kvh,
                                            cudaStream_t stream) {
    if ((lanes == nullptr) || n < 1 || n > target_split_eager_max_rows)
        return cudaErrorInvalidValue;
    TargetBatch b{{}, text_attention_max_tokens, n >= 2 * text_gdn_max_verify_rows, kvh};
    std::copy_n(lanes, n, b.lanes);
    return launch_short_batch(b, n, stream);
}
cudaError_t gqa_decode::combine_long_decode(const LongBatch& b, int reqs, int splits,
                                            cudaStream_t stream) {
    return combine_long(b, splits,
                        dim3(gqa_query_heads(b.requests[0].cache.kv_heads), 1, reqs * long_rows),
                        stream);
}
cudaError_t gqa_decode::combine_long_decode(const BoundLongBatch& b, int reqs, int kvh, int splits,
                                            cudaStream_t stream) {
    return combine_long(b, splits, dim3(gqa_query_heads(kvh), 1, reqs * long_rows), stream);
}
}
