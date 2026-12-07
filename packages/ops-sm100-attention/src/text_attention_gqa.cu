#include "sglang/decoder_cuda.cuh"
#include "sglang/ops/verify_launch.h"
#include "sglang/text/quantization/quantize_warp.cuh"
#include "sglang/text_attention.h"
#include <cuda_runtime.h>
namespace sglang {
namespace {
using bf16 = __nv_bfloat16;
using sz = std::size_t;
constexpr int W = 32, RD = 64, RH = RD / 2, D = mxfp8_head_dim, MT = text_attention_max_tokens;
constexpr float THETA = 1.0e7F, EPS = 1.0e-6F;
static_assert(D % W == 0 && RD <= D);
__device__ float gemma_norm(float v, float inv, bf16 w) {
    return __bfloat162float(__float2bfloat16(v * inv * (1.0F + __bfloat162float(w))));
}
struct RotIdx {
    sz row;
    int ch;
};
__device__ int rot_pos(int f, RotIdx i) {
    return f + static_cast<int>(i.row);
}
__device__ int rot_pos(const int* f, RotIdx i) {
    return *f + static_cast<int>(i.row);
}
__device__ int rot_pos(const MropePosition* ps, RotIdx i) {
    const auto& p = ps[i.row];
    if (i.ch % 3 == 1)
        return p.height;
    if (i.ch % 3 == 2 && i.ch < 30)
        return p.width;
    return p.temporal;
}
struct GqaHead {
    const bf16 *in, *norm;
    bf16* out;
};
struct HeadIdx {
    sz row;
    unsigned head;
};
struct PrepTensors {
    GqaHead q, k;
};
template <typename Pos> __device__ __forceinline__ void prep_head(Pos first, sz row, GqaHead t) {
    const int ch = static_cast<int>(threadIdx.x);
    __shared__ float wsq[D / W];
    const float v = __bfloat162float(t.in[ch]);
    float sq = v * v;
    for (int d = W / 2; d > 0; d /= 2)
        sq += __shfl_xor_sync(0xffffffffU, sq, d);
    if (ch % W == 0)
        wsq[ch / W] = sq;
    __syncthreads();
    float sum = 0.0F;
#pragma unroll
    for (float ws : wsq)
        sum += ws;
    const float inv = rsqrtf((sum / D) + EPS);
    const float nm = gemma_norm(v, inv, t.norm[ch]);
    if (ch < RH) {
        const int oth = ch + RH;
        const float pr = gemma_norm(__bfloat162float(t.in[oth]), inv, t.norm[oth]);
        const float ifreq = 1.0F / powf(THETA, static_cast<float>(ch) / RH);
        float s = 0.0F;
        float c = 0.0F;
        sincosf(float(rot_pos(first, {row, ch})) * ifreq, &s, &c);
        s = __bfloat162float(__float2bfloat16(s));
        c = __bfloat162float(__float2bfloat16(c));
        t.out[ch] = __float2bfloat16(fmaf(nm, c, -pr * s));
        t.out[oth] = __float2bfloat16(fmaf(pr, c, nm * s));
    } else if (ch >= RD) {
        t.out[ch] = __float2bfloat16(nm);
    }
}
__device__ __forceinline__ GqaHead q_head(HeadIdx idx, int qh, GqaHead q) {
    const auto off = ((idx.row * static_cast<sz>(qh)) + idx.head) * D;
    return {q.in + (2 * off), q.norm, q.out + off};
}
template <bool IncQ = true, typename Pos>
__device__ __forceinline__ void prep_row_head(Pos pos, HeadIdx idx, GqaGeometry g, PrepTensors t) {
    if constexpr (IncQ) {
        if (idx.head < static_cast<unsigned>(g.query_heads)) {
            prep_head(pos, idx.row, q_head(idx, g.query_heads, t.q));
            return;
        }
        idx.head -= static_cast<unsigned>(g.query_heads);
    }
    const auto off = ((idx.row * static_cast<sz>(g.kv_heads)) + idx.head) * D;
    prep_head(pos, idx.row, {t.k.in + off, t.k.norm, t.k.out + off});
}
template <typename Pos, bool IncQ = true>
__global__ void gqa_preprocess(Pos first, int qh, int kvh, const bf16* qg, const bf16* k,
                               const bf16* qn, const bf16* kn, bf16* rq, bf16* rk) {
    const auto h = static_cast<unsigned>((IncQ ? qh : 0) + kvh);
    prep_row_head<IncQ>(first, {blockIdx.x / h, blockIdx.x % h}, {qh, kvh},
                        {{qg, qn, rq}, {k, kn, rk}});
}
template <typename Pos>
__global__ void gqa_preprocess_queries(Pos pos, int qh, const bf16* qg, const bf16* nm, bf16* q) {
    const auto h = static_cast<unsigned>(qh);
    prep_head(pos, blockIdx.x / h, q_head({blockIdx.x / h, blockIdx.x % h}, qh, {qg, nm, q}));
}
template <int Cap, bool IncQ = true>
__global__ void gqa_verify_preprocess_kernel(
    const __grid_constant__ decoder::GqaVerifyRows<decoder::GqaVerifyPreprocessRow, Cap> b, int qh,
    int kvh, const bf16* qn, const bf16* kn) {
    const auto& r = b.rows[blockIdx.x];
    prep_row_head<IncQ>(r.position, {0, blockIdx.y}, {qh, kvh},
                        {{r.q_gate, qn, r.rope_queries}, {r.keys, kn, r.rope_keys}});
}
__global__ void
live_preprocess(const __grid_constant__ decoder::GqaVerifyRows<decoder::GqaVerifyPreprocessRow,
                                                               decoder::sm100_verify_max_rows>
                    b,
                const int* rot, int qh, int kvh, const bf16* qn, const bf16* kn) {
    const auto& r = b.rows[blockIdx.x];
    prep_row_head(rot[blockIdx.x], {0, blockIdx.y}, {qh, kvh},
                  {{r.q_gate, qn, r.rope_queries}, {r.keys, kn, r.rope_keys}});
}
struct GatedVal {
    bf16 gate, attn;
};
struct GatedIn {
    const bf16 *qg, *attn;
};
__device__ __forceinline__ bf16 gated_attn(GatedVal in) {
    return __float2bfloat16(__bfloat162float(in.attn) / (1.0F + expf(-__bfloat162float(in.gate))));
}
__device__ __forceinline__ void postgate_head(sz rh, GatedIn in, bf16* out) {
    const auto ch = threadIdx.x;
    const auto gate = in.qg[(((rh * 2) + 1) * D) + ch];
    const sz idx = (rh * D) + ch;
    out[idx] = gated_attn({gate, in.attn[idx]});
}
__global__ void gqa_postgate(const bf16* qg, const bf16* attn, bf16* out) {
    postgate_head(blockIdx.x, {qg, attn}, out);
}
__global__ void gqa_postgate_quantize(GatedIn in, int qw, TextFp8Activation out) {
    using namespace text_kernel;
    constexpr int G = text_fp8_group_size;
    static_assert(G == warp_width * 4 && D % G == 0);
    const int grp =
        (static_cast<int>(blockIdx.x) * block_warps) + (static_cast<int>(threadIdx.x) / warp_width);
    const int lane = static_cast<int>(threadIdx.x) % warp_width;
    const int off = (grp * G) + (lane * 4);
    const sz row = blockIdx.y;
    const sz width = static_cast<sz>(qw);
    const sz head = static_cast<sz>(off) / D;
    const auto* g =
        reinterpret_cast<const __nv_bfloat162*>(in.qg + (row * 2 * width) + off + ((head + 1) * D));
    const auto* a = reinterpret_cast<const __nv_bfloat162*>(in.attn + (row * width) + off);
    const __nv_bfloat162 f{gated_attn({g[0].x, a[0].x}), gated_attn({g[0].y, a[0].y})};
    const __nv_bfloat162 s{gated_attn({g[1].x, a[1].x}), gated_attn({g[1].y, a[1].y})};
    out.values += row * qw;
    out.scales += row * (qw / G);
    quantize_warp_pairs({f, s}, {grp, off, lane}, out);
}
template <int Cap>
__global__ void gqa_verify_postgate_kernel(
    const __grid_constant__ decoder::GqaVerifyRows<decoder::GqaVerifyGateRow, Cap> b) {
    const auto& r = b.rows[blockIdx.x];
    postgate_head(blockIdx.y, {r.q_gate, r.attention}, r.attention);
}
template <bool IncQ, typename Pos>
cudaError_t launch_prep(Pos first, int rows, const bf16* qg, const bf16* k, const bf16* qn,
                        const bf16* kn, bf16* rq, bf16* rk, cudaStream_t st, GqaGeometry g) {
    if constexpr (std::is_pointer_v<Pos>) {
        if (!first)
            return cudaErrorInvalidValue;
    } else if (first < 0 || first > MT - rows) {
        return cudaErrorInvalidValue;
    }
    if (rows <= 0 || rows > MT || !k || !kn || !rk || !gqa_geometry_valid(g) ||
        (IncQ && (!qg || !qn || !rq)))
        return cudaErrorInvalidValue;
    const int h = (IncQ ? g.query_heads : 0) + g.kv_heads;
    gqa_preprocess<Pos, IncQ><<<rows * h, D, 0, st>>>(first, IncQ ? g.query_heads : 0, g.kv_heads,
                                                      qg, k, qn, kn, rq, rk);
    return cudaGetLastError();
}
}
cudaError_t text_gqa_preprocess(int fp, int n, const bf16* qg, const bf16* k, const bf16* qn,
                                const bf16* kn, bf16* rq, bf16* rk, cudaStream_t st,
                                GqaGeometry g) {
    return n == 0 ? cudaSuccess : launch_prep<true>(fp, n, qg, k, qn, kn, rq, rk, st, g);
}
cudaError_t text_gqa_preprocess_keys(int fp, int n, const bf16* k, const bf16* kn, bf16* rk,
                                     cudaStream_t st, GqaGeometry g) {
    return launch_prep<false>(fp, n, nullptr, k, nullptr, kn, nullptr, rk, st, g);
}
cudaError_t text_gqa_postgate(int n, const bf16* qg, const bf16* attn, bf16* out, cudaStream_t st,
                              GqaGeometry g) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || n > MT || (qg == nullptr) || (attn == nullptr) || (out == nullptr) ||
        !gqa_geometry_valid(g))
        return cudaErrorInvalidValue;
    gqa_postgate<<<n * g.query_heads, D, 0, st>>>(qg, attn, out);
    return cudaGetLastError();
}
cudaError_t decoder::decode_gqa_preprocess(const int* pos, const bf16* qg, const bf16* k,
                                           const bf16* qn, const bf16* kn, bf16* rq, bf16* rk,
                                           cudaStream_t st, GqaGeometry g) {
    if (!gqa_geometry_valid(g))
        return cudaErrorInvalidValue;
    gqa_preprocess<const int*><<<g.query_heads + g.kv_heads, D, 0, st>>>(
        pos, g.query_heads, g.kv_heads, qg, k, qn, kn, rq, rk);
    return cudaGetLastError();
}
cudaError_t decoder::mrope_gqa_preprocess(const MropePosition* ps, int rows, const bf16* qg,
                                          const bf16* k, const bf16* qn, const bf16* kn, bf16* rq,
                                          bf16* rk, cudaStream_t st, GqaGeometry g) {
    return launch_prep<true>(ps, rows, qg, k, qn, kn, rq, rk, st, g);
}
cudaError_t decoder::prefill_gqa_queries(int pos, const MropePosition* ps, int rows, const bf16* qg,
                                         const bf16* nm, bf16* q, cudaStream_t st, GqaGeometry g) {
    if (rows <= 0 || rows > MT || (qg == nullptr) || (nm == nullptr) || (q == nullptr) ||
        ((ps == nullptr) && (pos < 0 || pos > MT - rows)) || !gqa_geometry_valid(g))
        return cudaErrorInvalidValue;
    const auto go = [&](auto f) {
        gqa_preprocess_queries<decltype(f)>
            <<<rows * g.query_heads, D, 0, st>>>(f, g.query_heads, qg, nm, q);
        return cudaGetLastError();
    };
    return (ps != nullptr) ? go(ps) : go(pos);
}
cudaError_t decoder::mrope_gqa_preprocess_keys(const MropePosition* ps, int rows, const bf16* k,
                                               const bf16* kn, bf16* rk, cudaStream_t st,
                                               GqaGeometry g) {
    return launch_prep<false>(ps, rows, nullptr, k, nullptr, kn, nullptr, rk, st, g);
}
std::optional<cudaError_t>
decoder::try_prefill_gqa_postgate_quantize(int rows, const bf16* qg, const bf16* attn,
                                           TextFp8Activation act, cudaStream_t st, GqaGeometry g) {
    using namespace text_kernel;
    if (!gqa_geometry_valid(g))
        return cudaErrorInvalidValue;
    const int qw = g.query_heads * D;
    const int blks = qw / (text_fp8_group_size * block_warps);
    if (rows != 4096 || qw % (text_fp8_group_size * block_warps) != 0 || (qg == nullptr) ||
        (attn == nullptr) || (act.values == nullptr) || (act.scales == nullptr) ||
        !aligned(qg, alignof(__nv_bfloat162)) || !aligned(attn, alignof(__nv_bfloat162)) ||
        !aligned(act.values, alignof(__nv_fp8x4_storage_t)) || !aligned(act.scales, alignof(float)))
        return std::nullopt;
    if (const auto pend = cudaGetLastError(); pend != cudaSuccess)
        return pend;
    gqa_postgate_quantize<<<dim3(blks, rows), block_threads, 0, st>>>({qg, attn}, qw, act);
    return cudaGetLastError();
}
namespace decoder {
namespace {
template <int Cap, bool IncQ = true>
cudaError_t launch_vp(const GqaVerifyRows<GqaVerifyPreprocessRow, Cap>& b, int cnt, const Bf16* qn,
                      const Bf16* kn, cudaStream_t st, GqaGeometry g) {
    if (cnt <= 0 || cnt > Cap || !kn || (IncQ && !qn) || !gqa_geometry_valid(g))
        return cudaErrorInvalidValue;
    for (int i = 0; i < cnt; ++i)
        if (const auto& r = b.rows[i]; r.position < 0 || r.position >= MT || !r.keys ||
                                       !r.rope_keys || (IncQ && (!r.q_gate || !r.rope_queries)))
            return cudaErrorInvalidValue;
    const int h = (IncQ ? g.query_heads : 0) + g.kv_heads;
    gqa_verify_preprocess_kernel<Cap, IncQ>
        <<<dim3(cnt, h), D, 0, st>>>(b, IncQ ? g.query_heads : 0, g.kv_heads, qn, kn);
    return cudaGetLastError();
}
template <int Cap>
cudaError_t launch_vg(const GqaVerifyRows<GqaVerifyGateRow, Cap>& b, int cnt, cudaStream_t st,
                      GqaGeometry g) {
    if (cnt <= 0 || cnt > Cap || !gqa_geometry_valid(g))
        return cudaErrorInvalidValue;
    for (int i = 0; i < cnt; ++i)
        if (!b.rows[i].q_gate || !b.rows[i].attention)
            return cudaErrorInvalidValue;
    gqa_verify_postgate_kernel<Cap><<<dim3(cnt, g.query_heads), D, 0, st>>>(b);
    return cudaGetLastError();
}
}
cudaError_t
gqa_verify_preprocess(const GqaVerifyRows<GqaVerifyPreprocessRow, target_split_eager_max_rows>& b,
                      int n, const Bf16* qn, const Bf16* kn, cudaStream_t st, GqaGeometry g) {
    return launch_vp<target_split_eager_max_rows>(b, n, qn, kn, st, g);
}
cudaError_t
gqa_verify_preprocess(const GqaVerifyRows<GqaVerifyPreprocessRow, sm100_verify_max_rows>& b, int n,
                      const Bf16* qn, const Bf16* kn, cudaStream_t st, GqaGeometry g) {
    return launch_vp<sm100_verify_max_rows>(b, n, qn, kn, st, g);
}
cudaError_t
gqa_verify_preprocess_bound(const GqaVerifyRows<GqaVerifyPreprocessRow, sm100_verify_max_rows>& b,
                            int rows, const int* rot, GqaGeometry g, const Bf16* qn, const Bf16* kn,
                            cudaStream_t st) {
    live_preprocess<<<dim3(rows, g.query_heads + g.kv_heads), D, 0, st>>>(b, rot, g.query_heads,
                                                                          g.kv_heads, qn, kn);
    return cudaPeekAtLastError();
}
cudaError_t draft_verify_preprocess_keys(const GqaVerifyRows<GqaVerifyPreprocessRow>& b, int n,
                                         const Bf16* kn, cudaStream_t st, GqaGeometry g) {
    return launch_vp<target_split_eager_max_rows, false>(b, n, nullptr, kn, st, g);
}
cudaError_t
gqa_verify_postgate(const GqaVerifyRows<GqaVerifyGateRow, target_split_eager_max_rows>& b, int n,
                    cudaStream_t st, GqaGeometry g) {
    return launch_vg<target_split_eager_max_rows>(b, n, st, g);
}
cudaError_t gqa_verify_postgate(const GqaVerifyRows<GqaVerifyGateRow, sm100_verify_max_rows>& b,
                                int n, cudaStream_t st, GqaGeometry g) {
    return launch_vg<sm100_verify_max_rows>(b, n, st, g);
}
}
}
