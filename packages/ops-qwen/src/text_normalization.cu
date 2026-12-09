#include "sglang/decoder_cuda.cuh"
#include "sglang/ops/sm100_host.h"
#include "sglang/ops/verify_launch.h"
#include "sglang/prefill_fp8.h"
#include "sglang/text/quantization/quantize_warp.cuh"
#include "sglang/text/quantization/rms_quantize.cuh"
#include "sglang/text/text_cuda_primitives.cuh"
#include "sglang/text_ops.h"
#include <cuda_fp8.h>
namespace sglang {
namespace {
using namespace text_kernel;
using bf16 = CuBf16;
using sz = std::size_t;
constexpr int VW = 8, G = text_fp8_group_size, GL = 8, BT = block_threads, BW = block_warps,
              H = rms_hidden_width, GB = BT / GL, GR = H / G, GPR = grouped_prefill_max_rows;
static_assert(G == 2 * GL * VW && GR % (warp_width / GL) == 0);
struct alignas(16) PackedPair {
    uint2 lo, hi;
};
struct PackedRmsIn {
    uint2 branch, res, gain;
};
struct RmsIn {
    const bf16 *branch, *res, *w;
};
struct RmsOut {
    bf16 *norm, *res;
};
struct RmsStage {
    bf16 *sh{}, *out = nullptr;
};
__device__ __forceinline__ unsigned rbf16_2(float l, float h) {
    return static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(l))) |
           (static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(h))) << 16);
}
__device__ __forceinline__ uint2 rbf16(float4 v) {
    return {rbf16_2(v.x, v.y), rbf16_2(v.z, v.w)};
}
__device__ __forceinline__ uint4 bf16_sum4(uint4 a, uint4 b) {
    uint4 o;
    asm("add.rn.bf16x2 %0, %4, %8; add.rn.bf16x2 %1, %5, %9;"
        "add.rn.bf16x2 %2, %6, %10; add.rn.bf16x2 %3, %7, %11;"
        : "=r"(o.x), "=r"(o.y), "=r"(o.z), "=r"(o.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w));
    return o;
}
template <bool Res> __device__ __forceinline__ uint2 norm4(PackedRmsIn in, float inv, uint2& upd) {
    auto v = rms_quant_values(in.branch);
    if constexpr (Res) {
        const auto r = rms_quant_values(in.res);
        v = {v.x + r.x, v.y + r.y, v.z + r.z, v.w + r.w};
        upd = rbf16(v);
    }
    const auto g = rms_quant_values(in.gain);
    return rbf16({
        (v.x * inv) * (1.0F + g.x),
        (v.y * inv) * (1.0F + g.y),
        (v.z * inv) * (1.0F + g.z),
        (v.w * inv) * (1.0F + g.w),
    });
}
template <bool Res, bool Save>
__device__ __forceinline__ float4 prep_half(RmsIn in, int col, RmsOut out, float inv, float4& snd) {
    const auto x = reinterpret_cast<const PackedPair*>(in.branch + col)[0];
    const auto g = reinterpret_cast<const PackedPair*>(in.w + col)[0];
    PackedPair add{};
    PackedPair upd{};
    if constexpr (Res)
        add = reinterpret_cast<const PackedPair*>(in.res + col)[0];
    const PackedPair r{
        norm4<Res>({x.lo, add.lo, g.lo}, inv, upd.lo),
        norm4<Res>({x.hi, add.hi, g.hi}, inv, upd.hi),
    };
    if constexpr (Res)
        reinterpret_cast<PackedPair*>(out.res + col)[0] = upd;
    if constexpr (Save)
        reinterpret_cast<PackedPair*>(out.norm + col)[0] = r;
    snd = rms_quant_values(r.hi);
    return rms_quant_values(r.lo);
}
template <bool Res, bool Save, bool Peer = false>
__global__ __launch_bounds__(BT) void vector_rms(const bf16* br, bf16* res, const bf16* gain,
                                                 bf16* norm, TextFp8Activation act,
                                                 const bf16* rem) {
    const auto off = static_cast<sz>(blockIdx.x) * H;
    br += off;
    if constexpr (Peer)
        rem += off;
    if constexpr (Res)
        res += off;
    if constexpr (Save)
        norm += off;
    act.values += off;
    act.scales += static_cast<sz>(blockIdx.x) * GR;
    __shared__ alignas(16) bf16 sb[H];
    __shared__ alignas(16) bf16 sr[Res ? H : 1];
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int str = BT * VW;
    constexpr int steps = (H + str - 1) / str;
    uint4 loc[Peer ? steps : 1];
#pragma unroll
    for (int s = 0; s < steps; ++s)
        if (const int c = (tid * VW) + (s * str); c < H) {
            stage_rms_vector_async((Peer ? rem : br) + c, sb + c);
            if constexpr (Res)
                stage_rms_vector_async(res + c, sr + c);
            if constexpr (Peer)
                loc[s] = reinterpret_cast<const uint4*>(br + c)[0];
        }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    if constexpr (Peer) {
#pragma unroll
        for (int s = 0; s < steps; ++s)
            if (const int c = (tid * VW) + (s * str); c < H) {
                auto& q = reinterpret_cast<uint4*>(sb + c)[0];
                q = bf16_sum4(loc[s], q);
            }
    }
    __syncthreads();
    float sq = 0.0F;
#pragma unroll
    for (int c = tid; c < H; c += BT) {
        const auto v = residual_sum({sb, Res ? sr : nullptr}, c);
        sq = fmaf(v, v, sq);
    }
    const float inv = rms_inverse(sq, H);
    const int lane = tid % GL;
    const RmsIn in{sb, sr, gain};
    const RmsOut out{norm, res};
    for (int g = tid / GL; g < GR; g += GB) {
        const int c = (g * G) + (lane * VW);
        float4 s2{};
        float4 s4{};
        const auto s1 = prep_half<Res, Save>(in, c, out, inv, s2);
        const auto s3 = prep_half<Res, Save>(in, c + (G / 2), out, inv, s4);
        float mx = fmaxf(fmaxf(rms_quant_maximum(s1), rms_quant_maximum(s2)),
                         fmaxf(rms_quant_maximum(s3), rms_quant_maximum(s4)));
#pragma unroll
        for (int d = GL / 2; d > 0; d /= 2)
            mx = fmaxf(mx, __shfl_down_sync(warp_mask, mx, d, GL));
        float recip = 0;
        if (lane == 0) {
            const float sc = __fdiv_rn(fmaxf(quant_epsilon, mx), fp8_max);
            act.scales[g] = sc;
            recip = __fdiv_rn(1.0F, sc);
        }
        recip = __shfl_sync(warp_mask, recip, 0, GL);
        auto* fp8 = reinterpret_cast<uint2*>(act.values + c);
        fp8[0] = {rms_quant_pack(s1, recip), rms_quant_pack(s2, recip)};
        fp8[G / 2 / sizeof(uint2)] = {rms_quant_pack(s3, recip), rms_quant_pack(s4, recip)};
    }
}
__device__ __forceinline__ void rms_norm_row(RmsIn in, int w, RmsOut out) {
    float sq = 0.0F;
    for (sz c = threadIdx.x; c < static_cast<sz>(w); c += BT) {
        const float v = residual_sum({in.branch, in.res}, c);
        sq = fmaf(v, v, sq);
    }
    const float inv = rms_inverse(sq, w);
    for (sz c = threadIdx.x; c < static_cast<sz>(w); c += BT) {
        const float v = residual_sum({in.branch, in.res}, c);
        if (out.res != nullptr)
            out.res[c] = __float2bfloat16_rn(v);
        out.norm[c] = __float2bfloat16_rn((v * inv) * (1.0F + __bfloat162float(in.w[c])));
    }
}
__global__ void rms_norm_kernel(const bf16* br, const bf16* res, const bf16* w, int width,
                                bf16* out, bf16* rout) {
    const auto off = static_cast<sz>(blockIdx.x) * width;
    rms_norm_row({br + off, (res != nullptr) ? res + off : nullptr, w}, width,
                 {out + off, (rout != nullptr) ? rout + off : nullptr});
}
__global__ void rms_norm_pair_rows_kernel(const bf16* f, const bf16* s, const bf16* fw,
                                          const bf16* sw, int width, bf16* out) {
    const auto off = static_cast<sz>(blockIdx.x) * width;
    const bool snd = blockIdx.y != 0;
    rms_norm_row({(snd ? s : f) + off, nullptr, snd ? sw : fw}, width,
                 {out + (2 * off) + (static_cast<sz>(blockIdx.y) * width), nullptr});
}
__device__ void stage_rms(const bf16* in, RmsStage st) {
    const uint4 v = load_128(in);
    if (st.out != nullptr)
        *reinterpret_cast<uint4*>(st.out) = v;
    asm("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(
            static_cast<unsigned>(__cvta_generic_to_shared(st.sh))),
        "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory");
}
template <bool HasRes, bool StoreRes, bool Pack = false, bool Emits = false>
__device__ void rms_norm_vec(RmsIn in, RmsOut out, bf16* pk = nullptr,
                             const TextModelStateRow* st = nullptr) {
    __shared__ alignas(16) bf16 sb[H];
    __shared__ alignas(16) bf16 sr[HasRes ? H : 1];
    __shared__ alignas(16) bf16 gn[H];
    constexpr int vw = sizeof(uint4) / sizeof(bf16);
    constexpr int pt = H / BT;
    static_assert(H % BT == 0 && H % vw == 0);
    TextModelStateRow dst{};
    if constexpr (Emits)
        dst = *st;
    const int tid = static_cast<int>(threadIdx.x);
    for (int c = tid * vw; c < H; c += BT * vw) {
        stage_rms(in.branch + c, {sb + c, dst.hidden ? dst.hidden + c : nullptr});
        if constexpr (HasRes)
            stage_rms(in.res + c, {sr + c, dst.residual ? dst.residual + c : nullptr});
        stage_rms(in.w + c, {gn + c});
    }
    __syncthreads();
    float vals[pt];
    float sq = 0.0F;
#pragma unroll
    for (int i = 0; i < pt; ++i) {
        vals[i] = residual_sum({sb, HasRes ? sr : nullptr}, tid + (i * BT));
        sq = fmaf(vals[i], vals[i], sq);
    }
    const float inv = rms_inverse(sq, H);
#pragma unroll
    for (int i = 0; i < pt; ++i) {
        const int c = tid + (i * BT);
        const auto nm = __float2bfloat16_rn((vals[i] * inv) * (1.0F + __bfloat162float(gn[c])));
        out.norm[c] = nm;
        if constexpr (Pack)
            pk[c] = nm;
        else if constexpr (StoreRes)
            if (out.res)
                out.res[c] = __float2bfloat16_rn(vals[i]);
    }
}
template <bool HasRes, bool StoreRes>
__global__ void rms_norm_vector_kernel(const bf16* br, const bf16* res, const bf16* w, bf16* out,
                                       bf16* rout) {
    rms_norm_vec<HasRes, StoreRes>({br, res, w}, {out, rout});
}
__global__ void final_rms_bound(const bf16* br, const bf16* res, const bf16* w, bf16* out,
                                const TextModelStateRow* st) {
    rms_norm_vec<true, false, false, true>({br, res, w}, {out, nullptr}, nullptr, st);
}
__global__ void draft_input_rms(const __grid_constant__ decoder::DraftRmsRows emb,
                                const __grid_constant__ decoder::DraftRmsRows hid, const bf16* ew,
                                const bf16* hw) {
    const auto& r = blockIdx.y == 0 ? emb.rows[blockIdx.x] : hid.rows[blockIdx.x];
    rms_norm_vec<false, false>({r.branch, nullptr, blockIdx.y == 0 ? ew : hw}, {r.output, nullptr});
}
__global__ void draft_output_rms(const __grid_constant__ decoder::DraftRmsRows rows,
                                 const bf16* w) {
    const auto& r = rows.rows[blockIdx.x];
    rms_norm_vec<true, false>({r.branch, r.residual, w}, {r.output, nullptr});
}
__global__ void packed_vocab_rms_kernel(const __grid_constant__ decoder::TcVocabRmsRows rows,
                                        const bf16* w, bf16* pk) {
    const auto& r = rows.rows[blockIdx.x];
    rms_norm_vec<true, false, true>({r.branch, r.residual, w}, {r.normalized, nullptr},
                                    pk + (static_cast<sz>(blockIdx.x) * H));
}
struct FinalRmsBatchArgs {
    TextFinalRmsRow rows[80];
};
template <bool Pack>
__global__ void final_rms_batch_kernel(const __grid_constant__ FinalRmsBatchArgs args,
                                       const bf16* w, bf16* pk) {
    const auto& r = args.rows[blockIdx.x];
    rms_norm_vec<true, false, Pack>({r.branch, r.residual, w}, {r.normalized, nullptr},
                                    Pack ? pk + (static_cast<sz>(blockIdx.x) * H) : nullptr);
}
template <bool HasRes, bool Pack = false, bool Async = Pack, bool Peer = false>
__device__ __forceinline__ void rms_quant(const bf16* br, bf16* res, const bf16* w, bf16* norm,
                                          TextFp8Activation act, const bf16* rem = nullptr) {
    constexpr int vw = sizeof(uint4) / sizeof(bf16);
    __shared__ alignas(16) bf16 sb[H];
    __shared__ alignas(16) bf16 sr[HasRes ? H : 1];
    __shared__ alignas(16) bf16 gn[H];
    auto st = [](const bf16* src, bf16* dst) {
        if constexpr (Async)
            stage_rms_vector_async(src, dst);
        else
            stage_rms(src, {dst});
    };
    for (int c = static_cast<int>(threadIdx.x) * vw; c < H; c += BT * vw) {
        if constexpr (Peer)
            reinterpret_cast<uint4*>(sb + c)[0] =
                bf16_sum4(reinterpret_cast<const uint4*>(br + c)[0],
                          reinterpret_cast<const uint4*>(rem + c)[0]);
        else
            st(br + c, sb + c);
        if constexpr (HasRes)
            st(res + c, sr + c);
        st(w + c, gn + c);
    }
    if constexpr (Async)
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    rms_quantize_staged<HasRes, Pack>({sb, sr, gn, res, norm}, act);
}
template <bool HasRes, bool Pack = false, bool Async = Pack, bool Peer = false>
__global__ void prefill_rms_quantize(const bf16* br, bf16* res, const bf16* w, bf16* norm,
                                     TextFp8Activation act, const bf16* rem = nullptr) {
    const auto off = static_cast<sz>(blockIdx.x) * H;
    act.values += off;
    act.scales += off / G;
    rms_quant<HasRes, Pack, Async, Peer>(br + off, HasRes ? res + off : nullptr, w, norm + off, act,
                                         Peer ? rem + off : nullptr);
}
template <bool HasRes, typename Rows>
__global__ void verify_rms_kernel(const __grid_constant__ Rows rows, const bf16* w) {
    const auto& r = rows.entries[blockIdx.x];
    rms_quant<HasRes, true>(r.branch, r.residual, w, r.normalized, r.output);
}
template <bool Swi, typename Rows>
__global__ void verify_quantize_kernel(const __grid_constant__ Rows rows, int w) {
    const auto& r = rows.entries[blockIdx.y];
    quantize_warp<Swi>({r.input, r.up}, w, r.output);
}
bool al16(const void* p) {
    return aligned(p, alignof(uint4));
}
template <typename F> void disp2(bool a, bool b, const F& f) {
    if (a)
        b ? f.template operator()<true, true>() : f.template operator()<true, false>();
    else
        b ? f.template operator()<false, true>() : f.template operator()<false, false>();
}
template <typename Rows> CuErr launch_vq(Rows& rows, int cnt, int w, CuSt st) {
    const dim3 g(((w / G) + BW - 1) / BW, cnt);
    if (rows.entries[0].up)
        verify_quantize_kernel<true, Rows><<<g, BT, 0, st>>>(rows, w);
    else
        verify_quantize_kernel<false, Rows><<<g, BT, 0, st>>>(rows, w);
    return cudaGetLastError();
}
template <typename Rows> CuErr launch_vr(Rows& rows, int n, const bf16* w, CuSt st) {
    if (rows.entries[0].residual)
        verify_rms_kernel<true, Rows><<<n, BT, 0, st>>>(rows, w);
    else
        verify_rms_kernel<false, Rows><<<n, BT, 0, st>>>(rows, w);
    return cudaGetLastError();
}
bool aligned_pnorm(const decoder::PrefillPeerNormRow& r) {
    return (r.branch != nullptr) && (r.gain != nullptr) && (r.activation.values != nullptr) &&
           (r.activation.scales != nullptr) && al16(r.branch) && al16(r.residual) && al16(r.gain) &&
           al16(r.normalized) && aligned(r.activation.values, alignof(uint2)) &&
           aligned(r.activation.scales, alignof(float));
}
template <bool Peer> CuErr launch_pnorm_v(decoder::PrefillPeerNormRow r, const bf16* rem, CuSt st) {
    if (const auto p = cudaGetLastError(); p != cudaSuccess)
        return p;
    disp2(Peer || r.residual, r.normalized, [&]<bool Res, bool Save> {
        vector_rms<Res, Save, Peer>
            <<<GPR, BT, 0, st>>>(r.branch, r.residual, r.gain, r.normalized, r.activation, rem);
    });
    return sm100_host::take_launch_status(cudaGetLastError());
}
template <bool Peer>
CuErr launch_prq(decoder::PrefillPeerNormRow r, const bf16* rem, int rows, bool fg, CuSt st) {
    auto run = [&]<bool P, bool A> {
        if (Peer || r.residual)
            prefill_rms_quantize<true, P, A, Peer><<<rows, BT, 0, st>>>(
                r.branch, r.residual, r.gain, r.normalized, r.activation, rem);
        else
            prefill_rms_quantize<false, P, A, Peer><<<rows, BT, 0, st>>>(
                r.branch, r.residual, r.gain, r.normalized, r.activation, rem);
        return cudaGetLastError();
    };
    const bool a2 = Peer || aligned(r.activation.values, alignof(uint2));
    if (fg && rows == GPR && a2) {
        if (!Peer)
            if (const auto p = cudaGetLastError(); p != cudaSuccess)
                return p;
        return run.template operator()<true, false>();
    }
    if ((Peer || r.residual) && rows >= 2 && rows <= 32 && a2)
        return run.template operator()<true, true>();
    return run.template operator()<false, false>();
}
}
namespace decoder {
CuErr pack_tc_vocab_rms(const TcVocabRmsRows& r, const bf16* w, bf16* pk, CuSt st) {
    packed_vocab_rms_kernel<<<tc_vocab_wide_rows, BT, 0, st>>>(r, w, pk);
    return sm100_host::take_launch_status(cudaGetLastError());
}
CuErr normalize_draft_inputs(DraftRmsInputRows r, const bf16* ew, const bf16* hw, int n, CuSt st) {
    draft_input_rms<<<dim3(n, 2), BT, 0, st>>>(*r.embeddings, *r.hidden, ew, hw);
    return cudaGetLastError();
}
CuErr normalize_draft_output(const DraftRmsRows& r, const bf16* w, int n, CuSt st) {
    draft_output_rms<<<n, BT, 0, st>>>(r, w);
    return cudaGetLastError();
}
CuErr verify_quantize_fp8(VerifyQuantizeRows r, int w, CuSt st) {
    return launch_vq(r, fused_verify_rows, w, st);
}
CuErr verify_quantize_partial_fp8(VerifyQuantizeRows r, int n, int w, CuSt st) {
    return (n < 1 || n >= fused_verify_rows || w <= 0 || w % G != 0) ? cudaErrorInvalidValue
                                                                     : launch_vq(r, n, w, st);
}
CuErr verify_quantize_fp8_wide(WideVerifyQuantizeRows r, int n, int w, CuSt st) {
    return (n <= 0 || n > WideVerifyQuantizeRows::capacity || w <= 0 || w % G != 0)
               ? cudaErrorInvalidValue
               : sm100_host::take_launch_status(launch_vq(r, n, w, st));
}
CuErr verify_rms_quantize(VerifyRmsQuantizeRows r, const bf16* w, CuSt st) {
    return launch_vr(r, fused_verify_rows, w, st);
}
CuErr verify_rms_quantize_partial(VerifyRmsQuantizeRows r, int n, const bf16* w, CuSt st) {
    return (n < 1 || n >= fused_verify_rows) ? cudaErrorInvalidValue : launch_vr(r, n, w, st);
}
CuErr verify_rms_quantize_wide(WideVerifyRmsQuantizeRows r, int n, const bf16* w, CuSt st) {
    return (n <= 0 || n > WideVerifyRmsQuantizeRows::capacity)
               ? cudaErrorInvalidValue
               : sm100_host::take_launch_status(launch_vr(r, n, w, st));
}
bool aligned_prefill_peer_norm(const PrefillPeerNormRow& r) {
    return (r.residual != nullptr) && aligned_pnorm(r);
}
CuErr prefill_peer_rms_quantize(PrefillPeerNormRow r, const bf16* peer, CuSt st) {
    return launch_pnorm_v<true>(r, peer, st);
}
CuErr prefill_peer_rms_quantize_rows(PrefillPeerNormRow r, const bf16* peer, int rank, int rows,
                                     bool vec, bool fg, CuSt st) {
    if (rows <= 0 || rows > GPR || rank < 0 || rank > 1 || !aligned_prefill_peer_norm(r) ||
        (peer == nullptr) || !al16(peer) || (!vec && (r.normalized == nullptr)) ||
        (vec && rows != GPR))
        return cudaErrorInvalidValue;
    if (rank == 1)
        std::swap(r.branch, peer);
    return vec ? launch_pnorm_v<true>(r, peer, st)
               : sm100_host::take_launch_status(launch_prq<true>(r, peer, rows, fg, st));
}
OptErr try_prefill_rms_quantize_vector(const bf16* br, bf16* res, const bf16* w, bf16* norm,
                                       TextFp8Activation act, CuSt st) {
    const PrefillPeerNormRow r{br, res, w, norm, act};
    if (!aligned_pnorm(r))
        return std::nullopt;
    cudaStreamCaptureStatus cap{};
    if (const auto q = cudaStreamIsCapturing(st, &cap); q != cudaSuccess)
        return q;
    return cap == cudaStreamCaptureStatusNone ? OptErr(launch_pnorm_v<false>(r, nullptr, st))
                                              : std::nullopt;
}
CuErr tensor_core_prefill_rms_quantize(const bf16* br, bf16* res, const bf16* w, int width,
                                       int rows, bf16* norm, TextFp8Activation act, CuSt st,
                                       bool fg) {
    if (width != H || !al16(br) || !al16(res) || !al16(w)) {
        const auto s = text_rms_norm_rows(br, res, w, width, rows, norm, res, st);
        return s == cudaSuccess ? text_quantize_fp8_rows(norm, width, rows, act, st) : s;
    }
    return launch_prq<false>({br, res, w, norm, act}, nullptr, rows, fg, st);
}
}
CuErr text_rms_norm(const bf16* br, const bf16* res, const bf16* w, int width, bf16* out,
                    bf16* rout, CuSt st) {
    if ((br == nullptr) || (w == nullptr) || (out == nullptr) || width <= 0 || out == rout)
        return cudaErrorInvalidValue;
    if (width == H && al16(br) && al16(res) && al16(w)) {
        disp2(res != nullptr, rout != nullptr, [&]<bool R, bool S> {
            rms_norm_vector_kernel<R, S><<<1, BT, 0, st>>>(br, res, w, out, rout);
        });
        return cudaGetLastError();
    }
    rms_norm_kernel<<<1, BT, 0, st>>>(br, res, w, width, out, rout);
    return cudaGetLastError();
}
CuErr text_final_rms_bound(const bf16* br, const bf16* res, const bf16* w, bf16* out,
                           const TextModelStateRow* dst, CuSt st) {
    final_rms_bound<<<1, BT, 0, st>>>(br, res, w, out, dst);
    return cudaGetLastError();
}
CuErr text_final_rms_batch(const TextFinalRmsRow* rows, int cnt, const bf16* w, bf16* packed,
                           CuSt st) {
    if ((rows == nullptr) || (w == nullptr) || cnt <= 0 || cnt > 80 || !al16(w) ||
        ((packed != nullptr) && !al16(packed)))
        return cudaErrorInvalidValue;
    FinalRmsBatchArgs args{};
    for (int i = 0; i < cnt; ++i) {
        if (!al16(rows[i].branch) || !al16(rows[i].residual) || !al16(rows[i].normalized))
            return cudaErrorInvalidValue;
        args.rows[i] = rows[i];
    }
    if (packed != nullptr)
        final_rms_batch_kernel<true><<<cnt, BT, 0, st>>>(args, w, packed);
    else
        final_rms_batch_kernel<false><<<cnt, BT, 0, st>>>(args, w, nullptr);
    return cudaGetLastError();
}
CuErr text_rms_norm_rows(const bf16* br, const bf16* res, const bf16* w, int width, int rows,
                         bf16* out, bf16* rout, CuSt st) {
    if ((br == nullptr) || (w == nullptr) || (out == nullptr) || width <= 0 || rows <= 0 ||
        out == rout)
        return cudaErrorInvalidValue;
    rms_norm_kernel<<<rows, BT, 0, st>>>(br, res, w, width, out, rout);
    return cudaGetLastError();
}
CuErr text_rms_norm_pair_rows(const bf16* f, const bf16* s, const bf16* fw, const bf16* sw,
                              int width, int rows, bf16* out, CuSt st) {
    if ((f == nullptr) || (s == nullptr) || (fw == nullptr) || (sw == nullptr) ||
        (out == nullptr) || width <= 0 || rows <= 0)
        return cudaErrorInvalidValue;
    rms_norm_pair_rows_kernel<<<dim3(rows, 2), BT, 0, st>>>(f, s, fw, sw, width, out);
    return cudaGetLastError();
}
}
