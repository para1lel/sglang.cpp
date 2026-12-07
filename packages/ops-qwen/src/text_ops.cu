#include "sglang/decoder_cuda.cuh"
#include "sglang/text/fp8_projection.cuh"
#include "sglang/text/quantization/quantize_warp.cuh"
#include "sglang/text/text_cuda_primitives.cuh"
#include <algorithm>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <tuple>
namespace sglang {
namespace {
using namespace text_kernel;
using bf16 = __nv_bfloat16;
using u8 = std::uint8_t;
using sz = std::size_t;
using pd = std::ptrdiff_t;
using Cand = TextLogitCandidate;
constexpr int NF = -2, SW = decoder::sm100_hidden_width, SI = 2 * SW, SR = 4, W = warp_width,
              BW = block_warps, BT = block_threads, G = text_fp8_group_size, gate_tile = 4,
              gate_warps = 4, d4_th = 128, d4_rows = 4, d4_brows = d4_rows * (d4_th / W),
              wide_gr = decoder::sm100_verify_packet_rows, max_gr = decoder::sm100_verify_max_rows,
              head_warps = 4, head_lanes = std::tuple_size_v<decoder::DecodeHeadProjections>,
              local_gdn_ch = text_gdn_value_heads / 2;
static_assert(SW % BW == 0 && decoder::sm100_vocabulary_rows % d4_brows == 0 &&
              SW * 127 * 127 <= 2147483647 && decoder::sm100_vocabulary_rows % (2 * BW) == 0);
struct DecodePos {
    int *pos, *rot;
};
struct MatShape {
    int ow, iw;
};
struct GemvIn {
    const bf16 *w, *in;
};
struct SeedThr {
    int row, lane;
};
template <int N> struct Bf16Projs {
    TextBf16Projection entries[N];
};
struct QFp8Batch {
    TextFp8QuantizeRow rows[decoder::sm100_draft_batch_lanes];
};
struct EmbToks {
    int ids[text_embedding_max_rows];
};
struct EmbShape {
    int vocab, width;
};
struct GdnGateWeights {
    const bf16 *b, *a;
};
template <int Count> struct DraftHeadArgs {
    decoder::DraftInt8Projection rows[Count];
};
template <int Cap> struct VerifyGdnGateArgs {
    decoder::VerifyGdnGateRow rows[Cap];
    int count;
};
__global__ void set_decode_position_kernel(int* pos, int v, int* rot, int rv) {
    *pos = v;
    if (rot != nullptr)
        *rot = rv;
}
__global__ void advance_decode_position_kernel(DecodePos p) {
    ++*p.pos;
    ++*p.rot;
}
__device__ float bf16x2_dot(unsigned l, unsigned r, float s) {
    s = fmaf(__uint_as_float(l << 16), __uint_as_float(r << 16), s);
    return fmaf(__uint_as_float(l & 0xffff0000U), __uint_as_float(r & 0xffff0000U), s);
}
struct Bf16Dot {
    float s0 = 0.0F, s1 = 0.0F;
    __device__ void acc(uint4 l, uint4 r) {
        s0 = bf16x2_dot(l.z, r.z, bf16x2_dot(l.x, r.x, s0));
        s1 = bf16x2_dot(l.w, r.w, bf16x2_dot(l.y, r.y, s1));
    }
    __device__ float sum() const {
        return s0 + s1;
    }
};
__device__ void acc_bf16_pair(Bf16Dot& d, uint2 w, uint2 x) {
    asm("{ .reg .b64 sums, l, r;\nmov.b64 sums, {%0,%1};\n"
        "mov.b64 l, {%2,%3};\nmov.b64 r, {%4,%5};\nfma.rn.f32x2 sums, l, r, sums;\n"
        "mov.b64 l, {%6,%7};\nmov.b64 r, {%8,%9};\nfma.rn.f32x2 sums, l, r, sums;\n"
        "mov.b64 {%0,%1}, sums; }"
        : "+f"(d.s0), "+f"(d.s1)
        : "r"(w.x << 16), "r"(w.y << 16), "r"(x.x << 16), "r"(x.y << 16), "r"(w.x & 0xffff0000U),
          "r"(w.y & 0xffff0000U), "r"(x.x & 0xffff0000U), "r"(x.y & 0xffff0000U));
}
__device__ void acc_packed_gate(Bf16Dot& d, uint4 w, uint4 x) {
    acc_bf16_pair(d, make_uint2(w.x, w.y), make_uint2(x.x, x.y));
    acc_bf16_pair(d, make_uint2(w.z, w.w), make_uint2(x.z, x.w));
}
__global__ void bf16_gemv_kernel(GemvIn in, MatShape sh, bf16* out) {
    const auto* x = in.in + (static_cast<sz>(blockIdx.y) * sh.iw);
    out += static_cast<sz>(blockIdx.y) * sh.ow;
    const sz lane = threadIdx.x % W;
    const int row = static_cast<int>((blockIdx.x * BW) + (threadIdx.x / W));
    if (row >= sh.ow)
        return;
    const auto* rw = in.w + (static_cast<sz>(row) * sh.iw);
    Bf16Dot dot;
    for (sz c = lane * 8; c < static_cast<sz>(sh.iw); c += static_cast<sz>(W) * 8)
        dot.acc(load_128(rw + c), load_128(x + c));
    const float sum = warp_sum(dot.sum());
    if (lane == 0)
        out[row] = __float2bfloat16_rn(sum);
}
template <int R> __device__ void seed_dot(GemvIn in, bf16* out, SeedThr t) {
    const auto* rw = in.w + static_cast<pd>(t.row * SI);
    Bf16Dot d[R];
    for (int c = t.lane * 8; c < SI; c += W * 8) {
        const uint4 lhs = load_128(rw + c);
#pragma unroll
        for (int i = 0; i < R; ++i)
            d[i].acc(lhs, load_128(in.in + static_cast<pd>(i * SI) + c));
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const float sum = warp_sum(d[i].sum());
        if (t.lane == 0)
            out[(i * SW) + t.row] = __float2bfloat16_rn(sum);
    }
}
__global__ void bf16_seed_grouped_gemv_kernel(GemvIn in, int grps, bf16* out) {
    const int grp = static_cast<int>(blockIdx.y);
    const bool full = grp < grps;
    const int first = full ? grp * SR : (grps * SR) + (grp - grps);
    const SeedThr t{
        static_cast<int>((blockIdx.x * BW) + (threadIdx.x / W)),
        static_cast<int>(threadIdx.x % W),
    };
    in.in += static_cast<pd>(first * SI);
    out += static_cast<pd>(first * SW);
    if (full)
        seed_dot<SR>(in, out, t);
    else
        seed_dot<1>(in, out, t);
}
template <int N>
__global__ void bf16_batch_packed_kernel(const bf16* w, MatShape sh, Bf16Projs<N> b) {
    const sz lane = threadIdx.x % W;
    const int row = static_cast<int>((blockIdx.x * BW) + (threadIdx.x / W));
    if (row >= sh.ow)
        return;
    const auto* rw = w + (static_cast<sz>(row) * sh.iw);
    Bf16Dot d[N];
    for (sz c = lane * 8; c < static_cast<sz>(sh.iw); c += static_cast<sz>(W) * 8) {
        const uint4 lhs = load_128(rw + c);
#pragma unroll
        for (int i = 0; i < N; ++i)
            d[i].acc(lhs, load_128(b.entries[i].input + c));
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float sum = warp_sum(d[i].sum());
        if (lane == 0)
            b.entries[i].output[row] = __float2bfloat16_rn(sum);
    }
}
template <int N>
CuErr launch_bf16_b(const bf16* w, MatShape sh, const TextBf16Projection* ps, CuSt st) {
    Bf16Projs<N> b{};
    std::copy_n(ps, N, b.entries);
    bf16_batch_packed_kernel<N><<<divide_up(sh.ow, BW), BT, 0, st>>>(w, sh, b);
    return cudaGetLastError();
}
template <int... Ns>
bool dispatch_bf16_b(int n, const bf16* w, MatShape sh, const TextBf16Projection* ps, CuSt st,
                     CuErr& out) {
    auto step = [&]<int N> {
        if (n != N)
            return false;
        out = launch_bf16_b<N>(w, sh, ps, st);
        return true;
    };
    return (step.template operator()<Ns>() || ...);
}
template <int Ch, bool FullTile>
__global__ void bf16_gdn_prefill_gates(GdnGateWeights w, const bf16* in, int rows, bf16* ob,
                                       bf16* oa) {
    const auto lane = threadIdx.x % W;
    const auto ch = (blockIdx.x * gate_warps) + (threadIdx.x / W);
    const auto woff = static_cast<sz>(ch) * SW;
    const auto r0 = static_cast<int>(blockIdx.y * gate_tile);
    Bf16Dot db[gate_tile];
    Bf16Dot da[gate_tile];
    const int n = FullTile ? gate_tile : min(gate_tile, rows - r0);
#pragma unroll 4
    for (auto c = lane * 8; c < SW; c += W * 8) {
        const uint4 wb = load_128(w.b + woff + c);
        const uint4 wa = load_128(w.a + woff + c);
#pragma unroll
        for (int i = 0; i < gate_tile; ++i) {
            if (!FullTile && i >= n)
                break;
            const uint4 x = load_128(in + (static_cast<pd>(r0 + i) * SW) + c);
            acc_packed_gate(db[i], wb, x);
            acc_packed_gate(da[i], wa, x);
        }
    }
#pragma unroll
    for (int i = 0; i < gate_tile; ++i) {
        if (!FullTile && i >= n)
            break;
        const float rb = warp_sum(db[i].sum());
        const float ra = warp_sum(da[i].sum());
        if (lane == 0) {
            const auto off = ((r0 + i) * Ch) + ch;
            ob[off] = __float2bfloat16_rn(rb);
            oa[off] = __float2bfloat16_rn(ra);
        }
    }
}
__device__ void quantize_draft_head_row(const bf16* src, u8* vals, float* max_out, int lane) {
    auto* dst = reinterpret_cast<std::int8_t*>(vals);
    float mx = 0;
    bool inv = false;
    for (int c = lane; c < SW; c += W) {
        const float v = __bfloat162float(src[c]);
        inv = inv || !isfinite(v);
        mx = fmaxf(mx, fabsf(v));
    }
    inv = __any_sync(warp_mask, static_cast<int>(inv)) != 0;
    mx = __shfl_sync(warp_mask, warp_max(mx), 0);
    const bool safe = mx >= 0x1p-120F && mx <= 0x1p120F;
    const float inv_mx = safe ? 127.0F / mx : 0;
    for (int c = lane; c < SW; c += W) {
        int q = 0;
        if (!inv && mx != 0) {
            const float v = __bfloat162float(src[c]);
            q = __float2int_rn(safe ? v * inv_mx : 127.0F * (v / mx));
        }
        dst[c] = static_cast<std::int8_t>(q);
    }
    if (lane == 0)
        *max_out = inv ? CUDART_NAN_F : mx;
}
__global__ void quantize_draft_head_rows(const bf16* in, int rows, u8* vals, float* maxima) {
    const auto r = static_cast<int>((blockIdx.x * (blockDim.x / W)) + (threadIdx.x / W));
    if (r < rows) {
        const auto off = static_cast<sz>(r) * SW;
        quantize_draft_head_row(in + off, vals + off, maxima + r,
                                static_cast<int>(threadIdx.x % W));
    }
}
template <int Count>
__global__ void quantize_draft_head_batch(const __grid_constant__ DraftHeadArgs<Count> args) {
    const auto& r = args.rows[threadIdx.x / W];
    quantize_draft_head_row(r.input, r.values, r.maximum, static_cast<int>(threadIdx.x % W));
}
__device__ int dot_signed_bytes(uint4 w, uint4 x, int s) {
    s = __dp4a(static_cast<int>(w.x), static_cast<int>(x.x), s);
    s = __dp4a(static_cast<int>(w.y), static_cast<int>(x.y), s);
    s = __dp4a(static_cast<int>(w.z), static_cast<int>(x.z), s);
    return __dp4a(static_cast<int>(w.w), static_cast<int>(x.w), s);
}
template <int Count, int Rows, int Threads>
__global__ __launch_bounds__(Threads) void draft_head_int8_kernel(
    const u8* weights, const float* maxima, const __grid_constant__ DraftHeadArgs<Count> proj) {
    const auto lane = threadIdx.x % W;
    const auto tok = Rows * ((blockIdx.x * (Threads / W)) + (threadIdx.x / W));
    const auto* w = weights + (static_cast<sz>(tok) * SW);
    int acc[Count][Rows]{};
    for (auto c = lane * 16; c < SW; c += W * 16) {
        uint4 in[Count];
#pragma unroll
        for (int i = 0; i < Count; ++i)
            in[i] = *reinterpret_cast<const uint4*>(proj.rows[i].values + c);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const auto item = fp8_projection::load_fp8_weight(w + (static_cast<sz>(r) * SW) + c);
#pragma unroll
            for (int i = 0; i < Count; ++i)
                acc[i][r] = dot_signed_bytes(item, in[i], acc[i][r]);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int i = 0; i < Count; ++i) {
            const auto sum = static_cast<int>(__reduce_add_sync(warp_mask, acc[i][r]));
            if (lane == 0)
                proj.rows[i].output[tok + r] =
                    __double2bfloat16(static_cast<double>(sum) * maxima[tok + r] *
                                      *proj.rows[i].maximum / (127 * 127));
        }
    }
}
template <int Count>
CuErr launch_draft_head_batch(const u8* w, const float* wm,
                              const decoder::DraftInt8Projection* rows, CuSt st, int vocab) {
    DraftHeadArgs<Count> batch{};
    std::copy_n(rows, Count, batch.rows);
    quantize_draft_head_batch<Count><<<1, Count * W, 0, st>>>(batch);
    if (const auto s = cudaGetLastError(); s != cudaSuccess)
        return s;
    constexpr int rpw = Count == 4 ? d4_rows : 2;
    constexpr int th = Count == 4 ? d4_th : BT;
    draft_head_int8_kernel<Count, rpw, th><<<vocab / (rpw * (th / W)), th, 0, st>>>(w, wm, batch);
    return cudaGetLastError();
}
template <int Ch>
__global__ void bf16_gdn_gates_kernel(GdnGateWeights w, const bf16* in, bf16* ob, bf16* oa) {
    const bool gb = blockIdx.x < Ch;
    const auto row = blockIdx.x % Ch;
    const auto* wp = (gb ? w.b : w.a) + (static_cast<sz>(row) * SW);
    Bf16Dot dot;
#pragma unroll 4
    for (auto c = threadIdx.x * 8; c < SW; c += W * 8)
        dot.acc(load_128(wp + c), load_128(in + c));
    const auto res = warp_sum(dot.sum());
    if (threadIdx.x == 0)
        (gb ? ob : oa)[row] = __float2bfloat16_rn(res);
}
template <int Cap, int Ch>
__global__ void bf16_gdn_verify_gates(GdnGateWeights w,
                                      const __grid_constant__ VerifyGdnGateArgs<Cap> args) {
    constexpr int packs = SW / 8;
    __shared__ uint4 rw[packs];
    const bool gb = blockIdx.x < Ch;
    const auto ch = blockIdx.x % Ch;
    const auto* wp = (gb ? w.b : w.a) + (static_cast<sz>(ch) * SW);
    for (sz p = threadIdx.x; p < packs; p += blockDim.x)
        rw[p] = load_128(wp + (p * 8));
    __syncthreads();
    const auto lane = threadIdx.x % W;
    const auto ri = (blockIdx.y * (blockDim.x / W)) + (threadIdx.x / W);
    if constexpr (Cap > wide_gr)
        if (ri >= static_cast<unsigned>(args.count))
            return;
    const auto row = args.rows[ri];
    Bf16Dot dot;
#pragma unroll 4
    for (auto p = lane; p < packs; p += W)
        acc_packed_gate(dot, rw[p], load_128(row.input + (p * 8)));
    const float res = warp_sum(dot.sum());
    if (lane == 0)
        (gb ? row.output_b : row.output_a)[ch] = __float2bfloat16_rn(res);
}
template <int Count, int Warps>
__global__ void bf16_lm_head_kernel(const bf16* weight, int rows,
                                    const __grid_constant__ Bf16Projs<Count> args) {
    const auto lane = threadIdx.x % W;
    const auto row = static_cast<int>(2 * ((blockIdx.x * Warps) + (threadIdx.x / W)));
    if (row >= rows)
        return;
    const auto* w = weight + (static_cast<sz>(row) * SW);
    Bf16Dot dots[2][Count];
#pragma unroll 2
    for (auto c = lane * 8; c < SW; c += W * 8) {
        const auto w0 = fp8_projection::load_fp8_weight(w + c);
        const auto w1 = fp8_projection::load_fp8_weight(w + SW + c);
#pragma unroll
        for (int i = 0; i < Count; ++i) {
            const auto x = load_128(args.entries[i].input + c);
            dots[0][i].acc(w0, x);
            dots[1][i].acc(w1, x);
        }
    }
#pragma unroll
    for (int off = 0; off < 2; ++off) {
#pragma unroll
        for (int i = 0; i < Count; ++i) {
            const auto v = warp_sum(dots[off][i].sum());
            if (lane == 0)
                args.entries[i].output[row + off] = __float2bfloat16_rn(v);
        }
    }
}
__global__ void quantize_fp8_warp(const bf16* input, TextFp8Activation output) {
    static_assert(G == W * 4);
    const auto lane = threadIdx.x;
    const auto idx = (static_cast<sz>(blockIdx.x) * W) + lane;
    const auto b = reinterpret_cast<const uint2*>(input)[idx];
    const float v0 = __uint_as_float(b.x << 16);
    const float v1 = __uint_as_float(b.x & 0xffff0000U);
    const float v2 = __uint_as_float(b.y << 16);
    const float v3 = __uint_as_float(b.y & 0xffff0000U);
    const float mx = warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    float recip = 0.0F;
    if (lane == 0) {
        const float sc = __fdiv_rn(fmaxf(mx, quant_epsilon), fp8_max);
        output.scales[blockIdx.x] = sc;
        recip = __fdiv_rn(1.0F, sc);
    }
    recip = __shfl_sync(warp_mask, recip, 0);
    const auto lo =
        __nv_cvt_float2_to_fp8x2(make_float2(v0 * recip, v1 * recip), __NV_SATFINITE, __NV_E4M3);
    const auto hi =
        __nv_cvt_float2_to_fp8x2(make_float2(v2 * recip, v3 * recip), __NV_SATFINITE, __NV_E4M3);
    reinterpret_cast<std::uint32_t*>(output.values)[idx] =
        lo | (static_cast<std::uint32_t>(hi) << 16);
}
template <int Ch>
CuErr decode_gdn_gates_impl(const bf16* wb, const bf16* wa, const bf16* in, int rows, int w,
                            bf16* ob, bf16* oa, CuSt st) {
    if (!wb || !wa || !in || !ob || !oa || rows <= 0 || w <= 0)
        return cudaErrorInvalidValue;
    if (rows != Ch || w != SW || !aligned(wb, 16) || !aligned(wa, 16) || !aligned(in, 16)) {
        const auto s = text_bf16_gemv(wb, in, rows, w, ob, st);
        return s == cudaSuccess ? text_bf16_gemv(wa, in, rows, w, oa, st) : s;
    }
    bf16_gdn_gates_kernel<Ch><<<2 * Ch, W, 0, st>>>({wb, wa}, in, ob, oa);
    return cudaGetLastError();
}
template <int Ch>
OptErr prefill_gdn_gates_impl(const bf16* wb, const bf16* wa, const bf16* in, int rows, bf16* ob,
                              bf16* oa, CuSt st) {
    if (rows < 16 || rows > 65535 || !wb || !wa || !in || !ob || !oa || !aligned(wb, 16) ||
        !aligned(wa, 16) || !aligned(in, 16))
        return std::nullopt;
    static_assert(Ch % gate_warps == 0);
    const dim3 g(Ch / gate_warps, divide_up(rows, gate_tile));
    if (rows % gate_tile == 0)
        bf16_gdn_prefill_gates<Ch, true><<<g, gate_warps * W, 0, st>>>({wb, wa}, in, rows, ob, oa);
    else
        bf16_gdn_prefill_gates<Ch, false><<<g, gate_warps * W, 0, st>>>({wb, wa}, in, rows, ob, oa);
    return cudaGetLastError();
}
template <int Ch>
OptErr verify_gdn_gates_impl(const bf16* wb, const bf16* wa, const decoder::VerifyGdnGateRow* rows,
                             int n, CuSt st) {
    if (n < 2 || n > max_gr || !rows || !wb || !wa || !aligned(wb, 16) || !aligned(wa, 16))
        return std::nullopt;
    for (int i = 0; i < n; ++i)
        if (!rows[i].input || !rows[i].output_b || !rows[i].output_a || !aligned(rows[i].input, 16))
            return std::nullopt;
    const auto run = [&]<int Cap> {
        VerifyGdnGateArgs<Cap> args{};
        args.count = n;
        std::copy_n(rows, n, args.rows);
        const int pkt = n <= wide_gr ? n : wide_gr;
        bf16_gdn_verify_gates<Cap, Ch>
            <<<dim3(2 * Ch, divide_up(n, pkt)), pkt * W, 0, st>>>({wb, wa}, args);
        return cudaGetLastError();
    };
    if (n > wide_gr)
        return run.template operator()<max_gr>();
    return n > text_fp8_max_batch ? run.template operator()<wide_gr>()
                                  : run.template operator()<text_fp8_max_batch>();
}
template <bool Swi>
__device__ __forceinline__ void q_fp8_grp(const bf16* in, int w, TextFp8Activation out,
                                          const bf16* up) {
    __shared__ float wmax[G / W], recip;
    const auto lane = threadIdx.x % W;
    const auto warp = threadIdx.x / W;
    const auto col = (static_cast<sz>(blockIdx.x) * G) + threadIdx.x;
    const bool ok = col < static_cast<sz>(w);
    const float v = ok ? __bfloat162float(Swi ? swiglu({in[col], up[col]}) : in[col]) : 0.0F;
    const float mx = warp_max(fabsf(v));
    if (lane == 0)
        wmax[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float amax = quant_epsilon;
        for (const float wm : wmax)
            amax = fmaxf(amax, wm);
        const float sc = __fdiv_rn(amax, fp8_max);
        out.scales[blockIdx.x] = sc;
        recip = __fdiv_rn(1.0F, sc);
    }
    __syncthreads();
    if (ok)
        out.values[col] = __nv_cvt_float_to_fp8(v * recip, __NV_SATFINITE, __NV_E4M3);
}
template <bool Swi = false>
__global__ void quantize_fp8_kernel(const bf16* in, int w, TextFp8Activation out, const bf16* up) {
    const auto off = static_cast<sz>(blockIdx.y) * w;
    in += off;
    if constexpr (Swi)
        up += off;
    out.values += off;
    out.scales += static_cast<sz>(blockIdx.y) * gridDim.x;
    q_fp8_grp<Swi>(in, w, out, up);
}
__global__ void quantize_fp8_batch_kernel(QFp8Batch b, int w) {
    const auto r = b.rows[blockIdx.y];
    q_fp8_grp<false>(r.input, w, r.output, nullptr);
}
template <bool Swi>
__global__ void prefill_quantize_warp(const bf16* in, const bf16* up, int w,
                                      TextFp8Activation out) {
    const auto off = static_cast<sz>(blockIdx.y) * w;
    in += off;
    if constexpr (Swi)
        up += off;
    out.values += off;
    out.scales += off / G;
    quantize_warp<Swi>({in, up}, w, out);
}
__global__ void swiglu_kernel(const bf16* g, const bf16* u, int w, bf16* out) {
    if (const auto c = (static_cast<sz>(blockIdx.x) * blockDim.x) + threadIdx.x;
        c < static_cast<sz>(w))
        out[c] = swiglu({g[c], u[c]});
}
template <bool Fin> __device__ Cand best_cand(Cand a, Cand b) {
    if constexpr (Fin)
        if (a.token_id == NF || b.token_id == NF)
            return {-CUDART_INF_F, NF};
    return (b.token_id >= 0 && (a.token_id < 0 || b.score > a.score ||
                                (b.score == a.score && b.token_id < a.token_id)))
               ? b
               : a;
}
template <bool Fin> __device__ Cand warp_best(Cand b) {
    for (int o = W / 2; o > 0; o /= 2)
        b = best_cand<Fin>(b, {
                                  __shfl_down_sync(warp_mask, b.score, o),
                                  __shfl_down_sync(warp_mask, b.token_id, o),
                              });
    return b;
}
template <bool Fin> __device__ void store_best(Cand b, Cand* out) {
    __shared__ Cand wc[BW];
    const auto lane = threadIdx.x % W;
    const auto warp = threadIdx.x / W;
    b = warp_best<Fin>(b);
    if (lane == 0)
        wc[warp] = b;
    __syncthreads();
    if (warp == 0) {
        b = warp_best<Fin>(lane < BW ? wc[lane] : Cand{-CUDART_INF_F, -1});
        if (lane == 0)
            *out = b;
    }
}
template <typename S, bool Fin> __device__ void tile_best(const S* logits, int vocab, Cand* scr) {
    const unsigned st = blockIdx.x * text_argmax_tile;
    Cand best{-CUDART_INF_F, -1};
    for (unsigned i = threadIdx.x; i < text_argmax_tile; i += BT) {
        const unsigned tok = st + i;
        if (tok >= static_cast<unsigned>(vocab))
            continue;
        const auto sc = float(logits[tok]);
        if constexpr (Fin)
            if (!isfinite(sc)) {
                best = {-CUDART_INF_F, NF};
                break;
            }
        if (!isnan(sc))
            best = best_cand<Fin>(best, {sc, static_cast<int>(tok)});
    }
    store_best<Fin>(best, scr + blockIdx.x);
}
template <bool Fin> __device__ void fin_best(const Cand* scr, int n, Cand* out) {
    Cand best{-CUDART_INF_F, -1};
    for (int i = static_cast<int>(threadIdx.x); i < n; i += BT)
        best = best_cand<Fin>(best, scr[i]);
    store_best<Fin>(best, out);
}
template <typename S, bool Fin>
__global__ void argmax_tiles_kernel(const S* logits, int vocab, Cand* scr) {
    tile_best<S, Fin>(logits, vocab, scr);
}
template <bool Fin> __global__ void argmax_finish_kernel(const Cand* scr, int n, Cand* out) {
    fin_best<Fin>(scr, n, out);
}
template <bool Fin>
__global__ void draft_argmax_tiles(const __grid_constant__ decoder::DraftArgmaxRows rows, int w) {
    const auto& r = rows.rows[blockIdx.y];
    tile_best<bf16, Fin>(r.logits, w, r.scratch);
}
template <bool Fin>
__global__ void draft_argmax_finish(const __grid_constant__ decoder::DraftArgmaxRows rows, int t) {
    const auto& r = rows.rows[blockIdx.x];
    fin_best<Fin>(r.scratch, t, r.winner);
}
template <bool Fin = false, typename S>
CuErr launch_argmax(const S* logits, int vocab, Cand* scr, Cand* out, CuSt st) {
    if (!logits || !scr || !out || scr == out || vocab <= 0)
        return cudaErrorInvalidValue;
    const int n = text_argmax_scratch_count(vocab);
    argmax_tiles_kernel<S, Fin><<<n, BT, 0, st>>>(logits, vocab, scr);
    if (const auto s = cudaGetLastError(); s != cudaSuccess)
        return s;
    argmax_finish_kernel<Fin><<<1, BT, 0, st>>>(scr, n, out);
    return cudaGetLastError();
}
__device__ void copy_cols(const bf16* src, bf16* dst, int w) {
    if (const auto c = (static_cast<sz>(blockIdx.x) * blockDim.x) + threadIdx.x;
        c < static_cast<sz>(w))
        dst[c] = src[c];
}
__global__ void embedding_kernel(const bf16* row, int w, bf16* out) {
    copy_cols(row, out, w);
}
__global__ void embedding_rows_kernel(const bf16* wts, int w, const __grid_constant__ EmbToks t,
                                      bf16* out) {
    copy_cols(wts + (static_cast<sz>(t.ids[blockIdx.y]) * w),
              out + (static_cast<sz>(blockIdx.y) * w), w);
}
__global__ void decode_embedding_kernel(const bf16* wts, EmbShape sh, const Cand* prev, bf16* out) {
    const int tok = prev->token_id;
    copy_cols(wts + (static_cast<sz>(tok >= 0 && tok < sh.vocab ? tok : 0) * sh.width), out,
              sh.width);
}
}
CuErr decoder::set_decode_position(int* p, int v, CuSt st, int* r, int rv) {
    set_decode_position_kernel<<<1, 1, 0, st>>>(p, v, r, rv);
    return cudaGetLastError();
}
CuErr decoder::advance_decode_position(int* p, int* r, CuSt st) {
    advance_decode_position_kernel<<<1, 1, 0, st>>>({p, r});
    return cudaGetLastError();
}
CuErr text_bf16_gemv(const bf16* w, const bf16* in, int ow, int iw, bf16* out, CuSt st) {
    return text_bf16_gemv_rows(w, in, ow, iw, 1, out, st);
}
CuErr text_bf16_gemv_rows(const bf16* w, const bf16* in, int ow, int iw, int rows, bf16* out,
                          CuSt st) {
    if ((w == nullptr) || (in == nullptr) || (out == nullptr) || ow <= 0 || iw <= 0 || rows <= 0 ||
        rows > 65535 || iw % 8 != 0 || !aligned(w, 16) || !aligned(in, 16))
        return cudaErrorInvalidValue;
    if (ow == SW && iw == SI && rows >= 32 && rows <= 128) {
        const int grps = rows / SR;
        bf16_seed_grouped_gemv_kernel<<<dim3(SW / BW, grps + (rows % SR)), BT, 0, st>>>({w, in},
                                                                                        grps, out);
        return cudaGetLastError();
    }
    bf16_gemv_kernel<<<dim3(divide_up(ow, BW), rows), BT, 0, st>>>({w, in}, {ow, iw}, out);
    return cudaGetLastError();
}
CuErr text_bf16_gemm(const bf16* w, int ow, int iw, const TextBf16Projection* ps, int cnt,
                     CuSt st) {
    const bool exact =
        (cnt == decoder::sm100_wide_draft_lanes || cnt == decoder::sm100_draft_rows) && ow == SW &&
        iw == SI;
    if ((w == nullptr) || (ps == nullptr) || ow <= 0 || iw <= 0 || cnt < 1 ||
        (cnt > text_fp8_max_batch && !exact))
        return cudaErrorInvalidValue;
    bool packed = iw % 8 == 0 && aligned(w, 16);
    for (int i = 0; i < cnt; ++i) {
        if ((ps[i].input == nullptr) || (ps[i].output == nullptr))
            return cudaErrorInvalidValue;
        packed = packed && aligned(ps[i].input, 16);
    }
    CuErr r = cudaSuccess;
    if (packed &&
        dispatch_bf16_b<2, 3, 4, 5, decoder::sm100_wide_draft_lanes, decoder::sm100_draft_rows>(
            cnt, w, {ow, iw}, ps, st, r))
        return r;
    for (int i = 0; i < cnt; ++i)
        if (const auto s = text_bf16_gemv(w, ps[i].input, ow, iw, ps[i].output, st);
            s != cudaSuccess)
            return s;
    return cudaSuccess;
}
OptErr decoder::try_prefill_bf16_gdn_gates(const bf16* wb, const bf16* wa, const bf16* in, int r,
                                           bf16* ob, bf16* oa, CuSt st) {
    return prefill_gdn_gates_impl<text_gdn_value_heads>(wb, wa, in, r, ob, oa, st);
}
OptErr decoder::try_prefill_bf16_gdn_gates_local(const bf16* wb, const bf16* wa, const bf16* in,
                                                 int r, bf16* ob, bf16* oa, CuSt st) {
    return prefill_gdn_gates_impl<local_gdn_ch>(wb, wa, in, r, ob, oa, st);
}
CuErr decoder::decode_bf16_gdn_gates(const bf16* wb, const bf16* wa, const bf16* in, int r, int w,
                                     bf16* ob, bf16* oa, CuSt st) {
    return decode_gdn_gates_impl<text_gdn_value_heads>(wb, wa, in, r, w, ob, oa, st);
}
CuErr decoder::decode_bf16_gdn_gates_local(const bf16* wb, const bf16* wa, const bf16* in, int r,
                                           int w, bf16* ob, bf16* oa, CuSt st) {
    return decode_gdn_gates_impl<local_gdn_ch>(wb, wa, in, r, w, ob, oa, st);
}
OptErr decoder::try_verify_bf16_gdn_gates(const bf16* wb, const bf16* wa, const VerifyGdnGateRow* r,
                                          int n, CuSt st) {
    return verify_gdn_gates_impl<text_gdn_value_heads>(wb, wa, r, n, st);
}
OptErr decoder::try_verify_bf16_gdn_gates_local(const bf16* wb, const bf16* wa,
                                                const VerifyGdnGateRow* r, int n, CuSt st) {
    return verify_gdn_gates_impl<local_gdn_ch>(wb, wa, r, n, st);
}
CuErr decoder::decode_bf16_lm_head(const bf16* w, const bf16* in, int r, int d, bf16* out,
                                   CuSt st) {
    if ((w == nullptr) || (in == nullptr) || (out == nullptr) || r <= 0 || r % 2 != 0 || d != SW ||
        !aligned(w, 16) || !aligned(in, 16))
        return text_bf16_gemv(w, in, r, d, out, st);
    bf16_lm_head_kernel<1, BW>
        <<<divide_up(r, 2 * BW), BT, 0, st>>>(w, r, Bf16Projs<1>{{{in, out}}});
    return cudaGetLastError();
}
CuErr decoder::quantize_draft_head_int8(const bf16* in, int r, u8* v, float* m, CuSt st) {
    if ((in == nullptr) || r <= 0 || (v == nullptr) || (m == nullptr))
        return cudaErrorInvalidValue;
    const int ws = r == 1 ? 1 : BW;
    quantize_draft_head_rows<<<divide_up(r, ws), W * ws, 0, st>>>(in, r, v, m);
    return cudaGetLastError();
}
CuErr decoder::decode_draft_head_int8(const u8* w, const float* wm, const bf16* in, u8* v,
                                      float* mi, bf16* out, CuSt st, int vr) {
    const DraftInt8Projection row{in, v, mi, out};
    return decode_draft_head_int8_batch(w, wm, &row, 1, st, vr);
}
CuErr decoder::decode_draft_head_int8_batch(const u8* w, const float* wm,
                                            const DraftInt8Projection* rows, int n, CuSt st,
                                            int vr) {
    if ((w == nullptr) || (wm == nullptr) || (rows == nullptr) || n < 1 || n > draft_wave_rows ||
        !aligned(w, 16) || vr <= 0 || vr % (2 * BW) != 0 || (n == 4 && vr % d4_brows != 0))
        return cudaErrorInvalidValue;
    for (int i = 0; i < n; ++i)
        if ((rows[i].input == nullptr) || (rows[i].values == nullptr) ||
            (rows[i].maximum == nullptr) || (rows[i].output == nullptr) ||
            !aligned(rows[i].values, 16))
            return cudaErrorInvalidValue;
    if (n == 4)
        return launch_draft_head_batch<4>(w, wm, rows, st, vr);
    if (n == 3)
        return launch_draft_head_batch<3>(w, wm, rows, st, vr);
    return n == 2 ? launch_draft_head_batch<2>(w, wm, rows, st, vr)
                  : launch_draft_head_batch<1>(w, wm, rows, st, vr);
}
CuErr decoder::decode_bf16_lm_head_batch(const bf16* w, int r, int d,
                                         const DecodeHeadProjections& p, CuSt st) {
    bool fast = (w != nullptr) && r > 0 && r % 2 == 0 && d == SW && aligned(w, 16);
    for (int i = 0; fast && i < head_lanes; ++i)
        fast = (p[i].input != nullptr) && (p[i].output != nullptr) && aligned(p[i].input, 16);
    if (!fast)
        return text_bf16_gemm(w, r, d, p.data(), head_lanes, st);
    Bf16Projs<head_lanes> args{};
    std::copy_n(p.data(), head_lanes, args.entries);
    bf16_lm_head_kernel<head_lanes, head_warps>
        <<<divide_up(r, 2 * head_warps), W * head_warps, 0, st>>>(w, r, args);
    return cudaGetLastError();
}
CuErr decoder::decode_quantize_fp8(const bf16* in, int w, TextFp8Activation o, CuSt st) {
    if ((in == nullptr) || (o.values == nullptr) || (o.scales == nullptr) || w <= 0 || w % G != 0 ||
        !aligned(in, alignof(uint2)) || !aligned(o.values, alignof(std::uint32_t)))
        return text_quantize_fp8(in, w, o, st);
    quantize_fp8_warp<<<text_fp8_group_count(w), W, 0, st>>>(in, o);
    return cudaGetLastError();
}
CuErr text_quantize_fp8(const bf16* in, int w, TextFp8Activation out, CuSt st) {
    if ((in == nullptr) || (out.values == nullptr) || (out.scales == nullptr) || w <= 0)
        return cudaErrorInvalidValue;
    quantize_fp8_kernel<<<text_fp8_group_count(w), G, 0, st>>>(in, w, out, nullptr);
    return cudaGetLastError();
}
CuErr text_quantize_fp8(const TextFp8QuantizeRow* rows, int cnt, int w, CuSt st) {
    if ((rows == nullptr) || cnt < 1 || cnt > decoder::sm100_draft_batch_lanes || w < 1)
        return cudaErrorInvalidValue;
    QFp8Batch b{};
    for (int r = 0; r < cnt; ++r) {
        if ((rows[r].input == nullptr) || (rows[r].output.values == nullptr) ||
            (rows[r].output.scales == nullptr))
            return cudaErrorInvalidValue;
        b.rows[r] = rows[r];
    }
    quantize_fp8_batch_kernel<<<dim3(text_fp8_group_count(w), cnt), G, 0, st>>>(b, w);
    return cudaGetLastError();
}
CuErr text_quantize_fp8_rows(const bf16* in, int w, int rows, TextFp8Activation out, CuSt st) {
    if ((in == nullptr) || (out.values == nullptr) || (out.scales == nullptr) || w <= 0 ||
        rows <= 0 || rows > 65535)
        return cudaErrorInvalidValue;
    if (w % G == 0 && aligned(in, alignof(__nv_bfloat162)) &&
        aligned(out.values, alignof(__nv_fp8x4_storage_t))) {
        prefill_quantize_warp<false>
            <<<dim3(divide_up(w / G, BW), rows), BT, 0, st>>>(in, nullptr, w, out);
        return cudaGetLastError();
    }
    quantize_fp8_kernel<<<dim3(text_fp8_group_count(w), rows), G, 0, st>>>(in, w, out, nullptr);
    return cudaGetLastError();
}
CuErr decoder::tensor_core_prefill_swiglu_quantize(const bf16* g, const bf16* u, int w, int rows,
                                                   TextFp8Activation act, CuSt st) {
    const auto grps = static_cast<std::int64_t>(rows) * (w / G);
    if ((rows >= 256 || grps >= 4096) && w % G == 0 && aligned(g, alignof(__nv_bfloat162)) &&
        aligned(u, alignof(__nv_bfloat162)) && aligned(act.values, alignof(__nv_fp8x4_storage_t))) {
        prefill_quantize_warp<true><<<dim3(divide_up(w / G, BW), rows), BT, 0, st>>>(g, u, w, act);
        return cudaGetLastError();
    }
    quantize_fp8_kernel<true><<<dim3(text_fp8_group_count(w), rows), G, 0, st>>>(g, w, act, u);
    return cudaGetLastError();
}
CuErr text_swiglu(const bf16* g, const bf16* u, int w, bf16* out, CuSt st) {
    if ((g == nullptr) || (u == nullptr) || (out == nullptr) || w <= 0)
        return cudaErrorInvalidValue;
    swiglu_kernel<<<divide_up(w, BT), BT, 0, st>>>(g, u, w, out);
    return cudaGetLastError();
}
CuErr text_argmax(const bf16* l, int v, Cand* s, Cand* o, CuSt st) {
    return launch_argmax(l, v, s, o, st);
}
CuErr text_argmax(const float* l, int v, Cand* s, Cand* o, CuSt st) {
    return launch_argmax(l, v, s, o, st);
}
CuErr text_argmax_finite(const bf16* l, int v, Cand* s, Cand* o, CuSt st) {
    return launch_argmax<true>(l, v, s, o, st);
}
CuErr decoder::draft_argmax_wave(DraftArgmaxRows rows, int cnt, int w, bool fin, CuSt st) {
    if (cnt < 2 || cnt > draft_wave_rows || w <= 0)
        return cudaErrorInvalidValue;
    for (int i = 0; i < cnt; ++i)
        if ((rows.rows[i].logits == nullptr) || (rows.rows[i].scratch == nullptr) ||
            (rows.rows[i].winner == nullptr) || rows.rows[i].scratch == rows.rows[i].winner)
            return cudaErrorInvalidValue;
    const int tiles = text_argmax_scratch_count(w);
    auto run = [&]<bool F> {
        draft_argmax_tiles<F><<<dim3(tiles, cnt), BT, 0, st>>>(rows, w);
        if (const auto s = cudaGetLastError(); s != cudaSuccess)
            return s;
        draft_argmax_finish<F><<<cnt, BT, 0, st>>>(rows, tiles);
        return cudaGetLastError();
    };
    return fin ? run.template operator()<true>() : run.template operator()<false>();
}
CuErr text_embedding(const bf16* wts, int vocab, int w, int tok, bf16* out, CuSt st) {
    if ((wts == nullptr) || (out == nullptr) || w <= 0 || tok < 0 || tok >= vocab)
        return cudaErrorInvalidValue;
    embedding_kernel<<<divide_up(w, BT), BT, 0, st>>>(wts + (static_cast<sz>(tok) * w), w, out);
    return cudaGetLastError();
}
CuErr text_embedding_rows(const bf16* wts, int vocab, int w, const int* toks, int cnt, bf16* out,
                          CuSt st) {
    if ((wts == nullptr) || (toks == nullptr) || (out == nullptr) || vocab <= 0 || w <= 0 ||
        cnt <= 0 || cnt > text_embedding_max_rows)
        return cudaErrorInvalidValue;
    EmbToks b{};
    std::copy_n(toks, cnt, b.ids);
    if (std::any_of(b.ids, b.ids + cnt, [vocab](int t) { return t < 0 || t >= vocab; }))
        return cudaErrorInvalidValue;
    embedding_rows_kernel<<<dim3(divide_up(w, BT), cnt), BT, 0, st>>>(wts, w, b, out);
    return cudaGetLastError();
}
CuErr decoder::decode_embedding(const bf16* wts, int vocab, int w, const Cand* prev, bf16* out,
                                CuSt st) {
    if ((wts == nullptr) || (prev == nullptr) || (out == nullptr) || vocab <= 0 || w <= 0)
        return cudaErrorInvalidValue;
    decode_embedding_kernel<<<divide_up(w, BT), BT, 0, st>>>(wts, {vocab, w}, prev, out);
    return cudaGetLastError();
}
}
