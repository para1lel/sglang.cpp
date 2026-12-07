#include "sglang/prefill_fp8.h"
#include "sglang/ops/cuda_status.h"
#include "sglang/ops/sm100_host.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/decode_proj_sm100.cuh"
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cuda.h>
#include <cuda/ptx>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <limits>
#include <span>
namespace sglang {
namespace {
namespace dp = decode_proj;
namespace sh = sm100_host;
using u8 = std::uint8_t;
using u64 = unsigned long long;
using bf16 = __nv_bfloat16;
using sz = std::size_t;
using up = std::uintptr_t;
using Opt = std::optional<cudaError_t>;
constexpr int G = text_fp8_group_size, W = 32, AS = 2, PW = 256;
template <int R, int C, int Cp, int B, int Res, int CB = 1, bool Cmp = false> struct Tile {
    static constexpr int rows = R, cols = C, copies = Cp, batch = B, resident = Res;
    static constexpr bool wide = C == PW;
    static constexpr int cap_cols = C < 64 ? C : 64;
    static constexpr int warp_cols = wide || Cmp ? G : cap_cols;
    static constexpr int partial_cols = wide || Cmp ? 16 : warp_cols;
    static constexpr int consumers = R * C / (W * warp_cols), threads = (consumers + 2) * W;
    static constexpr int stage_bytes = (R + C) * G, copy_batch = CB, copy_slots = Cp / CB;
    static constexpr int accum_cols = R == 64 ? C / 2 : C, tmem_cols = AS * B * accum_cols;
    static constexpr int store_width = 8;
    static_assert(R == 128 || (R == 64 && C == 128));
    static_assert(G % 32 == 0 && (G % C == 0 || wide));
    static_assert(Cp % CB == 0 && (!Cmp || (R == 128 && C == 128)));
    static_assert(tmem_cols >= 32 && tmem_cols <= 512 &&
                  std::has_single_bit(static_cast<unsigned>(tmem_cols)));
};
template <class Cfg> struct Pipe {
    u64 copy_ready[Cfg::copy_slots], copy_empty[Cfg::copy_slots], accum_ready[AS], accum_empty[AS];
    unsigned tmem;
};
struct TileCoord {
    int row, col;
};
struct TileMaps {
    const CUtensorMap *act, *wt;
};
struct ConsIn {
    const float* act;
    const bf16* wt;
    int groups;
    unsigned tmem;
};
struct OutSlice {
    bf16* vals;
    int width;
};
struct SplitOut {
    OutSlice slices[3];
};
struct KShape {
    int rows, cols, groups, rtg;
};
struct GShape {
    int rows, out_w, in_w;
};
struct TmaLaunch {
    cudaStream_t stream;
    int device, rtg = 1;
};
struct PackedSlices {
    SplitOut output{};
    sz count{};
    int total_width{};
    bool wide_slices{true};
};
template <class Cfg>
__device__ void produce_tiles(Pipe<Cfg>& p, unsigned smem, TileMaps m, TileCoord t, int grps) {
    for (int g = 0; g < grps; g += Cfg::copy_batch) {
        const int sl = (g % Cfg::copies) / Cfg::copy_batch;
        if (g >= Cfg::copies)
            dp::wait_barrier(&p.copy_empty[sl], (g / Cfg::copies - 1) % 2);
        const int rem = grps - g;
        const int cnt = rem < Cfg::copy_batch ? rem : Cfg::copy_batch;
        auto* bar = &p.copy_ready[sl];
        dp::expect_bytes(bar, cnt * Cfg::stage_bytes);
        for (int o = 0; o < cnt; ++o) {
            const unsigned st = smem + (sl * Cfg::copy_batch + o) * Cfg::stage_bytes;
            const int k = (g + o) * G;
            dp::copy_tile(m.act, st, bar, {k, t.row});
            dp::copy_tile(m.wt, st + Cfg::rows * G, bar, {k, t.col});
        }
    }
}
template <class Cfg> __device__ void multiply_tiles(unsigned smem, Pipe<Cfg>& p, int grps) {
    constexpr unsigned ins = (static_cast<unsigned>(Cfg::rows / 16) << 24) |
                             (static_cast<unsigned>(Cfg::cols / 8) << 17) | (1U << 4);
    for (int g = 0; g < grps; ++g) {
        const int stg = g % Cfg::copies;
        const int csl = stg / Cfg::copy_batch;
        const int b = g / Cfg::batch;
        const int acc = g % (AS * Cfg::batch);
        if (b >= AS && g % Cfg::batch == 0)
            dp::wait_barrier(&p.accum_empty[b % AS], ((b / AS) - 1) % 2);
        if (g % Cfg::copy_batch == 0) {
            dp::wait_barrier(&p.copy_ready[csl], (g / Cfg::copies) % 2);
            dp::fence_after_sync();
        }
        const unsigned st = smem + (stg * Cfg::stage_bytes);
        const unsigned dst = p.tmem + (acc * Cfg::accum_cols);
#pragma unroll
        for (int ch = 0; ch < G; ch += 32) {
            const auto id = dp::matrix_desc(st + ch);
            const auto wd = dp::matrix_desc(st + Cfg::rows * G + ch);
            if constexpr (Cfg::rows == 64)
                asm volatile(
                    "{ .reg .pred a;\nsetp.ne.u32 a, %4, 0;\n"
                    "tcgen05.mma.ws.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, a; }" ::"r"(dst),
                    "l"(id), "l"(wd), "r"(ins), "r"(ch)
                    : "memory");
            else
                asm volatile(
                    "{ .reg .pred a;\nsetp.ne.u32 a, %4, 0;\n"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, a; }" ::"r"(dst),
                    "l"(id), "l"(wd), "r"(ins), "r"(ch)
                    : "memory");
        }
        if (g % Cfg::copy_batch == Cfg::copy_batch - 1 || g == grps - 1)
            dp::commit_mma(&p.copy_empty[csl]);
        if (g % Cfg::batch == Cfg::batch - 1 || g == grps - 1)
            dp::commit_mma(&p.accum_ready[b % AS]);
    }
}
template <class Cfg>
__device__ void accumulate(Pipe<Cfg>& p, ConsIn in, float (&res)[Cfg::warp_cols]) {
    const auto [act, wt, grps, tmem] = in;
    for (int g = 0; g < grps; ++g) {
        const int sl = g % (AS * Cfg::batch);
        const int b = g / Cfg::batch;
        const float sc = __fmul_rn(act ? act[g] : 0.0F, __bfloat162float(wt[g]));
        if (g % Cfg::batch == 0) {
            dp::wait_barrier(&p.accum_ready[b % AS], (b / AS) % 2);
            dp::fence_after_sync();
        }
#pragma unroll
        for (int base = 0; base < Cfg::warp_cols; base += Cfg::partial_cols) {
            unsigned part[Cfg::partial_cols];
            cuda::ptx::tcgen05_ld_32x32b(part, tmem + sl * Cfg::accum_cols + base);
            cuda::ptx::tcgen05_wait_ld();
#pragma unroll
            for (int c = 0; c < Cfg::partial_cols; c += 2) {
                asm("{ .reg .b64 v, s, d;\nmov.b64 v, {%2,%3};\nmov.b64 s, {%4,%4};\n"
                    "mov.b64 d, {%0,%1};\nfma.rn.f32x2 d, v, s, d;\nmov.b64 {%0,%1}, d; }"
                    : "+f"(res[base + c]), "+f"(res[base + c + 1])
                    : "r"(part[c]), "r"(part[c + 1]), "f"(sc));
            }
        }
        if (g % Cfg::batch == Cfg::batch - 1 || g == grps - 1)
            dp::release_slot(&p.accum_empty[b % AS]);
    }
}
bool packed_mlp_slices(const SplitOut& o, sz cnt, int w) {
    return cnt == 2 && o.slices[0].width == w && o.slices[1].width == w;
}
template <class Out> __device__ OutSlice locate_out(Out o, int w, int& col) {
    if constexpr (std::is_same_v<Out, SplitOut>) {
        int i = 0;
        while (i < 2 && col >= o.slices[i].width)
            col -= o.slices[i++].width;
        return o.slices[i];
    } else {
        return {o, w};
    }
}
template <class Cfg> using EpiRow = bf16[Cfg::cols + Cfg::store_width];
template <class Cfg>
__device__ __forceinline__ void store_tile(const EpiRow<Cfg>* epi, OutSlice o, TileCoord t,
                                           int rows) {
    const auto [rb, cb] = t;
    const auto [vals, w] = o;
    const bool vec = w % Cfg::store_width == 0 && reinterpret_cast<up>(vals) % 16 == 0;
    const int step = vec ? Cfg::store_width : 1;
    for (int i = static_cast<int>(threadIdx.x) * step; i < Cfg::rows * Cfg::cols;
         i += Cfg::threads * step) {
        const int r = i / Cfg::cols;
        const int c = i % Cfg::cols;
        if (rb + r < rows && cb + c < w) {
            auto* dst = vals + (static_cast<sz>(rb + r) * w) + cb + c;
            if (vec)
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&epi[r][c]);
            else
                *dst = epi[r][c];
        }
    }
}
template <class Cfg, class Out>
__global__ __launch_bounds__(Cfg::threads,
                             Cfg::resident) void fp8_tma(const __grid_constant__ CUtensorMap amap,
                                                         const __grid_constant__ CUtensorMap wmap,
                                                         const float* ascs, const bf16* wscs,
                                                         KShape ks, Out out) {
    alignas(1024) extern __shared__ unsigned char tiles[];
    __shared__ Pipe<Cfg> pipe;
    const auto [rows, cols, grps, rtg] = ks;
    auto* epi = reinterpret_cast<EpiRow<Cfg>*>(tiles);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / W;
    const int lane = tid % W;
    const int bx = static_cast<int>(blockIdx.x);
    const int rb = ((static_cast<int>(blockIdx.y) * rtg) + (bx % rtg)) * Cfg::rows;
    const int cb = (bx / rtg) * Cfg::cols;
    if (rb >= rows)
        return;
    const unsigned smem = dp::shared_address(tiles);
    if (tid == 0) {
        for (int s = 0; s < Cfg::copy_slots; ++s) {
            dp::init_barrier(&pipe.copy_ready[s], 1);
            dp::init_barrier(&pipe.copy_empty[s], 1);
        }
        for (int s = 0; s < AS; ++s) {
            dp::init_barrier(&pipe.accum_ready[s], 1);
            dp::init_barrier(&pipe.accum_empty[s], Cfg::consumers);
        }
        cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release, cuda::ptx::scope_cluster);
    }
    if (warp == Cfg::consumers)
        dp::allocate_tmem(&pipe.tmem, Cfg::tmem_cols);
    __syncthreads();
    const int rwarps = Cfg::rows / W;
    const int trow = (warp % rwarps) * W;
    const int lrow = trow + lane;
    const int lcol = (warp / rwarps) * Cfg::warp_cols;
    float res[Cfg::warp_cols] = {};
    if (warp < Cfg::consumers) {
        const int row = rb + lrow;
        const int scol = Cfg::wide ? cb + lcol : cb;
        const auto* act = row < rows ? ascs + (static_cast<sz>(row) * grps) : nullptr;
        const auto* w = wscs + (static_cast<sz>(scol / G) * grps);
        const unsigned tmem =
            pipe.tmem + (static_cast<unsigned>(trow) << 16) + (Cfg::rows == 64 ? 0 : lcol);
        accumulate(pipe, {act, w, grps, tmem}, res);
    } else if (warp == Cfg::consumers && lane == 0) {
        multiply_tiles(smem, pipe, grps);
    } else if (warp == Cfg::consumers + 1 && lane == 0) {
        produce_tiles(pipe, smem, {&amap, &wmap}, {rb, cb}, grps);
    }
    __syncthreads();
    if (warp < Cfg::consumers) {
#pragma unroll
        for (int c = 0; c < Cfg::warp_cols; c += 2)
            *reinterpret_cast<__nv_bfloat162*>(&epi[lrow][lcol + c]) =
                __floats2bfloat162_rn(res[c], res[c + 1]);
    }
    if (warp == Cfg::consumers)
        dp::free_tmem(&pipe.tmem, Cfg::tmem_cols);
    __syncthreads();
    int col = cb;
    store_tile<Cfg>(epi, locate_out(out, cols, col), {rb, col}, rows);
}
struct ByteSpan {
    up begin, end;
    bool valid() const {
        return begin != 0 && begin < end;
    }
    bool overlaps(ByteSpan o) const {
        return begin < o.end && o.begin < end;
    }
};
template <typename E> ByteSpan bspan(const E* p, sz n) {
    const auto b = reinterpret_cast<up>(p);
    if (b % alignof(E) != 0 || n > (std::numeric_limits<up>::max() - b) / sizeof(E))
        return {};
    return {b, b + (n * sizeof(E))};
}
bool valid_bufs(const u8* w, const bf16* ws, TextFp8ActivationView in, GShape gs, OutSlice out) {
    const auto [rows, ow, iw] = gs;
    static_assert(std::numeric_limits<sz>::digits >= 2 * std::numeric_limits<int>::digits);
    const auto acts = static_cast<sz>(rows);
    const auto chs = static_cast<sz>(ow);
    const auto grps = static_cast<sz>(text_fp8_group_count(iw));
    const ByteSpan dst = bspan(out.vals, acts * out.width);
    const ByteSpan srcs[]{
        bspan(w, chs * iw),
        bspan(ws, text_fp8_group_count(ow) * grps),
        bspan(in.values, acts * iw),
        bspan(in.scales, acts * grps),
    };
    return dst.valid() &&
           std::ranges::all_of(srcs, [dst](ByteSpan s) { return s.valid() && !s.overlaps(dst); });
}
cudaError_t consume_tma_err(cudaError_t d) {
    const auto rec = cudaGetLastError();
    return !ops_sm100::terminal_cuda_error(d) && ops_sm100::terminal_cuda_error(rec) ? rec : d;
}
template <class Cfg, class Out>
Opt launch_tma(const u8* w, const bf16* ws, TextFp8ActivationView in, GShape gs, Out out,
               TmaLaunch l) {
    const auto [rows, ow, iw] = gs;
    constexpr int sbytes = Cfg::copies * Cfg::stage_bytes;
    sh::DeviceInfo info{};
    if (const auto s = sh::query_device(l.device, info); !s || *s != cudaSuccess)
        return s;
    if (const auto s = sh::configure_dynamic_smem(reinterpret_cast<const void*>(fp8_tma<Cfg, Out>),
                                                  sbytes, info.max_smem_optin);
        !s || *s != cudaSuccess)
        return s ? consume_tma_err(*s) : s;
    PFN_cuTensorMapEncodeTiled_v12000 enc_fn = nullptr;
    if (const auto s = sh::tma_encoder(enc_fn); !s || *s != cudaSuccess)
        return s;
    CUtensorMap amap;
    CUtensorMap wmap;
    auto enc = dp::encode_tiled_map(enc_fn, amap, in.values,
                                    {CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, rows, iw, Cfg::rows},
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
    if (enc == CUDA_SUCCESS)
        enc = dp::encode_tiled_map(enc_fn, wmap, w,
                                   {CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, ow, iw, Cfg::cols},
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
    if (enc != CUDA_SUCCESS)
        return sh::driver_status_or_skip(enc);
    const dim3 grid((1 + (ow - 1) / Cfg::cols) * l.rtg, 1 + (rows - 1) / (Cfg::rows * l.rtg));
    fp8_tma<Cfg, Out><<<grid, Cfg::threads, sbytes, l.stream>>>(amap, wmap, in.scales, ws,
                                                                {rows, ow, iw / G, l.rtg}, out);
    const auto launched = cudaGetLastError();
    return launched == cudaSuccess ? launched : consume_tma_err(launched);
}
Opt tma_dev(cudaStream_t st, int& dev) {
    sh::DeviceInfo info{};
    const auto s = sh::stream_info(st, info);
    dev = info.device;
    return s;
}
Opt launch_single_tma(const u8* w, const bf16* ws, TextFp8ActivationView in, GShape gs, bf16* out,
                      TmaLaunch l, bool grp) {
    const auto [rows, ow, iw] = gs;
    auto run = [&]<class Cfg>(int rtg) {
        return launch_tma<Cfg>(w, ws, in, gs, out, {l.stream, l.device, rtg});
    };
    const bool g4k = grp && rows == 4096 && ow == 5120;
    Opt s;
    if (rows == 1024 && ow == 5120 && iw == 17408)
        s = run.template operator()<Tile<128, 128, 6, 2, 1, 2>>(8);
    else if (g4k && iw == 3072)
        s = run.template operator()<Tile<128, PW, 3, 1, 1>>(1);
    else if (g4k && iw == 6144)
        s = run.template operator()<Tile<128, PW, 4, 1, 1>>(rows / 128);
    if (s)
        return s;
    if (rows > 128 && (rows < 1024 || grp) && (ow >= 8192 || iw >= 6144))
        if (const auto r =
                run.template operator()<Tile<128, 128, 6, 2, 1, 2>>(1 + ((rows - 1) / 128)))
            return r;
    if ((rows <= 64 && ow >= 4096) || (iw >= 8192 && rows < 1024))
        return run.template operator()<Tile<64, 128, 6, 2, 1>>(1);
    if (ow >= 8192 || iw >= 6144)
        return run.template operator()<Tile<128, 128, 6, 2, 1>>(1);
    if (ow < 1024)
        return run.template operator()<Tile<128, 32, 4, 1, 2>>(1);
    return run.template operator()<Tile<128, 64, 4, 1, 2>>(1);
}
Opt collect_slices(std::span<const PrefillFp8Projection> ps, int iw, PackedSlices& pk) {
    const auto& first = *ps.begin();
    const auto sw = static_cast<sz>(iw / G);
    for (const auto& p : ps) {
        if (p.width <= 0 || p.width > std::numeric_limits<int>::max() - pk.total_width)
            return cudaErrorInvalidValue;
        const auto w = bspan(first.weight, static_cast<sz>(pk.total_width) * iw);
        const auto s = bspan(first.scales, static_cast<sz>(pk.total_width / G) * sw);
        if (p.width % G != 0 || reinterpret_cast<up>(p.weight) != w.end ||
            reinterpret_cast<up>(p.scales) != s.end)
            return std::nullopt;
        pk.wide_slices &= p.width % PW == 0;
        pk.output.slices[pk.count++] = {p.output, p.width};
        pk.total_width += p.width;
    }
    return cudaSuccess;
}
bool valid_slices(const PrefillFp8Projection& first, TextFp8ActivationView in, GShape gs,
                  const PackedSlices& pk) {
    for (sz i = 0; i < pk.count; ++i) {
        const auto dst = pk.output.slices[i];
        if (!valid_bufs(first.weight, first.scales, in, gs, dst))
            return false;
        const auto sp = bspan(dst.vals, static_cast<sz>(gs.rows) * dst.width);
        for (sz j = 0; j < i; ++j)
            if (const auto [o, ow] = pk.output.slices[j];
                sp.overlaps(bspan(o, static_cast<sz>(gs.rows) * ow)))
                return false;
    }
    return true;
}
bool prefer_wide_packed(GShape gs, const PackedSlices& pk, bool grp, int sms, bool w_mlp) {
    const auto [rows, tw, iw] = gs;
    const auto& [out, cnt, pw, wsl] = pk;
    if (!wsl)
        return false;
    const bool tp2 = (cnt == 2 && out.slices[0].width == 5120 && out.slices[1].width == 3072) ||
                     (cnt == 3 && out.slices[0].width == 6144 && out.slices[1].width == 512 &&
                      out.slices[2].width == 512);
    if (grp && iw == 5120 && (rows == 2048 || rows == 4096) &&
        (w_mlp || (rows == 4096 && (tp2 || packed_mlp_slices(out, cnt, 8704)))))
        return true;
    using WideTile = Tile<128, PW, 4, 1, 1>;
    return sms > 0 && rows % WideTile::rows == 0 &&
           static_cast<std::int64_t>(rows / WideTile::rows) * (tw / WideTile::cols) * 2 >=
               static_cast<std::int64_t>(sms) * 3;
}
Opt launch_packed_tma(const PrefillFp8Projection& first, TextFp8ActivationView in, GShape gs,
                      const PackedSlices& pk, TmaLaunch l, bool grp, int sms) {
    const auto [rows, tw, iw] = gs;
    const auto& [out, cnt, pw, wsl] = pk;
    auto run = [&]<class Cfg>(int rtg) {
        return launch_tma<Cfg>(first.weight, first.scales, in, gs, out, {l.stream, l.device, rtg});
    };
    const bool mlp_c = packed_mlp_slices(out, cnt, 17408);
    const bool w_mlp = mlp_c || tw == 16384 || tw == 14336;
    using WideTile = Tile<128, PW, 4, 1, 1>;
    if (prefer_wide_packed(gs, pk, grp, sms, w_mlp))
        if (const auto s = run.template operator()<WideTile>(rows / WideTile::rows))
            return s;
    if ((rows == 768 || grp) && iw == 5120 && mlp_c)
        if (const auto s = run.template operator()<Tile<128, 128, 3, 1, 2, 1, true>>(rows / 128))
            return s;
    if (rows == 1024 && iw == 5120 && wsl && w_mlp)
        if (const auto s = run.template operator()<WideTile>(mlp_c ? 8 : 1))
            return s;
    if (rows < 1024 || grp) {
        const int rtg = 1 + ((rows - 1) / 128);
        if (const auto s = wsl ? run.template operator()<Tile<128, PW, 4, 1, 1, 2>>(rtg)
                               : run.template operator()<Tile<128, 128, 6, 2, 1, 2>>(rtg))
            return s;
    }
    return run.template operator()<Tile<128, 128, 6, 2, 1>>(1);
}
}
Opt try_text_fp8_gemm_sm100(const u8* w, const bf16* ws, TextFp8ActivationView in, int rows,
                            int out_w, int in_w, bf16* out, cudaStream_t st) {
    return try_text_fp8_gemm_sm100(w, ws, in, rows, out_w, in_w, out, st, false);
}
Opt try_text_fp8_gemm_sm100(const u8* w, const bf16* ws, TextFp8ActivationView in, int rows,
                            int out_w, int in_w, bf16* out, cudaStream_t st, bool allow_large,
                            bool grp) {
    const GShape gs{rows, out_w, in_w};
    if (rows <= 0 || out_w <= 0 || in_w <= 0 || !valid_bufs(w, ws, in, gs, {out, out_w}))
        return cudaErrorInvalidValue;
    int mr = text_embedding_max_rows;
    if (allow_large)
        mr = grp ? grouped_prefill_max_rows : serial_prefill_max_rows;
    if (rows < 3 || rows > mr || in_w % G != 0 || !dp::aligned16(w) || !dp::aligned16(in.values))
        return std::nullopt;
    int dev = 0;
    if (const auto s = tma_dev(st, dev); s != cudaSuccess)
        return s;
    return launch_single_tma(w, ws, in, gs, out, {st, dev}, grp);
}
Opt try_prefill_fp8_packed_sm100(TextFp8ActivationView in, int rows, int in_w,
                                 const PrefillFp8Projection* ps, sz cnt, cudaStream_t st,
                                 bool grp) {
    if (rows <= 0 || in_w <= 0 || cnt < 2 || cnt > 3)
        return cudaErrorInvalidValue;
    const std::span slices(ps, cnt);
    const auto& first = slices.front();
    const int mr = grp ? grouped_prefill_max_rows : serial_prefill_max_rows;
    if (rows < 256 || rows > mr || in_w % G != 0 || !dp::aligned16(in.values) ||
        !dp::aligned16(first.weight))
        return std::nullopt;
    PackedSlices pk;
    if (const auto s = collect_slices(slices, in_w, pk); s != cudaSuccess)
        return s;
    const GShape gs{rows, pk.total_width, in_w};
    if (!valid_slices(first, in, gs, pk))
        return cudaErrorInvalidValue;
    dp::LaunchTarget tgt{};
    const auto prep = dp::prepare_launch(st, tgt);
    if (prep && *prep != cudaSuccess)
        return prep;
    if (!prep) {
        if (const auto s = tma_dev(st, tgt.device); s != cudaSuccess)
            return s;
        tgt.sm_count = 0;
    }
    return launch_packed_tma(first, in, gs, pk, {st, tgt.device}, grp, tgt.sm_count);
}
Opt try_prefill_fp8_packed_sm100(TextFp8ActivationView in, int rows, int in_w,
                                 std::initializer_list<PrefillFp8Projection> ps, cudaStream_t st,
                                 bool grp) {
    return try_prefill_fp8_packed_sm100(in, rows, in_w, ps.begin(), ps.size(), st, grp);
}
}
