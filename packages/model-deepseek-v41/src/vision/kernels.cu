#include "sglang/model_deepseek_v41/core.h"
#include <cute/arch/copy_sm100.hpp>
#include <cutlass/gemm/device/gemm.h>
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
using Bf16 = __nv_bfloat16;
using Element = cutlass::bfloat16_t;
using Word = uint32_t;
constexpr int thr = 256, pw = 3 * vision::patch_edge * vision::patch_edge, mw = vision::model_width,
              hw = 64, nheads = vision::heads, mlpw = vision::mlp_width, me = vision::merge_edge,
              ma = me * me, mgw = mw * ma, qkvw = 3 * mw, guw = 2 * mlpw, rp = hw / 2, rap = rp / 2,
              rpos = (vision::max_image_rows - 3) * me, tr = 128, kt = 128, md = 16, tcol = 256,
              wsz = 32;
constexpr float slog2 = 0.125F * 1.4426950408889634F;
#include "rotary_rounding.inc"
static_assert(sizeof(rotary_rounding) == rpos * sizeof(uint64_t));
struct Proj {
    Matrix w{};
    const Bf16* b = nullptr;
};
struct Bounds {
    const Bf16 *s, *nl, *e;
};
struct Geom {
    VisionGrid mg;
    int p, c, out;
};
struct Layer {
    const Bf16 *n1 = nullptr, *n2 = nullptr;
    Proj qkv, attn, gu, dn;
};
struct Ws {
    Bf16 *res, *mid, *prj;
    float2* rot;
};
template <int A, int M, int N>
using Gemm = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor, Element, cutlass::layout::ColumnMajor, Element,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<M, N, 32>, cutlass::gemm::GemmShape<32, 32, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<Element, 8, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3, A, A>;
template <typename K>
void run_gemm(const Bf16* in, const Proj& p, Bf16* out, int rows, cudaStream_t s) {
    const auto& w = p.w;
    const auto* b = reinterpret_cast<const Element*>(p.b);
    auto* o = reinterpret_cast<Element*>(out);
    const typename K::Arguments args{
        {rows, w.rows, w.cols},
        {reinterpret_cast<const Element*>(in), w.cols},
        {static_cast<const Element*>(w.data), w.cols},
        {b != nullptr ? b : o, b != nullptr ? 0 : w.rows},
        {o, w.rows},
        {1.0F, b != nullptr ? 1.0F : 0.0F},
    };
    if (const auto st = K{}(args, nullptr, s); st != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("Project vision rows: ") + cutlassGetStatusString(st));
}
void project(const Bf16* in, const Proj& p, Bf16* out, int rows, cudaStream_t s) {
    if (p.w.cols == pw)
        run_gemm<Gemm<4, 64, 64>>(in, p, out, rows, s);
    else if (rows <= 32)
        run_gemm<Gemm<8, 32, 128>>(in, p, out, rows, s);
    else
        run_gemm<Gemm<8, 64, 64>>(in, p, out, rows, s);
}
template <typename K, typename... A> void launch_1d(K k, int n, cudaStream_t s, A... a) {
    k<<<(n + thr - 1) / thr, thr, 0, s>>>(a..., n);
    check_cuda(cudaGetLastError());
}
__device__ int tid1d() {
    return static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
}
__global__ void cvt_k(const float* in, Bf16* out, int n) {
    if (const int i = tid1d(); i < n)
        out[i] = __float2bfloat16(in[i]);
}
__global__ void rms_k(const Bf16* in, Bf16* out, const Bf16* w) {
    __shared__ float part[thr];
    const int row = static_cast<int>(blockIdx.x) * mw;
    const int l = static_cast<int>(threadIdx.x);
    const int ls = static_cast<int>(blockDim.x);
    float s[4]{};
    for (int c = l * 4; c < mw; c += ls * 4) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x = __bfloat162float(in[row + c + i]);
            s[i] = __fadd_rn(s[i], x * x);
        }
    }
    float t = ((s[0] + s[1]) + s[2]) + s[3];
    if (ls > wsz) {
        part[l] = t;
        for (int st = ls / 2; st >= wsz; st /= 2) {
            __syncthreads();
            if (l < st)
                part[l] = t += part[l + st];
        }
    }
    if (l < wsz) {
        for (int st = wsz / 2; st > 0; st /= 2)
            t += __shfl_down_sync(0xffffffff, t, st);
        if (l == 0)
            part[0] = rsqrtf((t / mw) + 1e-6F);
    }
    __syncthreads();
    for (int c = l; c < mw; c += ls)
        out[row + c] =
            __float2bfloat16(__bfloat162float(in[row + c]) * part[0] * __bfloat162float(w[c]));
}
void rms(const Bf16* in, const Bf16* w, Bf16* out, int rows, cudaStream_t s) {
    const auto sp = std::min(std::bit_floor(static_cast<unsigned>(rows)), 512U / wsz);
    rms_k<<<rows, std::min(static_cast<unsigned>(thr), 512U / sp), 0, s>>>(in, out, w);
    check_cuda(cudaGetLastError());
}
__global__ void rope_k(float2* coeff, VisionGrid g, int n) {
    const int i = tid1d();
    if (i >= n)
        return;
    const int row = i / rp;
    const int pair = i % rp;
    const int pos = pair < rap ? row / g.width : row % g.width;
    const auto fi = static_cast<unsigned>(pair % rap);
    const float freq = 1.0F / static_cast<float>(pow(10000.0, static_cast<double>(fi) / rap));
    double s = 0.0;
    double c = 0.0;
    sincos(static_cast<double>(static_cast<float>(pos) * freq), &s, &c);
    const auto cr = rotary_rounding[pos] >> (4U * fi);
    const int cx = static_cast<int>(cr & 1U) - static_cast<int>(cr & 2U);
    const int cy = static_cast<int>((cr >> 2) & 1U) - static_cast<int>((cr >> 2) & 2U);
    coeff[i] = make_float2(
        __uint_as_float(__float_as_uint(static_cast<float>(c)) + static_cast<unsigned>(cx)),
        __uint_as_float(__float_as_uint(static_cast<float>(s)) + static_cast<unsigned>(cy)));
}
__global__ void rot_k(Bf16* qkv, const float2* coeff, int n) {
    const int i = tid1d();
    if (i >= n)
        return;
    const int row = i / (nheads * rp);
    const int h = i / rp % nheads;
    const int pair = i % rp;
    const float2 r = coeff[(row * rp) + pair];
    Bf16* f = qkv + (static_cast<size_t>(row) * qkvw) + (static_cast<size_t>(h) * hw) + pair;
    for (int t = 0; t < 2; ++t, f += mw) {
        const float x = __bfloat162float(f[0]);
        const float y = __bfloat162float(f[rp]);
        f[0] = __float2bfloat16(__fsub_rn(x * r.x, y * r.y));
        f[rp] = __float2bfloat16(__fadd_rn(y * r.x, x * r.y));
    }
}
__global__ void add_k(Bf16* r, const Bf16* b, int n) {
    if (const int i = tid1d(); i < n)
        r[i] = __hadd(r[i], b[i]);
}
__global__ void gate_k(const Bf16* gu, Bf16* out, int n) {
    if (const int i = tid1d(); i < n) {
        const int src = ((i / mlpw) * mlpw) + i;
        const float x = __bfloat162float(gu[src]);
        out[i] = __hmul(__float2bfloat16(x / (1.0F + expf(-x))), gu[src + mlpw]);
    }
}
__global__ void merge_k(const Bf16* in, Bf16* out, VisionGrid g, VisionGrid mg, int n) {
    const int i = tid1d();
    if (i >= n)
        return;
    const int row = i / mgw;
    const int ch = i % mgw / ma;
    const int p = i % ma;
    const int h = ((row / mg.width) * me) + (p / me);
    const int w = ((row % mg.width) * me) + (p % me);
    out[i] =
        h < g.height && w < g.width ? in[(((h * g.width) + w) * mw) + ch] : __float2bfloat16(0.0F);
}
__global__ void gelu_k(Bf16* in, int n) {
    if (const int i = tid1d(); i < n) {
        const float x = __bfloat162float(in[i]);
        in[i] = __float2bfloat16((x * 0.5F) * (1.0F + erff(x * 0.7071067811865475F)));
    }
}
__global__ void pack_k(const Bf16* in, Bounds b, int w, Bf16* out, int n) {
    const int i = tid1d();
    if (i >= n)
        return;
    const int rows = n / hidden_width;
    const int row = i / hidden_width;
    const int col = i % hidden_width;
    const int gc = (row - 1) % (w + 1);
    const Bf16* src = b.s;
    if (row == rows - 1)
        src = b.e;
    else if (row > 0)
        src = gc == w ? b.nl
                      : in + (static_cast<size_t>((((row - 1) / (w + 1)) * w) + gc) * hidden_width);
    out[i] = src[col];
}
struct alignas(128) Tile {
    Bf16 q[tr][hw], kv[kt][hw];
    uint64_t bar;
    Word addr;
};
__device__ Word smem(const void* p) {
    return static_cast<Word>(__cvta_generic_to_shared(p));
}
__device__ uint64_t desc(const Bf16* p, bool mn = false) {
    return (2ULL << 61) | (1ULL << 46) | (64ULL << 32) | ((mn ? 512ULL : 1ULL) << 16) |
           (smem(p) >> 4);
}
__device__ void stage(const Bf16* in, Bf16* dst, int valid) {
    constexpr Word it = sizeof(uint4) / sizeof(Bf16);
    constexpr Word pk = hw / it;
    for (Word i = threadIdx.x; i < tr * pk; i += tr) {
        const Word r = i / pk;
        const Word c = (i % pk) * it;
        *reinterpret_cast<uint4*>(dst + (static_cast<size_t>(r) * hw) + (c ^ ((r % 8U) * it))) =
            r < static_cast<Word>(valid)
                ? *reinterpret_cast<const uint4*>(in + (static_cast<size_t>(r) * qkvw) + c)
                : uint4{};
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ void sync_mma(Tile& t, int ph, bool arr) {
    if (arr)
        asm volatile(
            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(smem(&t.bar))
            : "memory");
    asm volatile(
        "{ .reg .pred d; W: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 d, [%0], %1; "
        "@!d bra.uni W; } tcgen05.fence::after_thread_sync;" ::"r"(smem(&t.bar)),
        "r"(ph)
        : "memory");
}
template <class L, size_t N, size_t... I>
__device__ void tload(Word a, Word (&d)[N], [[maybe_unused]] std::index_sequence<I...> s) {
    L::copy(a, d[I]...);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
template <size_t... I>
__device__ void tstore(Word a, const Word* d, [[maybe_unused]] std::index_sequence<I...> s) {
    cute::SM100::TMEM::STORE::SM100_TMEM_STORE_32dp32b64x::copy(d[I]..., a);
    asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ float exp2a(float v) {
    float r = 0.0F;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
}
__device__ float probs(Word a, float2& m, int valid) {
    Word sc[kt];
    Word pk[kt / 2];
    tload<cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b128x>(a, sc,
                                                                std::make_index_sequence<kt>{});
    float v[kt];
    float mx = m.x;
#pragma unroll
    for (int i = 0; i < kt; ++i)
        mx = fmaxf(mx, v[i] = i < valid ? __uint_as_float(sc[i]) * slog2 : -1.0e8F);
#pragma unroll
    for (int i = 0; i < kt; i += 2) {
        v[i] = exp2a(v[i] - mx);
        v[i + 1] = exp2a(v[i + 1] - mx);
        pk[i / 2] = static_cast<Word>(__bfloat16_as_ushort(__float2bfloat16(v[i]))) |
                    (static_cast<Word>(__bfloat16_as_ushort(__float2bfloat16(v[i + 1]))) << 16);
    }
    const float cr = exp2a(m.x - mx);
#pragma unroll
    for (int st = 2; st < kt; st *= 2) {
#pragma unroll
        for (int i = 0; i < kt; i += st * 2) {
            v[i] += v[i + st];
            v[i + 1] += v[i + st + 1];
        }
    }
    m = make_float2(mx, fmaf(m.y, cr, v[0] + v[1]));
    tstore(a, pk, std::make_index_sequence<kt / 2>{});
    return cr;
}
__global__ __launch_bounds__(tr, 2) void attn_k(const Bf16* qkv, Bf16* out, int rows) {
    __shared__ Tile t;
    const int tid = static_cast<int>(threadIdx.x);
    const int q = static_cast<int>(blockIdx.x) * tr;
    const auto h = static_cast<size_t>(blockIdx.y) * hw;
    if (tid < wsz)
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1; "
            "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(smem(&t.addr)),
            "n"(tcol)
            : "memory");
    if (tid == 0)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem(&t.bar)) : "memory");
    stage(qkv + (static_cast<size_t>(q) * qkvw) + h, &t.q[0][0], rows - q);
    __syncthreads();
    const Word sa = t.addr + ((static_cast<Word>(tid) / wsz) << 21);
    const Word oa = sa + kt;
    float2 m = make_float2(-CUDART_INF_F, 0.0F);
    for (int k = 0; k < rows; k += kt) {
        const int v = min(kt, rows - k);
        const Bf16* kp = qkv + (static_cast<size_t>(k) * qkvw) + mw + h;
        stage(kp, &t.kv[0][0], v);
        __syncthreads();
        if (tid == 0) {
            constexpr Word inst = (8U << 24) | (16U << 17) | (1U << 10) | (1U << 7) | (1U << 4);
            for (int c = 0; c < hw; c += md)
                asm volatile(
                    "{ .reg .pred u; setp.ne.u32 u, %4, 0; "
                    "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, u; }" ::"r"(t.addr),
                    "l"(desc(&t.q[0][c])), "l"(desc(&t.kv[0][c])), "r"(inst), "r"(c)
                    : "memory");
        }
        sync_mma(t, 0, tid == 0);
        stage(kp + mw, &t.kv[0][0], v);
        const float cr = probs(sa, m, v);
        if (k != 0 && __any_sync(0xffffffffU, static_cast<int>(cr != 1.0F)) != 0) {
            Word vs[hw];
            tload<cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b64x>(
                oa, vs, std::make_index_sequence<hw>{});
#pragma unroll
            for (Word& x : vs)
                x = __float_as_uint(__uint_as_float(x) * cr);
            tstore(oa, vs, std::make_index_sequence<hw>{});
        }
        __syncthreads();
        if (tid == 0) {
            constexpr Word inst =
                (8U << 24) | (8U << 17) | (1U << 16) | (1U << 10) | (1U << 7) | (1U << 4);
            for (int r = 0; r < kt; r += md)
                asm volatile("{ .reg .pred u; setp.ne.u32 u, %4, 0; "
                             "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, u; }" ::"r"(
                                 t.addr + kt),
                             "r"(t.addr + (r / 2)), "l"(desc(&t.kv[r][0], true)), "r"(inst),
                             "r"(static_cast<Word>(k != 0 || r != 0))
                             : "memory");
        }
        sync_mma(t, 1, tid == 0);
    }
    Word vs[hw];
    tload<cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b64x>(oa, vs,
                                                               std::make_index_sequence<hw>{});
    if (q + tid < rows) {
        auto* dst = out + (static_cast<size_t>(q + tid) * mw) + h;
#pragma unroll
        for (int c = 0; c < hw; ++c) {
            float nm = 0.0F;
            asm("div.full.f32 %0, %1, %2;" : "=f"(nm) : "f"(__uint_as_float(vs[c])), "f"(m.y));
            dst[c] = __float2bfloat16(nm);
        }
    }
    __syncthreads();
    if (tid < wsz)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(t.addr),
                     "n"(tcol)
                     : "memory");
}
Geom geometry(VisionGrid g) {
    if (g.height <= 0 || g.width <= 0)
        throw std::invalid_argument("DeepSeek vision grid dimensions must be positive");
    const int h = ((g.height - 1) / me) + 1;
    const int w = ((g.width - 1) / me) + 1;
    const auto out = (static_cast<int64_t>(h) * (w + 1)) + 2;
    if (out > vision::max_image_rows)
        throw std::invalid_argument("DeepSeek vision grid exceeds the per-image token limit");
    return {{h, w}, g.height * g.width, h * w, static_cast<int>(out)};
}
const Matrix& bw(const RankWeights& w, std::string_view n, int2 d) {
    const Matrix& m = w.at(n);
    if (m.format != WeightFormat::bf16 || m.rows != d.x || m.cols != d.y)
        throw std::invalid_argument("Invalid DeepSeek vision tensor: " + std::string(n));
    return m;
}
const Bf16* vec(const RankWeights& w, std::string_view n, int d) {
    return static_cast<const Bf16*>(bw(w, n, {d, 1}).data);
}
Proj proj(const RankWeights& w, const std::string& n, int2 io, bool b = false) {
    return {bw(w, n + ".weight", {io.y, io.x}), b ? vec(w, n + ".bias", io.y) : nullptr};
}
Ws reserve(DeviceBuffer& s, int dev, Geom g) {
    const auto p = static_cast<size_t>(g.p);
    const auto c = static_cast<size_t>(g.c);
    const size_t r = p * mw;
    const size_t m = (std::max(p * mlpw, c * mgw) + 127U) & ~size_t{127};
    const size_t j = (std::max(p * guw, c * hidden_width) + 127U) & ~size_t{127};
    const size_t o = r + m + j;
    s.reserve(dev, (o * sizeof(Bf16)) + (p * rp * sizeof(float2)));
    auto* b = static_cast<Bf16*>(s.data());
    return {b, b + r, b + r + m, reinterpret_cast<float2*>(b + o)};
}
}
class VisionEncoder::State {
  public:
    explicit State(const RankWeights& w)
        : dev(w.device()), patch(proj(w, "vision.patch_embed.proj", {pw, mw}, true)),
          a1(proj(w, "aligner.w1", {mgw, hidden_width}, true)),
          a2(proj(w, "aligner.w2", {hidden_width, hidden_width}, true)),
          fnorm(vec(w, "vision.norm.weight", mw)), b{
                                                       vec(w, "image_start", hidden_width),
                                                       vec(w, "image_newline", hidden_width),
                                                       vec(w, "image_end", hidden_width),
                                                   } {
        for (int i = 0; i < vision::layers; ++i) {
            const auto n = "vision.blocks." + std::to_string(i);
            layers[i] = {
                vec(w, n + ".norm1.weight", mw),
                vec(w, n + ".norm2.weight", mw),
                proj(w, n + ".attn.wqkv", {mw, qkvw}, true),
                proj(w, n + ".attn.wo", {mw, mw}, true),
                proj(w, n + ".mlp.w1", {mw, guw}),
                proj(w, n + ".mlp.w2", {mlpw, mw}),
            };
        }
    }
    int dev;
    Proj patch, a1, a2;
    std::array<Layer, vision::layers> layers;
    const Bf16* fnorm;
    Bounds b;
    DeviceBuffer storage;
};
VisionEncoder::VisionEncoder(const RankWeights& w) : state_(std::make_shared<State>(w)) {
}
void VisionEncoder::reserve_workspace() {
    constexpr int c = vision::max_image_rows - 2;
    reserve(state_->storage, state_->dev, {{}, c * ma, c, 0});
}
size_t VisionEncoder::device_bytes() const noexcept {
    return state_->storage.size();
}
void VisionEncoder::encode(std::span<const float> patches, std::span<const VisionGrid> grids,
                           void* out_ptr, cudaStream_t s) {
    size_t rows = 0;
    size_t elems = 0;
    for (const auto g : grids) {
        const auto img = geometry(g);
        rows += img.out;
        if (rows > max_positions)
            throw std::invalid_argument("DeepSeek vision spans exceed the context limit");
        elems += static_cast<size_t>(img.p) * pw;
    }
    if (patches.size() != elems || (rows != 0 && out_ptr == nullptr))
        throw std::invalid_argument("Invalid DeepSeek vision encoder buffers");
    if (rows == 0)
        return;
    const DeviceGuard guard(state_->dev);
    auto* out = static_cast<Bf16*>(out_ptr);
    auto& st = *state_;
    try {
        for (const auto g : grids) {
            const auto img = geometry(g);
            const size_t el = static_cast<size_t>(img.p) * pw;
            const auto ws = reserve(st.storage, st.dev, img);
            auto* in = reinterpret_cast<float*>(ws.prj);
            copy_h2d(in, el * sizeof(float), patches.data(), s);
            launch_1d(cvt_k, img.p * pw, s, in, ws.mid);
            project(ws.mid, st.patch, ws.res, img.p, s);
            launch_1d(rope_k, img.p * rp, s, ws.rot, g);
            for (const auto& l : st.layers) {
                rms(ws.res, l.n1, ws.mid, img.p, s);
                project(ws.mid, l.qkv, ws.prj, img.p, s);
                launch_1d(rot_k, img.p * nheads * rp, s, ws.prj, ws.rot);
                attn_k<<<dim3((img.p + tr - 1) / tr, nheads), tr, 0, s>>>(ws.prj, ws.mid, img.p);
                check_cuda(cudaGetLastError());
                project(ws.mid, l.attn, ws.prj, img.p, s);
                launch_1d(add_k, img.p * mw, s, ws.res, ws.prj);
                rms(ws.res, l.n2, ws.mid, img.p, s);
                project(ws.mid, l.gu, ws.prj, img.p, s);
                launch_1d(gate_k, img.p * mlpw, s, ws.prj, ws.mid);
                project(ws.mid, l.dn, ws.prj, img.p, s);
                launch_1d(add_k, img.p * mw, s, ws.res, ws.prj);
            }
            rms(ws.res, st.fnorm, ws.res, img.p, s);
            launch_1d(merge_k, img.c * mgw, s, ws.res, ws.mid, g, img.mg);
            project(ws.mid, st.a1, ws.prj, img.c, s);
            launch_1d(gelu_k, img.c * hidden_width, s, ws.prj);
            project(ws.prj, st.a2, ws.mid, img.c, s);
            launch_1d(pack_k, img.out * hidden_width, s, ws.mid, st.b, img.mg.width, out);
            check_cuda(cudaStreamSynchronize(s));
            patches = patches.subspan(el);
            out += static_cast<size_t>(img.out) * hidden_width;
        }
    } catch (...) {
        static_cast<void>(cudaStreamSynchronize(s));
        throw;
    }
}
}
