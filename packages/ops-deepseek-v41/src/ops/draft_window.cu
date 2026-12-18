#include "sglang/ops_deepseek_v41/detail/ops.h"
#include <cuda.h>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <atomic>
#include <cmath>
namespace sglang::deepseek_v41 {
namespace {
using bf16 = __nv_bfloat16;
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i32t = int32_t;
using i64t = int64_t;
template <class T, class U> __host__ __device__ constexpr T as(const U& v) {
    return static_cast<T>(v);
}
template <class T, class U> __host__ __device__ __forceinline__ T rc(U p) {
    return reinterpret_cast<T>(p);
}
constexpr i32t kTile = 16, kD = head_width, kHeads = 64, kElems = 8, kGroups = kD / kElems,
               kDraftMaxKv = 144, kDraftM = 128, kDraftT = 256, kDraftRaw = 32;
constexpr u32 kFull = 0xffffffffU;
constexpr float kLog2E = 1.4426950408889634F;
struct DraftAttnSpec {
    i32t n, heads, rows_cta, h_tile;
    float scale;
};
struct alignas(1024) DraftSmem {
    alignas(1024) u16 kv[head_width / 64][kDraftMaxKv][64];
    alignas(1024) u16 p[3][kDraftM][64];
    const u8* rec[kDraftMaxKv];
    float ws[8];
    u64 bar;
    u32 tmem;
};
template <bool Max, i32t W = 8> __device__ float shfl_red(float v) {
    for (i32t d = W / 2; d > 0; d /= 2) {
        const float o = __shfl_xor_sync(kFull, v, d, W);
        v = Max ? fmaxf(v, o) : v + o;
    }
    return v;
}
__device__ const u8* window_rec(CacheView c, QuerySpan s, i32t pos) {
    return pos >= s.swa_chunk_first
               ? c.swa_chunk + ((s.swa_chunk_base + pos - s.swa_chunk_first) * swa_row_bytes)
               : c.swa_ring + ((s.swa_ring_base + (pos % s.swa_ring_rows)) * swa_row_bytes);
}
struct Fp8PairIn {
    u64 d;
    u16 sc;
};
__device__ __forceinline__ u32 cvt_fp8x2(Fp8PairIn in) {
    u32 o{};
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0,%1,%2;"
        : "=r"(o)
        : "h"(as<u16>(in.d)), "h"(in.sc));
    return o;
}
__device__ __forceinline__ u32 d_smu(const void* p) {
    return as<u32>(__cvta_generic_to_shared(p));
}
template <u32 L, u32 S> __device__ __forceinline__ u64 d_sdesc(u32 a) {
    return u64{(a & 0x3ffffU) >> 4U} | (u64{L >> 4U} << 16U) | (u64{S >> 4U} << 32U) |
           (u64{1U} << 46U) | (u64{2U} << 61U);
}
__device__ __forceinline__ constexpr u32 d_idesc(u32 n, u32 b_mn) {
    return (1U << 4) | (1U << 7) | (1U << 10) | (b_mn << 16) | ((n / 8U) << 17) | (8U << 24);
}
struct DraftMmaArgs {
    u32 tc;
    u64 a;
    u64 db;
    u32 id;
    u32 acc;
};
template <bool Ts> __device__ __forceinline__ void d_mma(DraftMmaArgs m) {
    if constexpr (Ts)
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p,%4,0;\n"
                     "tcgen05.mma.cta_group::1.kind::f16 [%0],[%1],%2,%3,p;\n}"
                     :
                     : "r"(m.tc), "r"(as<u32>(m.a)), "l"(m.db), "r"(m.id), "r"(m.acc)
                     : "memory");
    else
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p,%4,0;\n"
                     "tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,p;\n}"
                     :
                     : "r"(m.tc), "l"(m.a), "l"(m.db), "r"(m.id), "r"(m.acc)
                     : "memory");
}
__device__ __forceinline__ void d_wait(u64* b, u32& ph) {
    asm volatile("{.reg .pred r;\nW: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
                 "r,[%0],%1;\n@!r bra.uni W;}\ntcgen05.fence::after_thread_sync;"
                 :
                 : "r"(d_smu(b)), "r"(ph)
                 : "memory");
    ph ^= 1U;
}
__device__ __forceinline__ void d_sync_tmem() {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
}
__device__ __forceinline__ void d_commit(u64* b) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
                 :
                 : "r"(d_smu(b))
                 : "memory");
}
struct KvLen {
    i32t cnt;
    i32t npad;
};
struct UnpackCtx {
    i32t r0;
    u32 st;
    i32t npad;
};
__device__ void draft_unpack_tile(DraftSmem& sh, const u8 (*raw)[kDraftRaw][swa_row_bytes],
                                  UnpackCtx u) {
    const u32 ut = threadIdx.x;
    const u32 w = ut >> 5U;
    const u32 l = ut & 31U;
    const u32 db = l >> 2U;
    const u32 c0 = (l & 3U) * 2U;
    for (u32 j = 0U; j < 4U; ++j) {
        const u32 lr = (w * 4U) + j;
        const i32t r = u.r0 + as<i32t>(lr);
        if (r >= u.npad)
            break;
        uint4 v0{};
        uint4 v1{};
        if (sh.rec[r] != nullptr) {
            const u8* rec = raw[u.st][lr];
            const u64 b0 = rc<const u64*>(rec)[as<size_t>(l) * 2U];
            const u64 b1 = rc<const u64*>(rec)[(as<size_t>(l) * 2U) + 1U];
            const u16 sc = as<u16>(rec[head_width + as<i32t>(l >> 1U)] * 257U);
            v0 = {
                cvt_fp8x2({b0, sc}),
                cvt_fp8x2({b0 >> 16U, sc}),
                cvt_fp8x2({b0 >> 32U, sc}),
                cvt_fp8x2({b0 >> 48U, sc}),
            };
            v1 = {
                cvt_fp8x2({b1, sc}),
                cvt_fp8x2({b1 >> 16U, sc}),
                cvt_fp8x2({b1 >> 32U, sc}),
                cvt_fp8x2({b1 >> 48U, sc}),
            };
        }
        const u32 ru = as<u32>(r);
        *rc<uint4*>(&sh.kv[db][r][as<size_t>(c0 ^ (ru & 7U)) * 8U]) = v0;
        *rc<uint4*>(&sh.kv[db][r][as<size_t>((c0 + 1U) ^ (ru & 7U)) * 8U]) = v1;
    }
}
__device__ void draft_load_kv(DraftSmem& sh, CacheView c, QuerySpan sp, KvLen kl) {
    const u32 ut = threadIdx.x;
    const u32 w = ut >> 5U;
    const u32 l = ut & 31U;
    const auto t = as<i32t>(ut);
    if (t < kl.npad)
        sh.rec[t] = t < kl.cnt ? window_rec(c, sp, sp.swa_first + t) : nullptr;
    __syncthreads();
    auto* raw = rc<u8(*)[kDraftRaw][swa_row_bytes]>(sh.p);
    auto cp = [&](i32t r0, u32 st) {
#pragma unroll
        for (u32 j = 0U; j < 4U; ++j) {
            const u32 lr = (w * 4U) + j;
            const i32t r = r0 + as<i32t>(lr);
            const u8* src = r < kl.npad ? sh.rec[r] : nullptr;
            const i32t sz = src != nullptr ? 16 : 0;
            const size_t loff = as<size_t>(l) * 16U;
            asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
                         :
                         : "r"(d_smu(&raw[st][lr][loff])),
                           "l"(src != nullptr ? src + loff : c.swa_ring), "r"(sz)
                         : "memory");
            if (l == 0U)
                asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
                             :
                             : "r"(d_smu(&raw[st][lr][head_width])),
                               "l"(src != nullptr ? src + head_width : c.swa_ring), "r"(sz)
                             : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    cp(0, 0U);
    u32 st = 0U;
    for (i32t r0 = 0; r0 < kl.npad; r0 += kDraftRaw, st ^= 1U) {
        if (r0 + kDraftRaw < kl.npad) {
            cp(r0 + kDraftRaw, st ^ 1U);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        draft_unpack_tile(sh, raw, {r0, st, kl.npad});
        __syncthreads();
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
struct DraftSoftCtx {
    i32t q0;
    i32t m_cnt;
    i32t h0;
    i32t len;
    i32t npad;
    u32 lb;
};
__device__ float draft_soft(DraftSmem& sh, const float* sink, DraftAttnSpec sp, DraftSoftCtx ctx) {
    const u32 ut = threadIdx.x;
    const auto t = as<i32t>(ut);
    const i32t n32 = (ctx.npad + 31) / 32;
    const float sc2 = sp.scale * kLog2E;
    const float sv =
        t < ctx.m_cnt ? sink[ctx.h0 + ((ctx.q0 + t) % sp.h_tile)] * kLog2E : -CUDART_INF_F;
    float mx = sv;
    for (i32t b = 0; b < n32; ++b) {
        u32 tmp[32];
        cuda::ptx::tcgen05_ld_32x32b(tmp, ctx.lb + (as<u32>(b) * 32U));
        cuda::ptx::tcgen05_wait_ld();
        for (i32t j = 0; j < 32 && (b * 32) + j < ctx.len; ++j)
            mx = fmaxf(mx, __uint_as_float(tmp[j]) * sc2);
    }
    float mass = mx == -CUDART_INF_F ? 0.0F : exp2f(sv - mx);
    for (i32t b = 0; b < n32; ++b) {
        u32 tmp[32];
        cuda::ptx::tcgen05_ld_32x32b(tmp, ctx.lb + (as<u32>(b) * 32U));
        cuda::ptx::tcgen05_wait_ld();
        for (i32t c = 0; c < 4 && ((b * 4) + c) * 8 < ctx.npad; ++c) {
            const u32 cg = as<u32>((b * 4) + c);
            u32 pk[4];
#pragma unroll
            for (i32t j = 0; j < 4; ++j) {
                const i32t k0 = (as<i32t>(cg) * 8) + (j * 2);
                const i32t i0 = (c * 8) + (j * 2);
                const float p0 = k0 < ctx.len && mx != -CUDART_INF_F
                                     ? exp2f(fmaf(__uint_as_float(tmp[i0]), sc2, -mx))
                                     : 0.0F;
                const float p1 = k0 + 1 < ctx.len && mx != -CUDART_INF_F
                                     ? exp2f(fmaf(__uint_as_float(tmp[i0 + 1]), sc2, -mx))
                                     : 0.0F;
                const auto bf = __floats2bfloat162_rn(p0, p1);
                mass += p0 + p1;
                pk[j] = *rc<const u32*>(&bf);
            }
            *rc<uint4*>(&sh.p[cg / 8U][ut][as<size_t>((cg & 7U) ^ (ut & 7U)) * 8U]) = {
                pk[0],
                pk[1],
                pk[2],
                pk[3],
            };
        }
    }
    return mass > 0.0F ? __fdividef(1.0F, mass) : 0.0F;
}
struct DraftPassCtx {
    i32t g0;
    i32t q0;
    i32t m_cnt;
    i32t h0;
    i32t len;
    i32t npad;
};
struct DraftTmemRow {
    i64t qoff;
    u32 lb;
    i32t t;
    i32t m_cnt;
};
__device__ void draft_load_q_tmem(const bf16* query, DraftTmemRow r) {
    if (r.t >= kDraftM)
        return;
    for (i32t c = 0; c < 8; ++c) {
        u32 v[32]{};
        if (r.t < r.m_cnt) {
#pragma unroll
            for (i32t j = 0; j < 4; ++j) {
                const i32t base = j * 8;
                const i64t off = r.qoff + (as<i64t>(c) * 64) + (as<i64t>(j) * 16);
                asm volatile("ld.global.nc.L2::256B.v4.u64 {%0,%1,%2,%3},[%4];"
                             : "=l"(*rc<u64*>(&v[base])), "=l"(*rc<u64*>(&v[base + 2])),
                               "=l"(*rc<u64*>(&v[base + 4])), "=l"(*rc<u64*>(&v[base + 6]))
                             : "l"(query + off));
            }
        }
        cuda::ptx::tcgen05_st_32x32b(r.lb + 256U + (as<u32>(c) * 32U), v);
    }
    cuda::ptx::tcgen05_wait_st();
}
__device__ void draft_store_o_tmem(bf16* output, DraftTmemRow r, float norm) {
    if (r.t >= kDraftM)
        return;
    for (i32t c = 0; c < 16; ++c) {
        u32 v[32];
        cuda::ptx::tcgen05_ld_32x32b(v, r.lb + (as<u32>(c) * 32U));
        cuda::ptx::tcgen05_wait_ld();
        if (r.t < r.m_cnt) {
#pragma unroll
            for (i32t h2 = 0; h2 < 2; ++h2) {
                u64 pk[4];
#pragma unroll
                for (i32t j = 0; j < 4; ++j) {
                    const i32t b = (h2 * 16) + (j * 4);
                    const auto p0 = __floats2bfloat162_rn(__uint_as_float(v[b]) * norm,
                                                          __uint_as_float(v[b + 1]) * norm);
                    const auto p1 = __floats2bfloat162_rn(__uint_as_float(v[b + 2]) * norm,
                                                          __uint_as_float(v[b + 3]) * norm);
                    pk[j] = u64{*rc<const u32*>(&p0)} | (u64{*rc<const u32*>(&p1)} << 32U);
                }
                const i64t off = r.qoff + (as<i64t>(c) * 32) + (as<i64t>(h2) * 16);
                asm volatile("st.global.L1::no_allocate.L2::evict_first.v4.u64 [%0],{%1,%2,%3,%4};"
                             :
                             : "l"(output + off), "l"(pk[0]), "l"(pk[1]), "l"(pk[2]), "l"(pk[3]));
            }
        }
    }
}
__device__ void draft_fast_pass(DraftSmem& sh, const bf16* query, const float* sink, bf16* output,
                                DraftAttnSpec sp, DraftPassCtx ctx, u32& ph) {
    const i32t t = as<i32t>(threadIdx.x);
    const i32t idx = ctx.q0 + min(t, ctx.m_cnt - 1);
    const u32 lb = sh.tmem + ((as<u32>(t) / 32U) << 21U);
    const i64t qoff =
        ((as<i64t>(ctx.g0 + (idx / sp.h_tile)) * sp.heads) + ctx.h0 + (idx % sp.h_tile)) * kD;
    draft_load_q_tmem(query, {qoff, lb, t, ctx.m_cnt});
    if (d_sync_tmem(); t == 0) {
        const u32 id = d_idesc(as<u32>(ctx.npad), 0U);
        for (u32 d = 0; d < head_width / 64; ++d)
            for (u32 ks = 0; ks < 4; ++ks)
                d_mma<true>({
                    sh.tmem,
                    sh.tmem + 256U + (((d * 4U) + ks) * 8U),
                    d_sdesc<16U, 1024U>(d_smu(sh.kv[d]) + (ks * 32U)),
                    id,
                    as<u32>(d != 0 || ks != 0),
                });
        d_commit(&sh.bar);
    }
    d_wait(&sh.bar, ph);
    const float norm =
        t < kDraftM ? draft_soft(sh, sink, sp, {ctx.q0, ctx.m_cnt, ctx.h0, ctx.len, ctx.npad, lb})
                    : 0.0F;
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (d_sync_tmem(); t == 0) {
        const u32 id = d_idesc(256U, 1U);
        for (i32t ks = 0; ks < ctx.npad / 16; ++ks) {
            const u64 da = d_sdesc<16U, 1024U>(d_smu(sh.p[ks / 4]) + ((ks % 4) * 32U));
            const u32 ac = as<u32>(ks != 0);
            const u32 ko = as<u32>(ks) * 2048U;
            d_mma<false>({sh.tmem, da, d_sdesc<18432U, 1024U>(d_smu(sh.kv[0]) + ko), id, ac});
            d_mma<false>(
                {sh.tmem + 256U, da, d_sdesc<18432U, 1024U>(d_smu(sh.kv[4]) + ko), id, ac});
        }
        d_commit(&sh.bar);
    }
    d_wait(&sh.bar, ph);
    draft_store_o_tmem(output, {qoff, lb, t, ctx.m_cnt}, norm);
    d_sync_tmem();
}
struct DraftFbRange {
    i32t g0;
    i32t tot_q;
    i32t h0;
    i32t len;
};
__device__ void draft_long_fb(DraftSmem& sh, const bf16* query, const float* sink, CacheView c,
                              QuerySpan span, bf16* output, DraftAttnSpec sp, DraftFbRange rng) {
    const i32t t = as<i32t>(threadIdx.x);
    const i64t t2 = as<i64t>(t) * 2;
    for (i32t q = 0; q < rng.tot_q; ++q) {
        const i32t row = rng.g0 + (q / sp.h_tile);
        const i32t hd = rng.h0 + (q % sp.h_tile);
        const i64t off = ((as<i64t>(row) * sp.heads) + hd) * head_width;
        float a0 = 0.0F;
        float a1 = 0.0F;
        float mx = sink[hd];
        float mass = 1.0F;
#pragma unroll 1
        for (i32t k = 0; k < rng.len; ++k) {
            const u8* rec = window_rec(c, span, span.swa_first + k);
            const float sc = __uint_as_float(as<u32>(rec[head_width + (t / 16)]) << 23U);
            __nv_fp8_e4m3 e0{};
            __nv_fp8_e4m3 e1{};
            e0.__x = rec[t2];
            e1.__x = rec[t2 + 1];
            const float v0 = __bfloat162float(__float2bfloat16(as<float>(e0) * sc));
            const float v1 = __bfloat162float(__float2bfloat16(as<float>(e1) * sc));
            const float d = shfl_red<false, 32>((__bfloat162float(query[off + t2]) * v0) +
                                                (__bfloat162float(query[off + t2 + 1]) * v1));
            if (t % 32 == 0)
                sh.ws[t / 32] = d;
            __syncthreads();
            float s = 0.0F;
            for (const float wv : sh.ws)
                s += wv;
            s *= sp.scale;
            const float nm = fmaxf(mx, s);
            const float ret = expf(mx - nm);
            const float p = expf(s - nm);
            a0 = fmaf(a0, ret, p * v0);
            a1 = fmaf(a1, ret, p * v1);
            mass = fmaf(mass, ret, p);
            mx = nm;
            __syncthreads();
        }
        const float inv = mass > 0.0F ? __fdividef(1.0F, mass) : 0.0F;
        output[off + t2] = __float2bfloat16(a0 * inv);
        output[off + t2 + 1] = __float2bfloat16(a1 * inv);
    }
}
__global__ __launch_bounds__(kDraftT,
                             1) void draft_window_kernel(const bf16* query, const float* sink,
                                                         const QuerySpan* spans, CacheView cache,
                                                         bf16* output, DraftAttnSpec spec) {
    extern __shared__ char smem_raw[];
    auto& sh = *rc<DraftSmem*>(smem_raw);
    const i32t t = as<i32t>(threadIdx.x);
    if (t < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],512;\n"
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :
                     : "r"(d_smu(&sh.tmem))
                     : "memory");
    if (t == 0)
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(d_smu(&sh.bar)) : "memory");
    __syncthreads();
    u32 ph = 0U;
    const i32t r0 = as<i32t>(blockIdx.x) * spec.rows_cta;
    const i32t r1 = min(spec.n, r0 + spec.rows_cta);
    const i32t h0 = as<i32t>(blockIdx.y) * spec.h_tile;
    auto eq = [](const QuerySpan& a, const QuerySpan& b) {
        return a.swa_ring_base == b.swa_ring_base && a.swa_chunk_base == b.swa_chunk_base &&
               a.swa_ring_rows == b.swa_ring_rows && a.swa_first == b.swa_first &&
               a.swa_end == b.swa_end && a.swa_chunk_first == b.swa_chunk_first;
    };
    for (i32t g0 = r0; g0 < r1;) {
        const QuerySpan sp = spans[g0];
        i32t g1 = g0 + 1;
        while (g1 < r1 && eq(spans[g1], sp))
            ++g1;
        const i32t len = max(0, sp.swa_end - sp.swa_first);
        const i32t tot_q = (g1 - g0) * spec.h_tile;
        if (len == 0) {
            for (i32t i = t; i < tot_q * kGroups; i += kDraftT)
                rc<uint4*>(output + (((as<i64t>(g0 + (i / kGroups / spec.h_tile)) * spec.heads) +
                                      h0 + ((i / kGroups) % spec.h_tile)) *
                                     kD))[i % kGroups] = {};
        } else if (len <= kDraftMaxKv) {
            const i32t npad = ((len + 15) / 16) * 16;
            draft_load_kv(sh, cache, sp, {len, npad});
            for (i32t q0 = 0; q0 < tot_q; q0 += kDraftM)
                draft_fast_pass(sh, query, sink, output, spec,
                                {g0, q0, min(kDraftM, tot_q - q0), h0, len, npad}, ph);
        } else {
            draft_long_fb(sh, query, sink, cache, sp, output, spec, {g0, tot_q, h0, len});
        }
        g0 = g1;
    }
    __syncthreads();
    if (t < 32)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,512;"
                     :
                     : "r"(sh.tmem)
                     : "memory");
}
}
cudaError_t sparse_attention(const void* q, const float* sk, const QuerySpan* sp, CacheView c,
                             const int32_t* sel, void* out, int32_t n, int32_t h, int32_t k,
                             float sc, cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || (h != kHeads && h != 32 && h != kTile) || k != 0 || sel != nullptr ||
        !(sc > 0.0F) || q == nullptr || sk == nullptr || sp == nullptr || out == nullptr ||
        c.swa_ring == nullptr || c.swa_chunk == nullptr)
        return cudaErrorInvalidValue;
    static std::atomic<u64> ready{0};
    int dev = 0;
    if (const auto e = cudaGetDevice(&dev); e != cudaSuccess)
        return e;
    if (const u64 bit = dev >= 0 && dev < 64 ? (u64{1} << as<unsigned>(dev)) : 0;
        bit == 0 || (ready.load(std::memory_order_acquire) & bit) == 0) {
        if (const auto e = cudaFuncSetAttribute(draft_window_kernel,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                sizeof(DraftSmem));
            e != cudaSuccess)
            return e;
        ready.fetch_or(bit, std::memory_order_release);
    }
    i32t rc_n = 1;
    if (n % 5 == 0)
        rc_n = 5;
    else if (n % 6 == 0)
        rc_n = 6;
    i32t ht = kTile;
    while (ht < h && ((n + rc_n - 1) / rc_n) * (h / ht) > 148)
        ht *= 2;
    if (rc_n == 6 && ((n + 2) / 3) * (h / ht) <= 148)
        rc_n = 3;
    draft_window_kernel<<<dim3((n + rc_n - 1) / rc_n, h / ht), kDraftT, sizeof(DraftSmem), s>>>(
        static_cast<const bf16*>(q), sk, sp, c, static_cast<bf16*>(out), {n, h, rc_n, ht, sc});
    return cudaGetLastError();
}
}
