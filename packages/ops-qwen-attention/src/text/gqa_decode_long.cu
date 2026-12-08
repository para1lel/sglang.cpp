#include "sglang/text/gqa/gqa_decode_long.cuh"
#include "sglang/ops/cuda_status.h"
#include "sglang/ops/sm100_host.h"
#include "sglang/text/gqa/tmem_ops.cuh"
#include <bit>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <type_traits>
namespace sglang::gqa_decode {
namespace {
using namespace gqa_prefill::tmem;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using cu32 = cuuint32_t;
using cu64 = cuuint64_t;
constexpr int M = 32, tcols = 128, k_rows = 16, stripe = 128, st = 2, k_stripes = 2, r_st = 2;
constexpr int G = mxfp8_query_heads / mxfp8_kv_heads, K = split_chunk_tokens, D = mxfp8_head_dim;
constexpr int P = mxfp8_page_size, S = tmem_swizzle, c_warps = 4, k_warp = 4, v_warp = 8;
constexpr int mma_warp = 12, raw_warp = 13, threads = 32 * (raw_warp + 2), score_cols = 2 * M;
constexpr int raw_sw = K / mxfp8_group_size * mxfp8_groups;
constexpr float log2_scale = 1.44269504088896341F / 16.0F;
constexpr unsigned full = 0xffffffffU;
static_assert(sizeof(LongTensorMap) == sizeof(CUtensorMap));
static_assert(alignof(LongTensorMap) == alignof(CUtensorMap));
__device__ __forceinline__ void arrive(u64* b) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(tmem_smem(b))
                 : "memory");
}
__device__ __forceinline__ void wait(u64* b, unsigned p) {
    tmem_copy_wait({tmem_smem(b), p});
}
__device__ __forceinline__ void mma_wait(u64* b, unsigned p) {
    tmem_mma_wait({tmem_smem(b), p});
}
__device__ __forceinline__ bool elect_lane() {
    unsigned e = 0;
    asm("{ .reg .pred l; elect.sync _|l, 0xffffffff; selp.u32 %0, 1, 0, l; }" : "=r"(e));
    return e != 0U;
}
template <int C, bool VM, int R = 128> __host__ __device__ constexpr u32 mma_inst() {
    return (u32{R / 16} << 24) | (u32{C / 8} << 17) | (u32{VM} << 16) | 0x490U;
}
__device__ __forceinline__ void mma(u32 out, u64 lhs, u64 rhs, u32 inst, bool acc) {
    if (elect_lane())
        asm volatile("{ .reg .pred a; setp.ne.u32 a, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, a; }" ::"r"(out),
                     "l"(lhs), "l"(rhs), "r"(inst), "r"(static_cast<u32>(acc))
                     : "memory");
}
__device__ __forceinline__ void commit(u64* b) {
    if (elect_lane())
        tmem_commit(tmem_smem(b));
}
template <int St> __device__ __forceinline__ unsigned epoch_of(int chunk) {
    return static_cast<unsigned>(chunk / St) & 1U;
}
struct alignas(128) RawTile {
    uint4 payload[2][K][D / 16];
    u8 scale[2][mxfp8_group_size][raw_sw];
};
struct BatchMaps {
    LongTensorMaps requests[long_requests];
};
struct alignas(1024) Shared {
    u16 query[D / S][M][S], key[D / S][K][S], value[st][D / S][K][S];
    alignas(128) u16 prob[st][M][K], res[st][M][K];
    alignas(16) float trans[st][K][M];
    RawTile raw[r_st];
    u64 raw_ready[2][r_st], raw_rel[2][r_st], key_ready[k_stripes], key_rel[k_stripes];
    u64 val_ready[st], scores[st], probs[st], score_rd[st], corr[st], outs[st];
    unsigned tensor;
    int pages[1 + (text_attention_max_tokens / max_splits / P)], bad_key, bad_q[M];
    float hist[st][M];
};
static_assert(long_rows * G <= M && score_cols + (st * M) == tcols);
static_assert(sizeof(LongBatch) + sizeof(BatchMaps) + alignof(BatchMaps) <= 32764);
static_assert(sizeof(RawTile) == static_cast<std::size_t>(2) * K * (D + mxfp8_groups));
struct Online {
    float maxv, mass;
    bool bad;
};
struct SoftmaxTile {
    int slot, visible, member, phase;
};
struct SplitWork {
    int begin, chunks, warp, split, kv_head;
};
__device__ void initialize(Shared& sh) {
    if (threadIdx.x == 0) {
        sh.bad_key = text_attention_max_tokens;
        auto init1 = [](u64& b, unsigned n) {
            pipeline_init(reinterpret_cast<unsigned long long&>(b), n);
        };
        for (int op = 0; op < 2; ++op)
            for (int s = 0; s < r_st; ++s) {
                init1(sh.raw_ready[op][s], 1);
                init1(sh.raw_rel[op][s], c_warps);
            }
        for (int p = 0; p < k_stripes; ++p) {
            init1(sh.key_ready[p], c_warps / k_stripes);
            init1(sh.key_rel[p], 1);
        }
        for (int s = 0; s < st; ++s) {
            init1(sh.val_ready[s], c_warps);
            init1(sh.scores[s], 1);
            init1(sh.score_rd[s], 4);
            init1(sh.probs[s], 4);
            init1(sh.corr[s], 4);
            init1(sh.outs[s], 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (threadIdx.x / 32 == mma_warp)
        tmem_alloc(&sh.tensor, tcols);
}
__device__ void load_queries(Shared& sh, const LongRequest& req, int kvh) {
    static_assert(D == 32 * 8);
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int ch = lane * 8;
    for (int m = static_cast<int>(threadIdx.x / 32); m < M; m += threads / 32) {
        uint4 bits{};
        bool bad = false;
        if (m < req.count * G) {
            const auto* q =
                req.rows[m / G].queries + static_cast<std::ptrdiff_t>(((kvh * G) + (m % G)) * D);
            bits = *reinterpret_cast<const uint4*>(q + ch);
            for (const unsigned w : {bits.x, bits.y, bits.z, bits.w}) {
                const unsigned lo = w & 0x7fffU;
                const unsigned hi = (w >> 16) & 0x7fffU;
                bad |= lo >= 0x4e80U || hi >= 0x4e80U || (lo != 0U && lo < 0x0d80U) ||
                       (hi != 0U && hi < 0x0d80U);
            }
        }
        const int bq = __any_sync(full, static_cast<int>(bad));
        if (lane == 0)
            sh.bad_q[m] = bq;
        auto* dst = sh.query[ch / S][m];
        *reinterpret_cast<uint4*>(dst + tmem_swizzled(m, ch % S)) = bits;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ u32 reserved_bytes(u32 p) {
    return ((p & 0x7f7f7f7fU) + 0x01010101U) & 0x80808080U;
}
struct ScalePair {
    unsigned short bits;
};
__device__ __forceinline__ u32 scaled_pair(u32 p, ScalePair sp) {
    u32 r = 0;
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;"
        : "=r"(r)
        : "h"(static_cast<unsigned short>(p)), "h"(sp.bits));
    return r;
}
__device__ __noinline__ bool expand_exceptional(uint4* a, uint4 pl, uint4* b, int sc) {
    alignas(16) uint4 dec[2];
    bool bad = false;
    tmem_decode_scaled(reinterpret_cast<u16*>(dec), pl, sc, bad);
    *a = dec[0];
    *b = dec[1];
    return bad;
}
template <bool Tail>
__device__ __forceinline__ bool expand(u16* dst, int sw, uint4 pl, unsigned sc, bool live) {
    auto* a = reinterpret_cast<uint4*>(dst + sw);
    auto* b = reinterpret_cast<uint4*>(dst + (static_cast<unsigned>(sw) ^ 8U));
    if (Tail && !live) {
        *a = *b = uint4{};
        return false;
    }
    const auto rsv =
        reserved_bytes(pl.x) | reserved_bytes(pl.y) | reserved_bytes(pl.z) | reserved_bytes(pl.w);
    if (sc < 15U || sc > 148U || rsv != 0U)
        return expand_exceptional(a, pl, b, static_cast<int>(sc));
    const ScalePair g{static_cast<unsigned short>(sc * 0x0101U)};
    *a = make_uint4(scaled_pair(pl.x, g), scaled_pair(pl.x >> 16, g), scaled_pair(pl.y, g),
                    scaled_pair(pl.y >> 16, g));
    *b = make_uint4(scaled_pair(pl.z, g), scaled_pair(pl.z >> 16, g), scaled_pair(pl.w, g),
                    scaled_pair(pl.w >> 16, g));
    return false;
}
template <int Op>
__device__ void issue_raw(Shared& sh, const LongTensorMaps& maps, int kvh, int kvhs, int begin,
                          int chunks) {
    constexpr int tpp = P / K;
    for (int t = 0; t < chunks; ++t) {
        const int slot = t % r_st;
        if (t >= r_st)
            wait(&sh.raw_rel[Op][slot], epoch_of<r_st>(t) ^ 1U);
        const int lg = begin + t;
        const int pg = sh.pages[(lg / tpp) - (begin / tpp)];
        const int pt = lg % tpp;
        const auto bar = tmem_smem(&sh.raw_ready[Op][slot]);
        asm volatile(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar),
            "r"(static_cast<unsigned>(sizeof(RawTile) / 2))
            : "memory");
        auto& raw = sh.raw[slot];
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global."
                     "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
                         tmem_smem(raw.payload[Op])),
                     "l"(&maps.payload[Op]), "r"(kvh * D), "r"((pg * P) + (pt * K)), "r"(bar)
                     : "memory");
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global."
                     "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
                         tmem_smem(raw.scale[Op])),
                     "l"(&maps.scale[Op]), "r"(pt * raw_sw), "r"(0), "r"((pg * kvhs) + kvh),
                     "r"(bar)
                     : "memory");
    }
}
template <int Op, bool Tail, typename Dec>
__device__ __forceinline__ void decode_op(Shared& sh, Dec& dec, int slot, int first, int end,
                                          int prod) {
    constexpr int vw = 16;
    constexpr int parts = Op == 0 ? k_stripes : 1;
    constexpr int vecs = D / (parts * vw);
    constexpr int pthreads = c_warps * 32 / parts;
    const int part = prod / pthreads;
    const int loc = prod % pthreads;
    const int vec = (part * vecs) + (loc % vecs);
    const int ch = vec * vw;
    const int grp = ch / S;
    const int col = ch % S;
    const auto& raw = sh.raw[slot];
    int bad_i = text_attention_max_tokens;
    const int r0 =
        static_cast<int>(static_cast<unsigned>(loc / vecs) ^ (static_cast<unsigned>(grp) & 1U));
#pragma unroll 2
    for (int i = r0; i < K; i += pthreads / vecs) {
        const int scol = (i / mxfp8_group_size * mxfp8_groups) + (ch / mxfp8_group_size);
        const auto sc = raw.scale[Op][i % mxfp8_group_size][scol];
        const bool vis = !Tail || first + i < end;
        const bool inv =
            expand<Tail>(dec[grp][i], tmem_swizzled(i, col), raw.payload[Op][i][vec], sc, vis);
        if (inv || (Op == 1 && vis && sc > 129))
            bad_i = min(bad_i, first + i);
    }
    if (__any_sync(full, bad_i < text_attention_max_tokens)) {
        for (int o = 16; o > 0; o /= 2)
            bad_i = min(bad_i, __shfl_xor_sync(full, bad_i, o));
        if (!(prod % 32))
            atomicMin(&sh.bad_key, bad_i);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
}
template <int Op>
__device__ void load_operands(Shared& sh, const LongRequest& req, int begin, int chunks) {
    const int prod = static_cast<int>(threadIdx.x) - ((Op == 0 ? k_warp : v_warp) * 32);
    const int plane = prod / (c_warps * 32 / k_stripes);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % st;
        const int rslot = chunk % r_st;
        const int first = (begin + chunk) * K;
        const int end = req.first + req.count;
        wait(&sh.raw_ready[Op][rslot], epoch_of<r_st>(chunk));
        if constexpr (Op == 0) {
            if (chunk != 0)
                wait(&sh.key_rel[plane], epoch_of<1>(chunk - 1));
        } else if (chunk >= st) {
            wait(&sh.outs[slot], epoch_of<st>(chunk - st));
        }
        auto& dec = [&] -> auto& {
            if constexpr (Op == 0)
                return sh.key;
            else
                return sh.value[slot];
        }();
        if (first + K <= end)
            decode_op<Op, false>(sh, dec, rslot, first, end, prod);
        else
            decode_op<Op, true>(sh, dec, rslot, first, end, prod);
        if (!(prod % 32)) {
            arrive(Op == 0 ? &sh.key_ready[plane] : &sh.val_ready[slot]);
            arrive(&sh.raw_rel[Op][rslot]);
        }
    }
}
__device__ __forceinline__ void issue_scores(Shared& sh, int chunk) {
    const int slot = chunk % st;
    const auto score = sh.tensor + score_cols + (slot * M);
#pragma unroll
    for (int p = 0; p < k_stripes; ++p) {
        mma_wait(&sh.key_ready[p], epoch_of<1>(chunk));
#pragma unroll
        for (int d = p * stripe; d < (p + 1) * stripe; d += 16)
            mma(score, tmem_descriptor(&sh.key[d / S][0][d % S]),
                tmem_descriptor(&sh.query[d / S][0][d % S]), mma_inst<M, false, K>(), d != 0);
        commit(&sh.key_rel[p]);
    }
    commit(&sh.scores[slot]);
}
__device__ void issue_mmas(Shared& sh, int chunks) {
    issue_scores(sh, 0);
    for (int c = 0; c < chunks; ++c) {
        const int slot = c % st;
        const unsigned ep = epoch_of<st>(c);
        if (c + 1 < chunks)
            issue_scores(sh, c + 1);
        wait(&sh.probs[slot], ep);
        wait(&sh.corr[slot], ep);
        mma_wait(&sh.val_ready[slot], ep);
#pragma unroll
        for (int t = 0; t < K; t += 16) {
            const auto pr = tmem_descriptor(&sh.prob[slot][0][t]);
            const auto rs = tmem_descriptor(&sh.res[slot][0][t]);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const auto v = tmem_descriptor<true>(&sh.value[slot][p * stripe / S][t][0]);
                const unsigned out = sh.tensor + (p * M);
                constexpr auto op = mma_inst<M, false, stripe>() | (1U << 15);
                mma(out, v, pr, op, (c != 0) || (t != 0));
                mma(out, v, rs, op, true);
            }
        }
        commit(&sh.outs[slot]);
    }
}
__device__ __forceinline__ unsigned bank_mask(int t) {
    const auto r = static_cast<unsigned>(t);
    return ((r & 3U) << 3U) | (r & 4U);
}
template <bool Tail>
__device__ __forceinline__ void soften_chunk(Shared& sh, SoftmaxTile tile, Online& s) {
    const auto [slot, vis, m, ph] = tile;
    float vals[K / 4];
    float mx = s.maxv;
#pragma unroll
    for (int i = 0; i < K / 4; ++i) {
        const int t = (i * 4) + ph;
        const float v = sh.trans[slot][t][static_cast<unsigned>(m) ^ bank_mask(t)] * log2_scale;
        const bool live = !Tail || t < vis;
        s.bad |= live && !isfinite(v);
        vals[i] = live ? v : -CUDART_INF_F;
        mx = fmaxf(mx, vals[i]);
    }
    mx = fmaxf(mx, __shfl_xor_sync(full, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(full, mx, 16));
    const float delta = s.maxv == mx ? 0.0F : s.maxv - mx;
    const float hist = exp2f(delta);
    s.bad |= isfinite(s.maxv) && delta < -126.0F;
    if (ph == 0)
        sh.hist[slot][m] = hist;
    float sum = 0.0F;
    const float base = isfinite(mx) ? mx : 0.0F;
#pragma unroll
    for (int i = 0; i < K / 4; ++i) {
        const int t = (i * 4) + ph;
        const float rel = vals[i] - base;
        const float w = exp2f(rel);
        s.bad |= (!Tail || t < vis) && rel < -126.0F;
        sum += w;
        const auto hi = __float2bfloat16_rn(w);
        const auto lo = __float2bfloat16_rn(w - __bfloat162float(hi));
        const int col = tmem_swizzled(m, t);
        sh.prob[slot][m][col] = __bfloat16_as_ushort(hi);
        sh.res[slot][m][col] = __bfloat16_as_ushort(lo);
    }
    const float paired = sum + __shfl_xor_sync(full, sum, 16);
    s.mass = fmaf(s.mass, hist, paired + __shfl_xor_sync(full, paired, 8));
    s.maxv = mx;
}
__device__ void correct(int chunk, Shared& sh, unsigned trow) {
    const int slot = chunk % st;
    const int prev = chunk - 1;
    wait(&sh.probs[slot], epoch_of<st>(chunk));
    mma_wait(&sh.outs[prev % st], epoch_of<st>(prev));
    if (__any_sync(full, static_cast<int>(sh.hist[slot][threadIdx.x % 32] != 1.0F)) == 0)
        return;
#pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        float vals[M];
        tmem_load(trow + (p * M), vals);
#pragma unroll
        for (int m = 0; m < M; ++m)
            vals[m] *= sh.hist[slot][m];
        tmem_store(trow + (p * M), vals);
    }
    asm volatile("tcgen05.wait::st.sync.aligned;\ntcgen05.fence::before_thread_sync;" ::: "memory");
}
template <int Splits>
__device__ void store_softmax_partials(const Shared& sh, const LongRequest& req, SplitWork work,
                                       Online stv, unsigned trow) {
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int m = (work.warp * 8) + (lane % 8);
    const int pos = m < req.count * G ? req.first + (m / G) : -1;
    auto bad = static_cast<unsigned>(stv.bad);
    bad |= __shfl_xor_sync(full, bad, 8);
    bad |= __shfl_xor_sync(full, bad, 16);
    if (lane < 8 && pos >= 0) {
        auto& out =
            partials<Splits>(req.rows[m / G].scratch, (work.kv_head * G) + (m % G))[work.split];
        out.mass = stv.mass;
        const unsigned rep =
            (bad != 0U ? 1U : 0U) | (sh.bad_q[m] ? 2U : 0U) | (sh.bad_key <= pos ? 4U : 0U);
        out.maximum = rep != 0U ? __uint_as_float(0x7fc00000U | rep) : stv.maxv;
    }
#pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        float vals[M];
        tmem_load(trow + (p * M), vals);
        const int ch = (p * stripe) + (work.warp * 32) + lane;
#pragma unroll
        for (int q = 0; q < long_rows * G; ++q) {
            if (q >= req.count * G)
                break;
            partials<Splits>(req.rows[q / G].scratch, (work.kv_head * G) + (q % G))[work.split]
                .value[ch] = vals[q];
        }
    }
}
template <int Splits> __device__ void softmax(Shared& sh, const LongRequest& req, SplitWork work) {
    const auto [begin, chunks, warp, split, kvh] = work;
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int m = (warp * 8) + (lane % 8);
    const int pos = m < req.count * G ? req.first + (m / G) : -1;
    const unsigned trow = sh.tensor + (static_cast<unsigned>(warp * 32) << 16U);
    Online stv{-CUDART_INF_F, 0.0F, false};
    for (int c = 0; c < chunks; ++c) {
        const int slot = c % st;
        const unsigned ep = epoch_of<st>(c);
        mma_wait(&sh.scores[slot], ep);
        float row[M];
        tmem_load(trow + score_cols + (slot * M), row);
        if (lane < k_rows) {
            const int t = (warp * k_rows) + lane;
#pragma unroll
            for (int q = 0; q < M; q += 4)
                asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(tmem_smem(
                                 sh.trans[slot][t] + (static_cast<unsigned>(q) ^ bank_mask(t)))),
                             "f"(row[q]), "f"(row[q + 1]), "f"(row[q + 2]), "f"(row[q + 3])
                             : "memory");
        }
        __syncwarp();
        if (lane == 0)
            arrive(&sh.score_rd[slot]);
        wait(&sh.score_rd[slot], ep);
        const int t0 = (begin + c) * K;
        if (t0 + K <= req.first + 1)
            soften_chunk<false>(sh, {slot, K, m, lane / 8}, stv);
        else
            soften_chunk<true>(sh, {slot, pos + 1 - t0, m, lane / 8}, stv);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0)
            arrive(&sh.probs[slot]);
        if (c != 0)
            correct(c, sh, trow);
        __syncwarp();
        if (lane == 0)
            arrive(&sh.corr[slot]);
    }
    const int fin = chunks - 1;
    mma_wait(&sh.outs[fin % st], epoch_of<st>(fin));
    store_softmax_partials<Splits>(sh, req, work, stv, trow);
}
template <int Splits>
__device__ __forceinline__ void decode_long_body(Shared& sh, const LongRequest& req,
                                                 const LongTensorMaps& maps) {
    const int lpos = req.first + req.count - 1;
    const int split = static_cast<int>(blockIdx.x);
    const int splits = Splits == max_splits ? split_count(lpos) : Splits;
    if (split >= splits)
        return;
    const int total = (req.first / K) + 1;
    const int first = split * total / splits;
    const int last = split + 1 == splits ? (lpos / K) + 1 : (split + 1) * total / splits;
    const int fp = first * K / P;
    const int lp = (last - 1) * K / P;
    for (int p = fp + static_cast<int>(threadIdx.x); p <= lp; p += threads)
        sh.pages[p - fp] = req.pages.device_pages[p];
    const int warp = static_cast<int>(threadIdx.x / 32);
    const int kvh = static_cast<int>(blockIdx.y);
    initialize(sh);
    load_queries(sh, req, kvh);
    __syncthreads();
    if (warp < 4) {
        softmax<Splits>(sh, req, {first, last - first, warp, split, kvh});
    } else if (warp == mma_warp) {
        issue_mmas(sh, last - first);
    } else if (warp >= raw_warp && threadIdx.x % 32 == 0) {
        if (warp == raw_warp)
            issue_raw<0>(sh, maps, kvh, req.cache.kv_heads, first, last - first);
        else
            issue_raw<1>(sh, maps, kvh, req.cache.kv_heads, first, last - first);
    } else if (warp < v_warp) {
        load_operands<0>(sh, req, first, last - first);
    } else if (warp < mma_warp) {
        load_operands<1>(sh, req, first, last - first);
    }
    __syncthreads();
    if (warp == mma_warp)
        tmem_free(&sh.tensor, tcols);
}
__device__ __forceinline__ Shared& long_decode_shared() {
    alignas(1024) extern __shared__ unsigned char storage[];
    return *reinterpret_cast<Shared*>(storage);
}
template <int Splits>
__global__ __launch_bounds__(threads, 1) void decode_long(const __grid_constant__ LongBatch batch,
                                                          const __grid_constant__ BatchMaps maps) {
    decode_long_body<Splits>(long_decode_shared(), batch.requests[blockIdx.z],
                             maps.requests[blockIdx.z]);
}
template <int Splits>
__global__
__launch_bounds__(threads, 1) void decode_bound_long(const __grid_constant__ BoundLongBatch batch) {
    const auto& b = *batch.requests[blockIdx.z];
    const int warp = static_cast<int>(threadIdx.x) / 32;
    if ((warp == raw_warp || warp == raw_warp + 1) && threadIdx.x % 32 == 0) {
        const int op = warp - raw_warp;
        asm volatile(
            "fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(&b.maps.payload[op])
            : "memory");
        asm volatile(
            "fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(&b.maps.scale[op])
            : "memory");
    }
    decode_long_body<Splits>(long_decode_shared(), b.request, b.maps);
}
std::optional<cudaError_t> encode_maps(const LongRequest* batch, int reqs, LongTensorMaps* maps) {
    PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
    if (const auto st0 = sm100_host::tma_encoder(enc); !st0 || *st0 != cudaSuccess)
        return st0 ? std::optional{long_decode_status(*st0)} : std::nullopt;
    constexpr auto sw = (static_cast<cu64>(P) / mxfp8_group_size) * mxfp8_groups;
    constexpr cu64 sstr[]{sw, sw * mxfp8_group_size};
    constexpr cu32 pbox[]{D, K};
    constexpr cu32 sbox[]{raw_sw, mxfp8_group_size, 1};
    constexpr cu32 el[]{1, 1, 1};
    const auto enc1 = [&]<std::size_t R>(LongTensorMap& map, void* d, const cu64(&sh)[R],
                                         const cu64(&str)[R - 1], const cu32(&bx)[R]) {
        CUtensorMap nat{};
        const auto res = enc(&nat, CU_TENSOR_MAP_DATA_TYPE_UINT8, R, d, sh, str, bx, el,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (res == CUDA_SUCCESS)
            map = std::bit_cast<LongTensorMap>(nat);
        return res;
    };
    for (int r = 0; r < reqs; ++r) {
        const auto& c = batch[r].cache;
        const auto pgs = static_cast<cu64>(c.page_count);
        const cu64 pw = static_cast<cu64>(c.kv_heads) * D;
        const cu64 pstr[]{pw};
        const cu64 psh[]{pw, pgs * P};
        const cu64 ssh[]{sw, mxfp8_group_size, pgs * c.kv_heads};
        void* pl[]{c.key_payload, c.value_payload};
        void* sc[]{c.key_scales, c.value_scales};
        for (int op = 0; op < 2; ++op) {
            auto res = enc1(maps[r].payload[op], pl[op], psh, pstr, pbox);
            if (res == CUDA_SUCCESS)
                res = enc1(maps[r].scale[op], sc[op], ssh, sstr, sbox);
            if (const auto s = sm100_host::driver_status_or_skip(res); !s || *s != cudaSuccess)
                return s ? std::optional{long_decode_status(*s)} : std::nullopt;
        }
    }
    return cudaSuccess;
}
std::optional<cudaError_t> long_decode_supported() {
    if (const auto p = cudaPeekAtLastError(); p != cudaSuccess)
        return p;
    int dev = 0;
    if (const auto s = long_decode_status(cudaGetDevice(&dev)); s != cudaSuccess)
        return s;
    sm100_host::DeviceInfo info{};
    const auto q = sm100_host::query_device(dev, info);
    if (!q || *q != cudaSuccess)
        return q ? std::optional{long_decode_status(*q)} : std::nullopt;
    return info.max_smem_optin >= static_cast<int>(sizeof(Shared)) ? std::optional{cudaSuccess}
                                                                   : std::nullopt;
}
template <auto Reg, auto Rank, auto Triple, auto Quad, auto Wide, typename Batch, typename... Extra>
cudaError_t submit_long(const Batch& batch, int reqs, int kvhs, LongDecodeShape shape,
                        cudaStream_t stream, const Extra&... extra) {
    auto k = Reg;
    if (shape.splits == long_rank_wide_splits)
        k = Wide;
    else if (shape.splits == long_single_rank_splits)
        k = Rank;
    else if (shape.splits == long_triple_rank_splits)
        k = Triple;
    else if (shape.splits == long_quad_rank_splits)
        k = Quad;
    auto s = long_decode_status(
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Shared)));
    if (s != cudaSuccess)
        return s;
    k<<<dim3(shape.splits, kvhs, reqs), threads, sizeof(Shared), stream>>>(batch, extra...);
    if (s = long_decode_status(cudaGetLastError()); s != cudaSuccess)
        return s;
    if constexpr (std::is_same_v<Batch, LongBatch>)
        return long_decode_status(combine_long_decode(batch, reqs, shape.splits, stream));
    else
        return long_decode_status(combine_long_decode(batch, reqs, kvhs, shape.splits, stream));
}
}
cudaError_t long_decode_status(cudaError_t status) {
    return sm100_host::take_launch_status(status);
}
LongDecodeShape long_decode_shape(const LongBatch& batch, int reqs) {
    bool rw = reqs >= decoder::sm100_wide_draft_lanes;
    bool all_rank = true;
    for (int i = 0; i < reqs; ++i) {
        const auto& r = batch.requests[i];
        if (r.count < 1 || r.count > long_rows)
            return {};
        const bool rank = r.cache.kv_heads == gqa_rank_geometry.kv_heads;
        all_rank &= rank && r.first >= long_min_position;
        rw &= r.count == long_rows && r.first >= long_min_position && r.first < long_rank_wide_end;
    }
    if (rw)
        return {long_rank_wide_splits};
    if (all_rank) {
        if (reqs <= 2)
            return {long_single_rank_splits};
        if (reqs == 3)
            return {long_triple_rank_splits};
        if (reqs == 4)
            return {long_quad_rank_splits};
    }
    return {max_splits};
}
std::optional<cudaError_t> prepare_long_decode_binding(LongGraphBinding& binding) {
    if (const auto s = long_decode_supported(); !s || *s != cudaSuccess)
        return s;
    return encode_maps(&binding.request, 1, &binding.maps);
}
std::optional<cudaError_t> launch_long_decode(LongBatch& batch, int reqs, cudaStream_t stream) {
    if (reqs < 1 || reqs > long_requests)
        return std::nullopt;
    const auto shape = long_decode_shape(batch, reqs);
    if (shape.splits == 0)
        return std::nullopt;
    if (const auto s = long_decode_supported(); !s || *s != cudaSuccess)
        return s;
    BatchMaps maps{};
    const auto enc = encode_maps(batch.requests, reqs, maps.requests);
    if (const auto p = cudaPeekAtLastError(); p != cudaSuccess)
        return p;
    if (!enc || *enc != cudaSuccess)
        return enc;
    return submit_long<decode_long<max_splits>, decode_long<long_single_rank_splits>,
                       decode_long<long_triple_rank_splits>, decode_long<long_quad_rank_splits>,
                       decode_long<long_rank_wide_splits>>(
        batch, reqs, batch.requests[0].cache.kv_heads, shape, stream, maps);
}
std::optional<cudaError_t> launch_long_decode(BoundLongBatch& batch, int reqs, int kv_heads,
                                              LongDecodeShape shape, cudaStream_t stream) {
    if (reqs < 1 || reqs > long_requests || shape.splits == 0)
        return std::nullopt;
    return submit_long<decode_bound_long<max_splits>, decode_bound_long<long_single_rank_splits>,
                       decode_bound_long<long_triple_rank_splits>,
                       decode_bound_long<long_quad_rank_splits>,
                       decode_bound_long<long_rank_wide_splits>>(batch, reqs, kv_heads, shape,
                                                                 stream);
}
}
