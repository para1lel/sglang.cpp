#include "sglang/text/gqa/tmem_ops.cuh"
#include <climits>
namespace sglang::gqa_prefill::tmem {
namespace {
using u16 = std::uint16_t;
using u64 = std::uint64_t;
using sz = std::size_t;
constexpr int SW = tmem_swizzle, FK = flash_keys, FQ = flash_queries, OH = ordered_heads;
struct TmemGain {
    Word bits;
};
template <bool Scaled> __device__ __forceinline__ Word tmem_fp8_pair(Word pk, TmemGain sc) {
    Word r = 0;
    if constexpr (Scaled)
        asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;"
            : "=r"(r)
            : "h"(static_cast<unsigned short>(pk)), "h"(static_cast<unsigned short>(sc.bits)));
    else
        asm("{ .reg .b32 p;\ncvt.rn.bf16x2.e4m3x2 p, %1;\nmul.rn.bf16x2 %0, p, %2; }"
            : "=r"(r)
            : "h"(static_cast<short>(pk)), "r"(sc.bits));
    return r;
}
__device__ __forceinline__ Word tmem_fp8_nan(Word p) {
    return ((p & 0x7f7f7f7fU) + 0x01010101U) & 0x80808080U;
}
template <bool Scaled>
__device__ __forceinline__ void tmem_decode_vector(u16* dst, uint4 pay, int sc, bool& bad) {
    if (sc < 15 || sc > 148 ||
        (tmem_fp8_nan(pay.x) | tmem_fp8_nan(pay.y) | tmem_fp8_nan(pay.z) | tmem_fp8_nan(pay.w))) {
        flash_store_vector<false>(dst, pay, sc, bad);
        return;
    }
    const TmemGain g{static_cast<Word>(sc) * (Scaled ? 0x0101U : 0x00800080U)};
    auto* out = reinterpret_cast<uint4*>(dst);
    out[0] = make_uint4(tmem_fp8_pair<Scaled>(pay.x, g), tmem_fp8_pair<Scaled>(pay.x >> 16, g),
                        tmem_fp8_pair<Scaled>(pay.y, g), tmem_fp8_pair<Scaled>(pay.y >> 16, g));
    out[1] = make_uint4(tmem_fp8_pair<Scaled>(pay.z, g), tmem_fp8_pair<Scaled>(pay.z >> 16, g),
                        tmem_fp8_pair<Scaled>(pay.w, g), tmem_fp8_pair<Scaled>(pay.w >> 16, g));
}
template <int Cols, bool MnMajor = false, bool Paired = false, int M = FQ>
__device__ __forceinline__ void tmem_mma(Word dst, u64 lhs, u64 rhs, bool acc) {
    constexpr Word inst = (Word{M * (Paired ? 2 : 1) / 16} << 24) | (Word{Cols / 8} << 17) |
                          (Word{MnMajor} << 16) | (1U << 4) | (1U << 7) | (1U << 10);
    if constexpr (Paired)
        asm volatile("{ .reg .pred a;\nsetp.ne.u32 a, %4, 0;\ntcgen05.mma.cta_group::2.kind::f16 "
                     "[%0], %1, %2, %3, {%5,%5,%5,%5,%5,%5,%5,%5}, a; }" ::"r"(dst),
                     "l"(lhs), "l"(rhs), "r"(inst), "r"(static_cast<int>(acc)), "r"(0)
                     : "memory");
    else
        asm volatile("{ .reg .pred a;\nsetp.ne.u32 a, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 "
                     "[%0], %1, %2, %3, {%5,%5,%5,%5}, a; }" ::"r"(dst),
                     "l"(lhs), "l"(rhs), "r"(inst), "r"(static_cast<int>(acc)), "r"(0)
                     : "memory");
}
__device__ __forceinline__ Word tmem_pack(float2 v) {
    Word pk = 0;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(pk) : "f"(v.x), "f"(v.y));
    return pk;
}
__device__ __forceinline__ void tmem_store_prob(Word dst, const Word (&b)[16]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
                 "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};\n"
                 "tcgen05.wait::st.sync.aligned;" ::"r"(dst),
                 "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]), "r"(b[6]),
                 "r"(b[7]), "r"(b[8]), "r"(b[9]), "r"(b[10]), "r"(b[11]), "r"(b[12]), "r"(b[13]),
                 "r"(b[14]), "r"(b[15])
                 : "memory");
}
template <bool Ord>
__device__ __forceinline__ uint4 tmem_prob_bits(const float* sc, float mx, float (&mass)[4]) {
    float p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = __expf(sc[i] - mx);
        mass[Ord ? i / 2 : i % 4] += p[i];
    }
    return make_uint4(tmem_pack({p[0], p[1]}), tmem_pack({p[2], p[3]}), tmem_pack({p[4], p[5]}),
                      tmem_pack({p[6], p[7]}));
}
template <char Op> __device__ __forceinline__ float2 tmem_pair_math(float2 a, float2 b) {
    float2 r;
    if constexpr (Op == '*')
        asm("{ .reg .b64 x,y,z; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5}; "
            "mul.f32x2 z,x,y; mov.b64 {%0,%1},z; }"
            : "=f"(r.x), "=f"(r.y)
            : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
    else if constexpr (Op == '-')
        asm("{ .reg .b64 x,y,z; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5}; "
            "sub.f32x2 z,x,y; mov.b64 {%0,%1},z; }"
            : "=f"(r.x), "=f"(r.y)
            : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
    else
        asm("{ .reg .b64 x,y,z; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5}; "
            "add.f32x2 z,x,y; mov.b64 {%0,%1},z; }"
            : "=f"(r.x), "=f"(r.y)
            : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
    return r;
}
__device__ __forceinline__ uint4 packed_hist_prob(const float* sc, float mx, float (&mass)[4]) {
    float2 w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto d = tmem_pair_math<'-'>(
            {sc[static_cast<sz>(2) * i], sc[(static_cast<sz>(2) * i) + 1]}, {mx, mx});
        w[i] = {__expf(d.x), __expf(d.y)};
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const sz f = 2 * static_cast<sz>(i);
        auto s = tmem_pair_math<'+'>({mass[f], mass[f + 1]}, {w[f].x, w[f + 1].x});
        s = tmem_pair_math<'+'>(s, {w[f].y, w[f + 1].y});
        mass[f] = s.x;
        mass[f + 1] = s.y;
    }
    return make_uint4(tmem_pack(w[0]), tmem_pack(w[1]), tmem_pack(w[2]), tmem_pack(w[3]));
}
__device__ __forceinline__ float packed_hist_max(float (&sc)[2][32], float prev) {
    float mx[4]{prev, prev, prev, prev};
#pragma unroll
    for (auto& h : sc) {
#pragma unroll
        for (int c = 0; c < 32; c += 2) {
            const auto s = tmem_pair_math<'*'>({h[c], h[c + 1]}, {softmax_scale, softmax_scale});
            h[c] = s.x;
            h[c + 1] = s.y;
            const int ch = c % 4;
            mx[ch] = fmaxf(mx[ch], s.x);
            mx[ch + 1] = fmaxf(mx[ch + 1], s.y);
        }
    }
    return fmaxf(fmaxf(mx[0], mx[1]), fmaxf(mx[2], mx[3]));
}
__device__ __forceinline__ void pair_wait(TmemWait w) {
    asm volatile("{ .reg .pred r;\nPAIR_WAIT: "
                 "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 r, [%0], %1;\n"
                 "@!r bra.uni PAIR_WAIT; }" ::"r"(w.barrier),
                 "r"(w.phase)
                 : "memory");
}
}
__device__ __inline_hint__ Word tmem_smem(const void* p) {
    return static_cast<Word>(__cvta_generic_to_shared(p));
}
__device__ __inline_hint__ int tmem_swizzled(int row, int ch) {
    return static_cast<int>(static_cast<Word>(ch) ^ ((static_cast<Word>(row) & 7) * 8));
}
__device__ __inline_hint__ void tmem_decode(u16* dst, uint4 pay, int sc, bool& bad) {
    tmem_decode_vector<false>(dst, pay, sc, bad);
}
__device__ __inline_hint__ void tmem_decode_scaled(u16* dst, uint4 pay, int sc, bool& bad) {
    tmem_decode_vector<true>(dst, pay, sc, bad);
}
template <bool Key>
__device__ __inline_hint__ void pair_decode_tail(u16* out, const Mxfp8KvCache& c, int pg, int tok,
                                                 int kvh, int ch, bool& bad) {
    const auto* pay = Key ? c.key_payload : c.value_payload;
    const auto* sc = Key ? c.key_scales : c.value_scales;
    tmem_decode(
        out, *reinterpret_cast<const uint4*>(pay + payload_offset(c.kv_heads, pg, tok, kvh) + ch),
        sc[scale_offset(c.kv_heads, {pg, tok, kvh, ch / mxfp8_group_size})], bad);
}
template <int M, int LW, typename Tile>
__device__ __inline_hint__ void tmem_stage_query(Tile& t, Attention req, TmemRows rows) {
    const int th = static_cast<int>(threadIdx.x);
    const int lane = th % 32;
    for (int m = th / 32; m < M; m += LW) {
        const auto off = row_offset(gqa_query_heads(req.cache.kv_heads), rows.row + (m / OH),
                                    rows.head + (m % OH));
        const bool ok = m / OH < rows.count;
        bool bad = false;
#pragma unroll
        for (int ch = lane; ch < channels; ch += 32) {
            const auto b = ok ? __bfloat16_as_ushort(req.queries[off + ch]) : 0;
            const Word mag = static_cast<Word>(b) & 0x7fffU;
            const bool inv = mag > 0x4e80U || (mag && mag < 0x80U);
            t.query[ch / SW][m][tmem_swizzled(m, ch % SW)] = inv ? 0 : b;
            bad |= inv;
        }
        const auto inv = __any_sync(warp_mask, bad);
        if (lane == 0)
            t.bad_query[m] = inv;
    }
}
template <bool MnMajor> __device__ __inline_hint__ u64 tmem_descriptor(const void* p) {
    constexpr u64 base =
        (u64{2} << 61) | (u64{1} << 46) | (u64{64} << 32) | (u64{MnMajor ? 512 : 1} << 16);
    return base | (tmem_smem(p) >> 4);
}
template <bool Paired> __device__ __inline_hint__ void tmem_commit(Word b) {
    if constexpr (Paired)
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster."
                     "multicast::cluster.b64 [%0], %1;" ::"r"(b),
                     "h"(static_cast<unsigned short>(3))
                     : "memory");
    else
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(b)
                     : "memory");
}
__device__ __inline_hint__ void tmem_mma_wait(TmemWait w) {
    tmem_copy_wait(w);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __inline_hint__ void tmem_copy_wait(TmemWait w) {
    asm volatile("{ .reg .pred r;\nCOPY_WAIT: "
                 "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 r, [%0], %1;\n"
                 "@!r bra.uni COPY_WAIT; }\n" ::"r"(w.barrier),
                 "r"(w.phase)
                 : "memory");
}
__device__ __inline_hint__ void pipeline_init(unsigned long long& b, Word arr) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(tmem_smem(&b)), "r"(arr)
                 : "memory");
}
__device__ __inline_hint__ void tmem_load(Word p, float (&v)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,"
                 "%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,"
                 "%31}, [%32];\ntcgen05.wait::ld.sync.aligned;"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]),
                   "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
                   "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]),
                   "=f"(v[18]), "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]),
                   "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]),
                   "=f"(v[30]), "=f"(v[31])
                 : "r"(p)
                 : "memory");
}
__device__ __inline_hint__ void tmem_store(Word p, const float (&v)[32]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,"
                 "%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,"
                 "%31,%32};" ::"r"(p),
                 "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]),
                 "f"(v[7]), "f"(v[8]), "f"(v[9]), "f"(v[10]), "f"(v[11]), "f"(v[12]), "f"(v[13]),
                 "f"(v[14]), "f"(v[15]), "f"(v[16]), "f"(v[17]), "f"(v[18]), "f"(v[19]), "f"(v[20]),
                 "f"(v[21]), "f"(v[22]), "f"(v[23]), "f"(v[24]), "f"(v[25]), "f"(v[26]), "f"(v[27]),
                 "f"(v[28]), "f"(v[29]), "f"(v[30]), "f"(v[31])
                 : "memory");
}
__device__ __inline_hint__ void tmem_alloc(Word* p, int cols) {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(tmem_smem(p)),
        "r"(cols)
        : "memory");
}
__device__ __inline_hint__ void tmem_free(const Word* p, int cols) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(*p), "r"(cols)
                 : "memory");
}
template <bool Hist>
static __device__ __forceinline__ float scale_tmem_scores(int vis, float (&sc)[2][32], float mx) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            auto& s = sc[h][c];
            s = Hist || (h * 32) + c < vis ? s * softmax_scale : -CUDART_INF_F;
            mx = fmaxf(mx, s);
        }
    }
    return mx;
}
template <bool Hist, bool Ord, bool TmemP, typename Prob>
__device__ __inline_hint__ float tmem_probabilities(Prob& pt, TmemScore in, FlashSoftmax& st) {
    float sc[2][32];
    tmem_load(in.row_address + in.score_column, sc[0]);
    tmem_load(in.row_address + in.score_column + 32, sc[1]);
    if (in.member < 0)
        return 1.0F;
    float mx = st.maximum;
    if constexpr (Hist && Ord && TmemP)
        mx = packed_hist_max(sc, mx);
    else
        mx = scale_tmem_scores<Hist>(in.visible, sc, mx);
    const float hist = st.maximum == mx ? 1.0F : __expf(st.maximum - mx);
    float mass[4]{};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        Word pk[16];
#pragma unroll
        for (int v = 0; v < 32; v += 8) {
            const auto b = [&] {
                if constexpr (Hist && Ord && TmemP)
                    return packed_hist_prob(&sc[h][v], mx, mass);
                else
                    return tmem_prob_bits<Ord>(&sc[h][v], mx, mass);
            }();
            if constexpr (TmemP) {
                pk[v / 2] = b.x;
                pk[(v / 2) + 1] = b.y;
                pk[(v / 2) + 2] = b.z;
                pk[(v / 2) + 3] = b.w;
            } else {
                *reinterpret_cast<uint4*>(&pt[in.member][tmem_swizzled(in.member, (h * 32) + v)]) =
                    b;
            }
        }
        if constexpr (TmemP)
            tmem_store_prob(in.row_address + in.probability_column + (16 * h), pk);
    }
    const float tm =
        Ord ? (mass[0] + mass[2]) + (mass[1] + mass[3]) : (mass[0] + mass[1]) + (mass[2] + mass[3]);
    st.mass = fmaf(st.mass, hist, tm);
    st.maximum = mx;
    return hist;
}
template <bool Paired, bool Staged, int M, typename Tile>
__device__ __inline_hint__ void tmem_query_key(Tile& t, TmemKey key) {
    const auto& keys = [&] -> auto& {
        if constexpr (Staged)
            return t.key[key.key_slot < 0 ? (key.score_column - tmem_scores) / FK : key.key_slot];
        else
            return t.key;
    }();
#pragma unroll
    for (int d = 0; d < channels; d += 16)
        tmem_mma<FK, false, Paired, M>(t.tmem + key.score_column,
                                       tmem_descriptor(&t.query[d / SW][0][d % SW]),
                                       tmem_descriptor(&keys[d / SW][0][d % SW]), d != 0);
    tmem_commit<Paired>(key.mma);
}
template <bool Paired, int M, typename Prob, typename Val>
__device__ __inline_hint__ void tmem_probability_value(Word tmem, const Prob& prob, const Val& val,
                                                       Word mma, bool hist) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
    for (int tok = 0; tok < FK; tok += 16)
        tmem_mma<channels, true, Paired, M>(tmem, tmem_descriptor(&prob[0][tok]),
                                            tmem_descriptor<true>(&val[0][tok][0]),
                                            hist || tok != 0);
    tmem_commit<Paired>(mma);
}
template <bool Paired, bool Staged, typename Tile>
__device__ __inline_hint__ void tmem_initialize(Tile& t, int warp, TmemBarriers bar) {
    if (threadIdx.x == 0) {
        t.bad_key = INT_MAX;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                     "mbarrier.init.shared::cta.b64 [%1], 1;\n"
                     "fence.proxy.async.shared::cta;" ::"r"(bar.copy),
                     "r"(bar.mma)
                     : "memory");
        if constexpr (Paired) {
            if constexpr (Staged) {
                pipeline_init(t.value_copy_ready, 1);
                pipeline_init(t.key_ready[1], 2);
            }
            const Word kr = [&] {
                if constexpr (Staged)
                    return tmem_smem(&t.key_ready[0]);
                else
                    return tmem_smem(&t.key_ready);
            }();
            asm volatile(
                "mbarrier.init.shared::cta.b64 [%0], 1;\n"
                "mbarrier.init.shared::cta.b64 [%1], 1;\n"
                "mbarrier.init.shared::cta.b64 [%2], 1;\n"
                "mbarrier.init.shared::cta.b64 [%3], 4;\n"
                "mbarrier.init.shared::cta.b64 [%4], 4;\n"
                "mbarrier.init.shared::cta.b64 [%5], 2;\n"
                "fence.proxy.async.shared::cta;\nfence.mbarrier_init.release.cluster;" ::"r"(
                    tmem_smem(&t.scores_ready[1])),
                "r"(tmem_smem(&t.output_ready[0])), "r"(tmem_smem(&t.output_ready[1])),
                "r"(tmem_smem(&t.operands_ready[0])), "r"(tmem_smem(&t.operands_ready[1])), "r"(kr)
                : "memory");
        }
    }
    if constexpr (Paired) {
        cooperative_groups::cluster_group::sync();
        if (warp == 0)
            asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n"
                         "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::"r"(
                             tmem_smem(&t.tmem)),
                         "r"(tmem_cols)
                         : "memory");
    } else if (warp == 0) {
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
            "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(tmem_smem(&t.tmem)),
            "r"(tmem_cols)
            : "memory");
    }
}
__device__ __inline_hint__ void tmem_correct_output(TmemCorrection c) {
    if (__any_sync(warp_mask, static_cast<int>(c.history != 1.0F)) != 0) {
#pragma unroll 1
        for (int col = 0; col < channels; col += 32) {
            float acc[32];
            tmem_load(c.row_address + col, acc);
#pragma unroll
            for (auto& v : acc)
                v *= c.history;
            tmem_store(c.row_address + col, acc);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
}
template <bool Ord, typename Prob>
__device__ __inline_hint__ float tmem_softmax_chunk(Prob& prob, TmemSoftmaxChunk c,
                                                    FlashSoftmax& st) {
    const TmemScore in{
        c.row_address,
        c.member,
        c.position + (max(0, c.member) / OH) - c.first + 1,
        c.score_column,
    };
    return c.first + FK <= c.position + 1 ? tmem_probabilities<true, Ord>(prob, in, st)
                                          : tmem_probabilities<false, Ord>(prob, in, st);
}
template <bool Packed>
__device__ __inline_hint__ void tmem_store_output(Word row_addr, FlashSoftmax st, Attention req,
                                                  TmemRows rows, int m) {
    const auto out = row_offset(gqa_query_heads(req.cache.kv_heads), rows.row + (max(0, m) / OH),
                                rows.head + (max(0, m) % OH));
    const float inv = __frcp_rn(st.mass);
#pragma unroll 1
    for (int col = 0; col < channels; col += 32) {
        float acc[32];
        tmem_load(row_addr + col, acc);
        if (m >= 0 && m / OH < rows.count) {
            if constexpr (Packed) {
#pragma unroll
                for (int i = 0; i < 32; i += 8)
                    *reinterpret_cast<uint4*>(req.output + out + col + i) =
                        make_uint4(tmem_pack({acc[i] * inv, acc[i + 1] * inv}),
                                   tmem_pack({acc[i + 2] * inv, acc[i + 3] * inv}),
                                   tmem_pack({acc[i + 4] * inv, acc[i + 5] * inv}),
                                   tmem_pack({acc[i + 6] * inv, acc[i + 7] * inv}));
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i)
                    req.output[out + col + i] = __float2bfloat16_rn(acc[i] * inv);
            }
        }
    }
}
__device__ __inline_hint__ void pair_arrive(Word ready) {
    asm volatile("{ .reg .u32 l;\nmapa.shared::cluster.u32 l, %0, 0;\n"
                 "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [l]; }" ::"r"(ready)
                 : "memory");
}
template <typename Tile>
__device__ __inline_hint__ void pair_repair(Tile& t, Attention req, int row, int head) {
    __shared__ OrderedScratch fb;
    using Cl = cooperative_groups::cluster_group;
    const int bad_k =
        min(t.bad_key, *Cl::map_shared_rank(&t.bad_key, 1 - static_cast<int>(Cl::block_rank())));
    Cl::sync();
    const int pos = req.position + row;
    if (!__syncthreads_or(threadIdx.x < FQ && t.bad_query[threadIdx.x]) &&
        bad_k >= pos + flash_rows)
        return;
    for (int off = 0; off < flash_rows; ++off)
        if (pos + off >= bad_k || t.bad_query[off * OH] || t.bad_query[(off * OH) + 1])
            protected_attention(fb, req, row + off, head);
}
template <int Bar, int N, int Lead> __device__ __inline_hint__ void pair_publish(Word ready) {
    asm volatile("fence.proxy.async.shared::cta;\nbar.sync %0, %1;" ::"n"(Bar), "n"(N) : "memory");
    if (threadIdx.x == Lead)
        pair_arrive(ready);
}
template <bool Staged, typename Tile>
__device__ __inline_hint__ void pair_issue_mmas(Tile& t, int end) {
    tmem_query_key<true, Staged>(t, {tmem_smem(&t.scores_ready[0])});
    for (int c = 0; c * FK < end; ++c) {
        const Word idx = static_cast<Word>(c);
        const Word st = idx & 1;
        const Word ph = (idx >> 1) & 1;
        if ((c + 1) * FK < end) {
            if constexpr (Staged)
                pair_wait({tmem_smem(&t.key_ready[1 - st]), ph});
            else
                pair_wait({tmem_smem(&t.key_ready), st});
            tmem_query_key<true, Staged>(
                t, {tmem_smem(&t.scores_ready[1 - st]), tmem_scores + ((1 - st) * FK)});
        }
        pair_wait({tmem_smem(&t.operands_ready[st]), ph});
        tmem_probability_value<true>(t.tmem, t.probability[st], t.value[st],
                                     tmem_smem(&t.output_ready[st]), c != 0);
    }
}
template <typename Tile>
__device__ __inline_hint__ void tmem_repair_ordered(const Tile& t, Attention req, TmemRows rows) {
    __shared__ OrderedScratch fb;
    constexpr int ms = sizeof(t.bad_query) / sizeof(int);
    const int pos = req.position + rows.row;
    if (!__syncthreads_or(threadIdx.x < ms && t.bad_query[threadIdx.x]) &&
        t.bad_key >= pos + rows.count)
        return;
    for (int off = 0; off < rows.count; ++off)
        if (pos + off >= t.bad_key || t.bad_query[off * OH] || t.bad_query[(off * OH) + 1])
            protected_attention(fb, req, rows.row + off, rows.head);
}
using FlashProb = u16[FQ][FK];
using PipeProb = u16[pipeline_members][FK];
using FullVal = u16[channels / SW][FK][SW];
using PairVal = u16[pair_value_channels / SW][FK][SW];
template <typename T> using Ref = T&;
#define SGLANG_SQ(M, W, T)                                                                         \
    template __device__ void tmem_stage_query<M, W>(Ref<T>, Attention, TmemRows)
#define SGLANG_QK(P, S, M, T) template __device__ void tmem_query_key<P, S, M>(Ref<T>, TmemKey)
#define SGLANG_PV(P, M, PR, V)                                                                     \
    template __device__ void tmem_probability_value<P, M>(Word, const PR&, const V&, Word, bool)
#define SGLANG_IN(P, S, T) template __device__ void tmem_initialize<P, S>(Ref<T>, int, TmemBarriers)
#define SGLANG_RP(T) template __device__ void tmem_repair_ordered(const T&, Attention, TmemRows)
SGLANG_SQ(128, 12, TmemFlashTile);
SGLANG_SQ(64, 12, TmemPipelineTile);
SGLANG_SQ(128, 12, PairTile);
SGLANG_SQ(128, 12, StagedPairTile);
SGLANG_SQ(128, 8, StagedPairTile);
SGLANG_SQ(128, 8, StagedSingleTile);
SGLANG_SQ(128, 8, StagedPageTile);
SGLANG_QK(false, false, 128, TmemFlashTile);
SGLANG_QK(false, false, 64, TmemPipelineTile);
SGLANG_QK(true, false, 128, PairTile);
SGLANG_QK(true, true, 128, StagedPairTile);
SGLANG_QK(false, true, 128, StagedSingleTile);
SGLANG_PV(false, FQ, FlashProb, FullVal);
SGLANG_PV(false, pipeline_members, PipeProb, FullVal);
SGLANG_PV(true, FQ, FlashProb, PairVal);
SGLANG_IN(false, false, TmemFlashTile);
SGLANG_IN(false, false, TmemPipelineTile);
SGLANG_IN(true, false, PairTile);
SGLANG_IN(true, true, StagedPairTile);
SGLANG_RP(TmemFlashTile);
SGLANG_RP(TmemPipelineTile);
SGLANG_RP(StagedSingleTile);
SGLANG_RP(StagedPageTile);
#undef SGLANG_SQ
#undef SGLANG_QK
#undef SGLANG_PV
#undef SGLANG_IN
#undef SGLANG_RP
template __device__ float tmem_probabilities<true, true, true>(Word&, TmemScore, FlashSoftmax&);
template __device__ float tmem_probabilities<false, true, true>(Word&, TmemScore, FlashSoftmax&);
template __device__ float tmem_softmax_chunk<true>(FlashProb&, TmemSoftmaxChunk, FlashSoftmax&);
template __device__ float tmem_softmax_chunk<true>(PipeProb&, TmemSoftmaxChunk, FlashSoftmax&);
template __device__ void tmem_store_output<true>(Word, FlashSoftmax, Attention, TmemRows, int);
template __device__ void tmem_store_output<false>(Word, FlashSoftmax, Attention, TmemRows, int);
template __device__ void pair_publish<2, FQ, 0>(Word);
template __device__ void pair_publish<1, tmem_producers, FQ>(Word);
template __device__ void pair_publish<1, staged_producers, FQ>(Word);
template __device__ void pair_publish<3, staged_producers, staged_value_leader>(Word);
template __device__ void pair_issue_mmas<false>(PairTile&, int);
template __device__ void pair_issue_mmas<true>(StagedPairTile&, int);
template __device__ void pair_repair(PairTile&, Attention, int, int);
template __device__ void pair_repair(StagedPairTile&, Attention, int, int);
template __device__ void pair_decode_tail<true>(u16*, const Mxfp8KvCache&, int, int, int, int,
                                                bool&);
template __device__ void pair_decode_tail<false>(u16*, const Mxfp8KvCache&, int, int, int, int,
                                                 bool&);
template __device__ u64 tmem_descriptor<true>(const void*);
template __device__ u64 tmem_descriptor<false>(const void*);
template __device__ void tmem_commit<false>(Word);
}
