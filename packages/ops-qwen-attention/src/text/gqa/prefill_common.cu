#include "sglang/text/mxfp8_gqa_prefill_common.cuh"
#if defined(__CUDA_ARCH__) || !defined(SGLANG_GQA_DEVICE_ONLY)
namespace sglang::gqa_prefill {
namespace {
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using sz = std::size_t;
using up = std::uintptr_t;
constexpr int P = mxfp8_page_size, G = mxfp8_group_size, MG = mxfp8_groups, OH = ordered_heads;
constexpr int KT = keys_per_tile, O_SSTR = (P / G) * MG;
struct OrdKTile {
    sz pay, sc;
    int cnt;
};
template <int B> __device__ __forceinline__ void f_copy(u8* dst, const u8* src, bool act) {
    const auto a = static_cast<Word>(__cvta_generic_to_shared(dst));
    const int n = act ? B : 0;
    if constexpr (B == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(n)
                     : "memory");
    } else {
        static_assert(B == 8);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(a), "l"(src), "r"(n)
                     : "memory");
    }
}
template <typename R> __device__ R w_sum(R v) {
    for (int d = G / 2; d > 0; d /= 2)
        v += __shfl_down_sync(warp_mask, v, d);
    return v;
}
template <typename R>
__device__ __forceinline__ void ord_scores(OrderedTile<R>& sh, Mxfp8KvCache c, OrdKTile t,
                                           WarpLane th, const float (&q)[OH][MG]) {
    const auto [w, lane] = th;
    const int ps = c.kv_heads * channels;
    for (int i = w; i < t.cnt; i += channels / G) {
        R dot[OH]{};
    #pragma unroll
        for (int g = 0; g < MG; ++g) {
            const R k = ordered_decode({
                c.key_payload[t.pay + (static_cast<sz>(i) * ps) + (static_cast<sz>(g) * G) + lane],
                c.key_scales[t.sc + (static_cast<sz>(i) * O_SSTR) + g],
            });
    #pragma unroll
            for (int h = 0; h < OH; ++h) {
                const R pr = w_sum(q[h][g] * k);
                if (lane == 0)
                    dot[h] += pr;
            }
        }
        if (lane == 0) {
    #pragma unroll
            for (int h = 0; h < OH; ++h)
                sh.scores[h][i] = dot[h] * softmax_scale;
        }
    }
}
template <typename R>
__device__ __forceinline__ void ord_vals(const OrderedTile<R>& sh, Mxfp8KvCache c, OrdKTile t,
                                         int ch, R (&wt)[OH]) {
    const int ps = c.kv_heads * channels;
    const int w = ch / G;
    #pragma unroll 4
    for (int i = 0; i < t.cnt; ++i) {
        const R v = ordered_decode({
            c.value_payload[t.pay + (static_cast<sz>(i) * ps) + ch],
            c.value_scales[t.sc + (static_cast<sz>(i) * O_SSTR) + w],
        });
    #pragma unroll
        for (int h = 0; h < OH; ++h)
            wt[h] = fma(sh.token_weight[h][i], v, sh.history_weight[h][i] * wt[h]);
    }
}
__device__ __forceinline__ unsigned f_dec_half(unsigned b, bool& bad, int sc) {
    const int e = static_cast<int>((b >> 10) & 31U);
    const int s = e + sc - 15;
    const unsigned sg = b & 0x8000U;
    const unsigned fr = (b >> 3) & 127U;
    const bool inv = e == 31 || (e != 0 && (s < 1 || s > 157 || (s == 157 && fr != 0U)));
    bad |= inv;
    return e == 0 || inv ? sg : sg | (static_cast<unsigned>(s) << 7) | fr;
}
template <bool CS> __device__ __forceinline__ Word f_dec_pair(Word pk, bool& bad, int sc) {
    Word h = 0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(static_cast<short>(pk)));
    if constexpr (CS) {
        constexpr Word sg = 0x80008000U;
        const Word m = h & ~sg;
        const Word nz = (m + 0x7fff7fffU) & sg;
        const Word nf = (m + 0x04000400U) & sg;
        bad |= nf != 0;
        return (h & sg) | ((((m & 0x7ff87ff8U) >> 3) + (static_cast<Word>(sc - 15) * 0x00800080U)) &
                           (((nz ^ nf) >> 15) * 0xffffU));
    } else {
        return f_dec_half(h & 0xffffU, bad, sc) | (f_dec_half(h >> 16, bad, sc) << 16);
    }
}
    #ifndef SGLANG_GQA_DEVICE_ONLY
bool scales_aligned(Mxfp8KvCache c) {
    return (reinterpret_cast<up>(c.key_scales) | reinterpret_cast<up>(c.value_scales)) % 8 == 0;
}
    #endif
}
__device__ __inline_hint__ sz row_offset(int qh, int row, int head) {
    return ((static_cast<sz>(row) * qh) + head) * channels;
}
template <int Toks, int Thr>
__device__ __inline_hint__ void prefetch_payload(PrefillPayload<Toks>& raw, Attention req,
                                                 PrefetchRange rng, int kvh) {
    const auto [first, vis] = rng;
    const int th = static_cast<int>(threadIdx.x);
    const int ch = (th % flash_token_lanes) * flash_vector_elements;
    const int pg = req.pages[first / P];
    const auto c = req.cache;
    #pragma unroll
    for (int i = th / flash_token_lanes; i < Toks; i += Thr / flash_token_lanes) {
        const int tok = (first + i) % P;
        const auto p = payload_offset(c.kv_heads, pg, tok, kvh) + ch;
        f_copy<16>(&raw.key[i][ch], c.key_payload + p, i < vis);
        f_copy<16>(&raw.value[i][ch], c.value_payload + p, i < vis);
        if (ch == 0) {
            const auto s = scale_offset(c.kv_heads, {pg, tok, kvh});
            f_copy<8>(raw.key_scale[i], c.key_scales + s, i < vis);
            f_copy<8>(raw.value_scale[i], c.value_scales + s, i < vis);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __inline_hint__ float ordered_decode(gqa_device::Mxfp8Element el) {
    const auto [pay, exp] = el;
    __nv_fp8_e4m3 v{};
    v.__x = pay;
    if (exp == 255)
        return ldexpf(static_cast<float>(v), static_cast<int>(exp) - 127);
    return __fmul_rn(static_cast<float>(v),
                     __uint_as_float(exp == 0 ? 0x00400000U : static_cast<Word>(exp) << 23));
}
template <typename R> __device__ __inline_hint__ R ordered_prefix(R pfx, int lane) {
    #pragma unroll
    for (int o = 1; o < KT; o *= 2) {
        const R e = __shfl_up_sync(warp_mask, pfx, o);
        if (lane >= o)
            pfx = fmax(e, pfx);
    }
    return pfx;
}
template <int H> __device__ __inline_hint__ int score_recovery_mask(WarpLane crd, bool inv) {
    const auto [w, lane] = crd;
    __shared__ unsigned fail[H];
    if (w < H) {
        const auto bit = static_cast<unsigned>(__any_sync(warp_mask, inv));
        if (lane == 0)
            fail[w] = bit << static_cast<unsigned>(w);
    }
    __syncthreads();
    unsigned mask = 0;
    #pragma unroll
    for (int h = 0; h < H; ++h)
        mask |= fail[h];
    return static_cast<int>(mask);
}
template <typename R, bool Rec>
static __device__ void ord_weights(OrderedTile<R>& sh, WarpLane th, int cnt, R& mx, bool& inv_s) {
    const auto [w, lane] = th;
    const R pri = mx;
    const R sc = lane < cnt ? sh.scores[w][lane] : -CUDART_INF_F;
    const R pfx = ordered_prefix(fmax(pri, sc), lane);
    const R prv = __shfl_up_sync(warp_mask, pfx, 1);
    mx = __shfl_sync(warp_mask, pfx, cnt - 1);
    if (lane < cnt) {
        if constexpr (Rec)
            inv_s |= !isfinite(sc);
        sh.history_weight[w][lane] = exp((lane == 0 ? pri : prv) - pfx);
        sh.token_weight[w][lane] = exp(sc - pfx);
    }
}
template <typename R>
static __device__ unsigned ord_store(const OrderedTile<R>& sh, Attention req, sz row, int ch,
                                     const R (&wt)[OH], int inv) {
    unsigned fail = 0U;
    #pragma unroll
    for (int h = 0; h < OH; ++h) {
        const R out = wt[h] / sh.denominator[h];
        const auto s = static_cast<unsigned>(h);
        if constexpr (std::is_same_v<R, float>) {
            req.output[row + (static_cast<sz>(h) * channels) + ch] = __float2bfloat16_rn(out);
            fail |= static_cast<unsigned>(!isfinite(out)) << s;
        } else if ((static_cast<unsigned>(inv) & (1U << s)) != 0U && isfinite(out)) {
            req.output[row + (static_cast<sz>(h) * channels) + ch] = __double2bfloat16(out);
        }
    }
    return fail;
}
template <typename R, bool Rec>
__device__ __inline_hint__ int ordered_attention(OrderedTile<R>& sh, Attention req, PrefillQuery qp,
                                                 int inv) {
    const auto [ri, qh] = qp;
    const int ch = static_cast<int>(threadIdx.x);
    const int w = ch / G;
    const int lane = ch % G;
    const int kvh = qh / ratio;
    const bool act = ch < channels;
    const auto row = row_offset(gqa_query_heads(req.cache.kv_heads), ri, qh);
    const int last = req.position + ri;
    const auto c = req.cache;
    float q[OH][MG];
    if (act) {
    #pragma unroll
        for (int h = 0; h < OH; ++h) {
    #pragma unroll
            for (int g = 0; g < MG; ++g)
                q[h][g] = __bfloat162float(req.queries[row + (static_cast<sz>(h) * channels) +
                                                       (static_cast<sz>(g) * G) + lane]);
        }
    }
    R mx = -CUDART_INF_F;
    R mass = 0;
    R wt[OH]{};
    bool inv_s = false;
    for (int first = 0;; first += KT) {
        const int cnt = min(KT, last - first + 1);
        const int pg = req.pages[first / P];
        const int tok = first % P;
        const OrdKTile tile{
            payload_offset(c.kv_heads, pg, tok, kvh),
            scale_offset(c.kv_heads, {pg, tok, kvh}),
            cnt,
        };
        if (act)
            ord_scores(sh, c, tile, {w, lane}, q);
        __syncthreads();
        if (w < OH)
            ord_weights<R, Rec>(sh, {w, lane}, cnt, mx, inv_s);
        __syncthreads();
        if (act)
            ord_vals(sh, c, tile, ch, wt);
        if (w < OH && lane == 0) {
            for (int i = 0; i < cnt; ++i)
                mass = fma(sh.history_weight[w][i], mass, sh.token_weight[w][i]);
            sh.denominator[w] = mass;
        }
        __syncthreads();
        if (last - first < KT)
            break;
    }
    unsigned fail = act ? ord_store(sh, req, row, ch, wt, inv) : 0U;
    if constexpr (Rec)
        fail |= static_cast<unsigned>(score_recovery_mask<OH>({w, lane}, inv_s));
    return static_cast<int>(fail);
}
__device__ void recover_wide(OrderedTile<double>& sh, Attention req, int row, int head, int inv) {
    ordered_attention(sh, req, {row, head}, inv);
}
__device__ __inline_hint__ void protected_attention(OrderedScratch& sh, Attention req, int row,
                                                    int head) {
    const int inv = ordered_attention<float, true>(sh.ordered, req, {row, head});
    if (__syncthreads_or(static_cast<int>(inv != 0)) != 0)
        recover_wide(sh.wide, req, row, head, inv);
}
__device__ __inline_hint__ int PagedAttentionBatch::locate(int tile) const {
    int f = 0;
    int l = count - 1;
    while (f < l) {
        const int m = (f + l) / 2;
        if (tile < tile_end[m])
            l = m;
        else
            f = m + 1;
    }
    return f;
}
__device__ __inline_hint__ int PagedAttentionBatch::row(int tile, int idx, int trows) const {
    return (tile - (idx != 0 ? tile_end[idx - 1] : 0)) * trows;
}
template <bool CS>
__device__ __inline_hint__ void flash_store_vector(u16* dst, uint4 pay, int sc, bool& bad) {
    auto* o = reinterpret_cast<uint4*>(dst);
    o[0] = make_uint4(f_dec_pair<CS>(pay.x, bad, sc), f_dec_pair<CS>(pay.x >> 16, bad, sc),
                      f_dec_pair<CS>(pay.y, bad, sc), f_dec_pair<CS>(pay.y >> 16, bad, sc));
    o[1] = make_uint4(f_dec_pair<CS>(pay.z, bad, sc), f_dec_pair<CS>(pay.z >> 16, bad, sc),
                      f_dec_pair<CS>(pay.w, bad, sc), f_dec_pair<CS>(pay.w >> 16, bad, sc));
}
template __device__ int ordered_attention<float, false>(OrderedTile<float>&, Attention,
                                                        PrefillQuery, int);
template __device__ float ordered_prefix(float, int);
template __device__ int score_recovery_mask<2>(WarpLane, bool);
template __device__ int score_recovery_mask<4>(WarpLane, bool);
template __device__ int score_recovery_mask<8>(WarpLane, bool);
template __device__ void flash_store_vector<true>(u16*, uint4, int, bool&);
template __device__ void flash_store_vector<false>(u16*, uint4, int, bool&);
template __device__ void prefetch_payload<KT, channels>(PrefillPayload<KT>&, Attention,
                                                        PrefetchRange, int);
template __device__ void prefetch_payload<flash_keys, channels>(PrefillPayload<flash_keys>&,
                                                                Attention, PrefetchRange, int);
template __device__ void prefetch_payload<flash_keys, 352>(PrefillPayload<flash_keys>&, Attention,
                                                           PrefetchRange, int);
    #ifndef SGLANG_GQA_DEVICE_ONLY
bool raw_pipeline_before_flash(Mxfp8KvCache c, int rows, int vis) {
    return rows >= min_flash_rows && rows < 4 * flash_rows && vis >= default_ragged_min_position &&
           scales_aligned(c);
}
bool default_ragged_prefill(Mxfp8KvCache c, int pos, int rows) {
    return rows >= 256 && rows <= 512 && pos >= default_ragged_min_position && scales_aligned(c);
}
int long_flash_tile_rows(int rows, int tph) {
    if (rows <= tph * flash_short_rows)
        return flash_short_rows;
    if (rows <= tph * flash_medium_rows)
        return flash_medium_rows;
    if (rows > tph * flash_rows && rows <= tph * flash_wide_rows)
        return flash_wide_rows;
    return flash_rows;
}
std::optional<cudaError_t> flash_setup_error(cudaError_t s, bool unavail) {
    if (!unavail)
        return s;
    const auto p = cudaGetLastError();
    return (p != cudaSuccess && p != s) ? std::optional(p) : std::nullopt;
}
bool paired_kernel_unavailable(cudaError_t s) {
    return s == cudaErrorInvalidDeviceFunction || s == cudaErrorNoKernelImageForDevice ||
           s == cudaErrorNotSupported;
}
bool valid_paged_prefill_sequence(const decoder::PagedPrefillSequence& sq, int min_r, int max_v) {
    const auto& c = sq.cache;
    if (sq.rows < min_r || sq.rows >= flash_chunk || sq.position < 0 ||
        sq.position > max_v - sq.rows || (sq.pages.device_pages == nullptr) ||
        (sq.queries == nullptr) || (sq.output == nullptr) || (c.key_payload == nullptr) ||
        (c.value_payload == nullptr) || (c.key_scales == nullptr) || (c.value_scales == nullptr) ||
        (reinterpret_cast<up>(c.key_payload) | reinterpret_cast<up>(c.value_payload)) %
                alignof(uint4) !=
            0U ||
        !scales_aligned(c))
        return false;
    const int lp = (sq.position + sq.rows - 1) / P;
    return lp < sq.pages.page_count && lp < c.page_count;
}
bool default_ragged_prefill_tail(const decoder::PagedPrefillSequence& sq, int max_v) {
    constexpr int mr = 3 * flash_rows / 2;
    return sq.rows >= mr && sq.rows <= 2 * flash_rows &&
           valid_paged_prefill_sequence(sq, mr, max_v) && sq.position + sq.rows >= 28672;
}
    #endif
}
#endif
