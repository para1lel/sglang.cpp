#include "sglang/decoder_cuda.cuh"
#include "sglang/ops/verify_launch.h"
#include "sglang/text/gqa/decode_kernels.cuh"
#include "sglang/text/mxfp8_gqa_prefill_common.cuh"
#include "sglang/text_attention.h"
#include <algorithm>
#include <climits>
#include <cuda_fp8.h>
#include <math_constants.h>
namespace sglang {
namespace {
using namespace gqa_prefill;
using i32 = std::int32_t;
using i64 = std::int64_t;
using u8 = std::uint8_t;
using u64 = std::uint64_t;
using bf16 = __nv_bfloat16;
using sz = std::size_t;
using up = std::uintptr_t;
constexpr int G = mxfp8_group_size, MG = mxfp8_groups, D = mxfp8_head_dim, P = mxfp8_page_size;
constexpr int KT = keys_per_tile, OH = ordered_heads, FC = flash_chunk, WR = 4, PR = 2;
constexpr int SW = channels / G, SS = (P / G) * MG, SL = 8, GPW = G / SL, GP = MG / GPW;
static_assert(GPW == 4 && MG % GPW == 0);
struct TileOffsets {
    sz payload, scale;
};
struct TileTokens {
    int first_visible, end;
};
__global__ void tiled_prefill_attention(Attention r) {
    __shared__ OrderedTile<float> sh;
    ordered_attention(sh, r, {static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y) * OH});
}
__launch_bounds__(channels, 4) __global__ void protected_prefill_attention(Attention r) {
    __shared__ OrderedScratch sh;
    protected_attention(sh, r, static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y) * OH);
}
template <int H, bool Staged>
__device__ void tile_scores(OrderedTile<float, H>& sh, Mxfp8KvCache c, TileOffsets off, int end,
                            WarpLane th, const float4 (&qs)[GP][H], const PrefillPayload<KT>* raw) {
    const auto [warp, lane] = th;
    const auto [pay, sc] = off;
    const int giw = lane / SL;
    for (int tok = warp; tok < end; tok += SW) {
        float dots[H]{};
#pragma unroll
        for (int p = 0; p < GP; ++p) {
            const int grp = (p * GPW) + giw;
            const int ch = (grp * G) + (lane % SL);
            const auto* k =
                Staged ? &raw->key[tok][ch]
                       : c.key_payload + pay + (static_cast<sz>(tok) * c.kv_heads * channels) + ch;
            const auto ex = Staged ? raw->key_scale[tok][grp]
                                   : c.key_scales[sc + (static_cast<sz>(tok) * SS) + grp];
            const float k0 = ordered_decode({k[0], ex});
            const float k1 = ordered_decode({k[SL], ex});
            const float k2 = ordered_decode({k[static_cast<sz>(2) * SL], ex});
            const float k3 = ordered_decode({k[static_cast<sz>(3) * SL], ex});
#pragma unroll
            for (int h = 0; h < H; ++h) {
                const auto q = qs[p][h];
                float v = __fadd_rn(__fmul_rn(q.x, k0), __fmul_rn(q.z, k2)) +
                          __fadd_rn(__fmul_rn(q.y, k1), __fmul_rn(q.w, k3));
#pragma unroll
                for (int d = SL / 2; d > 0; d /= 2)
                    v += __shfl_down_sync(warp_mask, v, d, SL);
                dots[h] += v;
#pragma unroll
                for (int gl = SL; gl < G; gl += SL)
                    dots[h] += __shfl_sync(warp_mask, v, gl);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int h = 0; h < H; ++h)
                sh.scores[h][tok] = dots[h] * softmax_scale;
        }
    }
}
template <int H, bool SkipUnit>
__device__ bool tile_weights(OrderedTile<float, H>& sh, int n, bool& inv, WarpLane th, float& mx) {
    const auto [warp, lane] = th;
    if (warp >= H || n == 0)
        return true;
    const float prior = mx;
    const float s = lane < n ? sh.scores[warp][lane] : -CUDART_INF_F;
    if constexpr (SkipUnit) {
        if (isfinite(prior) && __all_sync(warp_mask, s <= prior)) {
            if (lane < n) {
                inv |= !isfinite(s);
                sh.history_weight[warp][lane] = 1.0F;
                sh.token_weight[warp][lane] = expf(s - prior);
            }
            return true;
        }
    }
    const float pfx = ordered_prefix(fmaxf(prior, s), lane);
    const float prev = __shfl_up_sync(warp_mask, pfx, 1);
    mx = __shfl_sync(warp_mask, pfx, n - 1);
    if (lane < n) {
        inv |= !isfinite(s);
        sh.history_weight[warp][lane] = expf((lane == 0 ? prior : prev) - pfx);
        sh.token_weight[warp][lane] = expf(s - pfx);
    }
    return false;
}
template <bool Staged>
__device__ __forceinline__ float tile_val(Mxfp8KvCache c, TileOffsets off, int tok, int ch, int w,
                                          const PrefillPayload<KT>* raw) {
    return Staged ? ordered_decode({raw->value[tok][ch], raw->value_scale[tok][w]})
                  : ordered_decode({
                        c.value_payload[off.payload +
                                        (static_cast<sz>(tok) * c.kv_heads * channels) + ch],
                        c.value_scales[off.scale + (static_cast<sz>(tok) * SS) + w],
                    });
}
template <int H, bool Staged, bool Unit>
__device__ void tile_values(OrderedTile<float, H>& sh, Mxfp8KvCache c, TileOffsets off,
                            TileTokens ts, int ch, int w, float (&ws)[H],
                            const PrefillPayload<KT>* raw) {
    const auto [fv, end] = ts;
    const int n = max(0, min(KT, fv));
    auto step = [&](int h, int t, float v) {
        ws[h] = fmaf(sh.token_weight[h][t], v, Unit ? ws[h] : sh.history_weight[h][t] * ws[h]);
    };
#pragma unroll 4
    for (int t = 0; t < n; ++t) {
        const float v = tile_val<Staged>(c, off, t, ch, w, raw);
#pragma unroll
        for (int h = 0; h < H; ++h)
            step(h, t, v);
    }
    for (int t = n; t < end; ++t) {
        const float v = tile_val<Staged>(c, off, t, ch, w, raw);
#pragma unroll
        for (int h = OH; h < H; ++h)
            if (t < fv + (h / OH))
                step(h, t, v);
    }
}
template <int H>
__device__ __forceinline__ void load_tqs(Attention r, PrefillQuery f, int lane,
                                         float4 (&q)[GP][H]) {
    const auto [row, head] = f;
    const int qh = gqa_query_heads(r.cache.kv_heads);
#pragma unroll
    for (int m = 0; m < H; ++m) {
        const auto off = row_offset(qh, row + (m / OH), head + (m % OH));
#pragma unroll
        for (int p = 0; p < GP; ++p) {
            const int grp = (p * GPW) + (lane / SL);
            const auto i = off + static_cast<sz>((grp * G) + (lane % SL));
            q[p][m] = {
                __bfloat162float(r.queries[i]),
                __bfloat162float(r.queries[i + SL]),
                __bfloat162float(r.queries[i + (static_cast<sz>(2) * SL)]),
                __bfloat162float(r.queries[i + (static_cast<sz>(3) * SL)]),
            };
        }
    }
}
template <int H>
__device__ void advance_tile_mass(const OrderedTile<float, H>& sh, int w, bool all_u, int vis,
                                  float& mass) {
    for (int i = 0; i < vis; ++i)
        mass = all_u ? mass + sh.token_weight[w][i]
                     : fmaf(sh.history_weight[w][i], mass, sh.token_weight[w][i]);
}
template <int H, bool Staged>
__device__ int tile_attention(OrderedTile<float, H>& sh, Attention r, int row, int head,
                              PrefillPayload<KT>* stages) {
    static_assert(H <= SW);
    constexpr int tr = H / OH;
    const int ch = static_cast<int>(threadIdx.x);
    const int w = ch / G;
    const int lane = ch % G;
    const int kvh = head / ratio;
    const int last = r.position + row;
    const int qh = gqa_query_heads(r.cache.kv_heads);
    const int tot = last + tr;
    float4 q[GP][H];
    float ws[H]{};
    float mass = 0.0F;
    float mx = -CUDART_INF_F;
    bool inv_s = false;
    load_tqs(r, {row, head}, lane, q);
    if constexpr (Staged) {
        prefetch_payload<KT, channels>(stages[0], r, {0, min(KT, tot)}, kvh);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    for (int first = 0; first < tot; first += KT) {
        const int fv = last - first + 1;
        const int end = min(KT, last - first + tr);
        const int vis = max(0, min(KT, fv + (w / OH)));
        const int st = (first / KT) % 2;
        if constexpr (Staged) {
            const int nxt = first + KT;
            if (nxt < tot)
                prefetch_payload<KT, channels>(stages[1 - st], r, {nxt, min(KT, tot - nxt)}, kvh);
        }
        TileOffsets off{};
        if constexpr (!Staged) {
            const int pg = r.pages[first / P];
            const int tok = first % P;
            off = {
                payload_offset(r.cache.kv_heads, pg, tok, kvh),
                scale_offset(r.cache.kv_heads, {pg, tok, kvh}),
            };
        }
        const auto* raw = Staged ? stages + st : nullptr;
        tile_scores<H, Staged>(sh, r.cache, off, end, {w, lane}, q, raw);
        __syncthreads();
        const bool unit = tile_weights<H, Staged>(sh, vis, inv_s, {w, lane}, mx);
        bool all_u = false;
        if constexpr (Staged)
            all_u = __syncthreads_and(unit);
        else
            __syncthreads();
        if (all_u)
            tile_values<H, Staged, true>(sh, r.cache, off, {fv, end}, ch, w, ws, raw);
        else
            tile_values<H, Staged, false>(sh, r.cache, off, {fv, end}, ch, w, ws, raw);
        if (w < H && lane == 0)
            advance_tile_mass(sh, w, all_u, vis, mass);
        if constexpr (Staged)
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    if (w < H && lane == 0)
        sh.denominator[w] = mass;
    auto inv = static_cast<unsigned>(score_recovery_mask<H>({w, lane}, inv_s));
#pragma unroll
    for (int m = 0; m < H; ++m) {
        const auto off = row_offset(qh, row + (m / OH), head + (m % OH));
        const float res = ws[m] / sh.denominator[m];
        r.output[off + ch] = __float2bfloat16_rn(res);
        inv |= static_cast<unsigned>(!isfinite(res)) << static_cast<unsigned>(m);
    }
    return static_cast<int>(inv);
}
template <int R, bool Staged>
__device__ __forceinline__ void run_tile(OrderedTile<float, R * OH>& sh, OrderedScratch& fb,
                                         Attention r, int row, int head,
                                         PrefillPayload<KT>* stages) {
    const int inv = tile_attention<R * OH, Staged>(sh, r, row, head, stages);
    if (__syncthreads_or(inv != 0)) {
        constexpr unsigned msk = (1U << static_cast<unsigned>(OH)) - 1U;
        for (int o = 0; o < R; ++o) {
            const int fail = static_cast<int>(
                (static_cast<unsigned>(inv) >> static_cast<unsigned>(o * OH)) & msk);
            if (__syncthreads_or(fail != 0))
                recover_wide(fb.wide, r, row + o, head, fail);
        }
    }
}
template <int R, int Blks, bool Staged = false, bool PairTail = false>
__launch_bounds__(channels, Blks)
    __global__ void multirow_prefill_attention(Attention r, int rows) {
    __shared__ OrderedTile<float, R * OH> sh;
    __shared__ OrderedScratch fb;
    const int tile = static_cast<int>(blockIdx.x);
    const int full = rows / R;
    const int head = static_cast<int>(blockIdx.y) * OH;
    PrefillPayload<KT>* stages = nullptr;
    if constexpr (Staged) {
        __shared__ PrefillPayload<KT> stg[2];
        stages = stg;
    }
    if (tile < full) {
        run_tile<R, Staged>(sh, fb, r, tile * R, head, stages);
        return;
    }
    int tail = (full * R) + (tile - full);
    if constexpr (PairTail) {
        if (rows % R >= PR) {
            if (tile == full) {
                __shared__ OrderedTile<float, PR * OH> pr;
                run_tile<PR, Staged>(pr, fb, r, tail, head, stages);
                return;
            }
            ++tail;
        }
    }
    protected_attention(fb, r, tail, head);
}
template <int R, int Blks, bool Staged = false, bool PairTail = false>
cudaError_t launch_tiles(Attention r, int rows, cudaStream_t stream) {
    const int tail = rows % R;
    const int ex = PairTail ? (tail / PR) + (tail % PR) : tail;
    multirow_prefill_attention<R, Blks, Staged, PairTail>
        <<<dim3((rows / R) + ex, gqa_head_pairs(r.cache)), channels, 0, stream>>>(r, rows);
    return cudaGetLastError();
}
cudaError_t launch_ordered_prefill(Attention r, int rows, int vis, bool stage, cudaStream_t st) {
    constexpr int ms = 8192;
    if (stage && rows >= 64 && rows < min_flash_rows && r.position >= 4 * P && vis < ms)
        return rows < 128 ? launch_tiles<WR, 2, true, true>(r, rows, st)
                          : launch_tiles<WR, 2, true>(r, rows, st);
    if (stage && rows >= 2 && rows < min_flash_rows && vis >= ms) {
        if (rows >= 32)
            return launch_tiles<WR, 2, true>(r, rows, st);
        if (rows >= 12 && rows % PR == 0)
            return launch_tiles<PR, 3, true>(r, rows, st);
        return launch_tiles<1, 4, true>(r, rows, st);
    }
    if (rows < 64 || vis > max_multirow_visible_tokens) {
        protected_prefill_attention<<<dim3(rows, gqa_head_pairs(r.cache)), channels, 0, st>>>(r);
        return cudaGetLastError();
    }
    return rows >= 128 ? launch_tiles<WR, 2>(r, rows, st) : launch_tiles<PR, 3>(r, rows, st);
}
bool use_ragged_tmem(Mxfp8KvCache c, Mxfp8PageTable p, decoder::GqaPrefillRows rows, const Bf16* qs,
                     Bf16* out) {
    const int vis = rows.position + rows.count;
    if (vis > max_multirow_visible_tokens)
        return rows.count >= 1 && rows.count < FC && vis <= text_attention_max_tokens;
    return default_ragged_prefill(c, rows.position, rows.count) ||
           default_ragged_prefill_tail({c, p, rows.position, rows.count, qs, out},
                                       max_multirow_visible_tokens) ||
           raw_pipeline_before_flash(c, rows.count, vis);
}
std::optional<cudaError_t> try_tmem_chunk(Mxfp8KvCache c, Mxfp8PageTable p, int pos, const Bf16* qs,
                                          Bf16* out, cudaStream_t st,
                                          decoder::PairedPrefillScratch sc) {
    const bool sp = pos % FC == 0 || (pos >= 8192 && pos % P != 0);
    if (sp && pos <= max_multirow_visible_tokens - FC && (sc.keys != nullptr) &&
        (sc.values != nullptr))
        if (const auto s = launch_staged_tmem_prefill(c, p, pos, qs, out, st, sc))
            return s;
    return launch_paired_tmem_prefill(c, p, pos, qs, out, st);
}
}
cudaError_t decoder::tensor_core_multirow_prefill_gqa(Mxfp8KvCache c, Mxfp8PageTable p, int pos,
                                                      int rows, const Bf16* qs, Bf16* out,
                                                      cudaStream_t st, PairedPrefillScratch sc) {
    if (rows == 0)
        return cudaSuccess;
    if (pos < 0 || rows < 0 || pos > INT_MAX - rows)
        return cudaErrorInvalidValue;
    const Attention req{c, p.device_pages, pos, qs, out};
    const int vis = pos + rows;
    if (use_ragged_tmem(c, p, {pos, rows}, qs, out))
        if (const auto s = launch_tmem_prefill(c, p, pos, qs, out, st, rows))
            return *s;
    const bool ap = reinterpret_cast<up>(c.key_payload) % alignof(uint4) == 0 &&
                    reinterpret_cast<up>(c.value_payload) % alignof(uint4) == 0;
    const bool fe = ap && vis <= text_attention_max_tokens;
    if (fe && rows == FC)
        if (const auto s = try_tmem_chunk(c, p, pos, qs, out, st, sc))
            return *s;
    if (fe && rows >= min_flash_rows && rows <= FC)
        if (const auto s = launch_flash_prefill(req, rows, st))
            return *s;
    const bool as = reinterpret_cast<up>(c.key_scales) % alignof(u64) == 0 &&
                    reinterpret_cast<up>(c.value_scales) % alignof(u64) == 0;
    return launch_ordered_prefill(req, rows, vis, fe && as, st);
}
cudaError_t decoder::tensor_core_prefill_gqa(Mxfp8KvCache c, Mxfp8PageTable p, GqaPrefillRows rows,
                                             const Bf16* qs, Bf16* out, cudaStream_t st) {
    tiled_prefill_attention<<<dim3(rows.count, gqa_head_pairs(c)), channels, 0, st>>>(
        {c, p.device_pages, rows.position, qs, out});
    return cudaGetLastError();
}
namespace {
using gqa_device::decode;
using gqa_device::queries_per_kv_head;
using gqa_device::warp_mask;
using gqa_device::warp_sum;
__device__ int scale_exp(float v) {
    float am = fabsf(v);
    for (int d = G / 2; d > 0; d /= 2)
        am = fmaxf(am, __shfl_xor_sync(warp_mask, am, d));
    int e = 0;
    const float f = frexpf(fmaxf(am, 1e-30F), &e);
    return min(254, max(0, e - 9 + static_cast<int>(f > 0.875F) + 127));
}
__device__ u8 encode(float v, int e) {
    return __nv_cvt_float_to_fp8(ldexpf(v, 127 - e), __NV_SATFINITE, __NV_E4M3);
}
template <typename T> __device__ auto deref(T v) {
    if constexpr (std::is_pointer_v<T>)
        return *v;
    else
        return v;
}
__device__ const i32* page_vals(const i32* p) {
    return p;
}
__device__ const i32* page_vals(const Mxfp8PageTable* p) {
    return p->device_pages;
}
struct AppendSource {
    int pos;
    sz row;
    const bf16 *keys, *values;
};
__device__ __forceinline__ void append_head(Mxfp8KvCache c, const i32* pages, AppendSource src) {
    const auto [pos, irow, ks, vs] = src;
    const int tok = pos % P;
    const int pg = pages[pos / P];
    const int head = static_cast<int>(blockIdx.y);
    if (head >= c.kv_heads)
        return;
    const int ch = static_cast<int>(threadIdx.x);
    const auto in = gqa_device::row_offset(irow, c.kv_heads, head) + ch;
    const auto pay = gqa_device::payload_offset(c.kv_heads, pg, tok, head) + ch;
    const float k = __bfloat162float(ks[in]);
    const float v = __bfloat162float(vs[in]);
    const int ke = scale_exp(k);
    const int ve = scale_exp(v);
    c.key_payload[pay] = encode(k, ke);
    c.value_payload[pay] = encode(v, ve);
    if (ch % G == 0) {
        const auto sc = gqa_device::scale_offset(c.kv_heads, {pg, tok, head, ch / G});
        c.key_scales[sc] = static_cast<u8>(ke);
        c.value_scales[sc] = static_cast<u8>(ve);
    }
}
template <typename Pos, typename Cache, typename Pages>
__global__ void append_kernel(Cache cb, Pages pb, Pos fpos, const bf16* ks, const bf16* vs) {
    const int pos = gqa_device::position_value(fpos) + static_cast<int>(blockIdx.x);
    append_head(deref(cb), page_vals(pb), {pos, blockIdx.x, ks, vs});
}
__global__ void tiny_attention_kernel(Mxfp8KvCache c, const i32* pages, int fpos, const bf16* qs,
                                      bf16* out) {
    __shared__ float wdots[MG], hw, tw, denom;
    const int qh = static_cast<int>(blockIdx.y);
    const int kvh = qh / queries_per_kv_head;
    const int ch = static_cast<int>(threadIdx.x);
    const int grp = ch / G;
    const int last = fpos + static_cast<int>(blockIdx.x);
    const auto row = gqa_device::row_offset(blockIdx.x, gqa_query_heads(c.kv_heads), qh) + ch;
    const float q = __bfloat162float(qs[row]);
    float mx = -CUDART_INF_F;
    float wsum = 0.0F;
    float wt = 0.0F;
    for (int pos = 0; pos <= last; ++pos) {
        const int pg = pages[pos / P];
        const int tok = pos % P;
        const auto pay = gqa_device::payload_offset(c.kv_heads, pg, tok, kvh) + ch;
        const auto sc = gqa_device::scale_offset(c.kv_heads, {pg, tok, kvh, grp});
        const float prod = warp_sum(q * decode({c.key_payload[pay], c.key_scales[sc]}));
        if (ch % G == 0)
            wdots[grp] = prod;
        __syncthreads();
        if (ch == 0) {
            float dot = 0.0F;
            for (const float wd : wdots)
                dot += wd;
            const float s = dot * gqa_device::softmax_scale;
            const float nx = fmaxf(mx, s);
            hw = expf(mx - nx);
            tw = expf(s - nx);
            wsum = fmaf(hw, wsum, tw);
            mx = nx;
        }
        const float v = decode({c.value_payload[pay], c.value_scales[sc]});
        __syncthreads();
        wt = fmaf(tw, v, hw * wt);
    }
    if (ch == 0)
        denom = wsum;
    __syncthreads();
    out[row] = __float2bfloat16_rn(wt / denom);
}
template <int Cap>
__global__ void gqa_verify_append_kernel(
    const __grid_constant__ decoder::GqaVerifyRows<decoder::GqaVerifyAppendRow, Cap> b) {
    const auto& r = b.rows[blockIdx.x];
    append_head(r.cache, r.pages.device_pages, {r.position, 0, r.keys, r.values});
}
__global__ void
live_append(const __grid_constant__
                decoder::GqaVerifyRows<decoder::GqaVerifyAppendRow, decoder::sm100_verify_max_rows>
                    b,
            const decoder::PagedDecodeLane* reads) {
    const auto& r = b.rows[blockIdx.x];
    const auto& rd = reads[blockIdx.x];
    append_head(rd.cache, rd.pages.device_pages, {rd.position, 0, r.keys, r.values});
}
template <int Cap>
cudaError_t launch_verify_append(const decoder::GqaVerifyRows<decoder::GqaVerifyAppendRow, Cap>& b,
                                 int n, cudaStream_t st) {
    if (n <= 0 || n > Cap)
        return cudaErrorInvalidValue;
    for (int i = 0; i < n; ++i) {
        const auto& r = b.rows[i];
        if (r.position < 0 || !r.keys || !r.values ||
            r.cache.kv_heads != b.rows[0].cache.kv_heads ||
            !decoder::cache_covers(r.cache, r.pages, i64(r.position) + 1))
            return cudaErrorInvalidValue;
    }
    gqa_verify_append_kernel<Cap><<<dim3(n, b.rows[0].cache.kv_heads), D, 0, st>>>(b);
    return cudaGetLastError();
}
}
cudaError_t mxfp8_kv_append(Mxfp8KvCache c, Mxfp8PageTable p, int fpos, int n, const bf16* ks,
                            const bf16* vs, cudaStream_t st, GqaGeometry geo) {
    if (n == 0)
        return cudaSuccess;
    const auto end = static_cast<i64>(fpos) + n;
    if (fpos < 0 || n < 0 || (ks == nullptr) || (vs == nullptr) || !gqa_geometry_matches(geo, c) ||
        !decoder::cache_covers(c, p, end))
        return cudaErrorInvalidValue;
    append_kernel<int, Mxfp8KvCache, const i32*>
        <<<dim3(n, c.kv_heads), D, 0, st>>>(c, p.device_pages, fpos, ks, vs);
    return cudaGetLastError();
}
cudaError_t mxfp8_gqa_attention(Mxfp8KvCache c, Mxfp8PageTable p, int vtok, int fqp, int qn,
                                const bf16* qs, bf16* out, cudaStream_t st, GqaGeometry geo) {
    if (qn == 0)
        return cudaSuccess;
    const auto end = static_cast<i64>(fqp) + qn;
    if (fqp < 0 || qn < 0 || end > vtok || (qs == nullptr) || (out == nullptr) ||
        !gqa_geometry_matches(geo, c) || !decoder::cache_covers(c, p, vtok))
        return cudaErrorInvalidValue;
    if (end >= 8)
        return decoder::tensor_core_prefill_gqa(c, p, {fqp, qn}, qs, out, st);
    tiny_attention_kernel<<<dim3(qn, gqa_query_heads(c.kv_heads)), D, 0, st>>>(c, p.device_pages,
                                                                               fqp, qs, out);
    return cudaGetLastError();
}
cudaError_t decoder::decode_kv_append(Mxfp8KvCache c, Mxfp8PageTable p, const int* pos,
                                      const bf16* ks, const bf16* vs, cudaStream_t st) {
    if (!gqa_geometry_valid({gqa_query_heads(c.kv_heads), c.kv_heads}))
        return cudaErrorInvalidValue;
    append_kernel<const int*, Mxfp8KvCache, const i32*>
        <<<dim3(1, c.kv_heads), D, 0, st>>>(c, p.device_pages, pos, ks, vs);
    return cudaGetLastError();
}
cudaError_t decoder::decode_kv_append(const Mxfp8KvCache* c, const Mxfp8PageTable* p,
                                      const int* pos, const bf16* ks, const bf16* vs,
                                      cudaStream_t st) {
    if (c == nullptr)
        return cudaErrorInvalidValue;
    append_kernel<const int*, const Mxfp8KvCache*, const Mxfp8PageTable*>
        <<<dim3(1, mxfp8_kv_heads), D, 0, st>>>(c, p, pos, ks, vs);
    return cudaGetLastError();
}
namespace decoder {
cudaError_t
gqa_verify_append(const GqaVerifyRows<GqaVerifyAppendRow, target_split_eager_max_rows>& b, int n,
                  cudaStream_t st) {
    return launch_verify_append<target_split_eager_max_rows>(b, n, st);
}
cudaError_t gqa_verify_append(const GqaVerifyRows<GqaVerifyAppendRow, sm100_verify_max_rows>& b,
                              int n, cudaStream_t st) {
    return launch_verify_append<sm100_verify_max_rows>(b, n, st);
}
cudaError_t
gqa_verify_append_bound(const GqaVerifyRows<GqaVerifyAppendRow, sm100_verify_max_rows>& b,
                        const PagedDecodeLane* reads, int rows, int kvh, cudaStream_t st) {
    live_append<<<dim3(rows, kvh), D, 0, st>>>(b, reads);
    return cudaPeekAtLastError();
}
}
}
