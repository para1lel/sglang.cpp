#include "sglang/decoder_cuda.cuh"
#include "sglang/text/mxfp8_gqa_prefill_common.cuh"
#include <climits>
namespace sglang {
namespace {
using namespace gqa_prefill;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using sz = std::size_t;
using pd = std::ptrdiff_t;
using Opt = std::optional<cudaError_t>;
constexpr int FMR = 16, FS = channels + 8, FSF = flash_keys / 8, FVF = flash_keys / 16, MLP = 4096;
constexpr int FK = flash_keys, FR = flash_rows, FC = flash_chunk, OH = ordered_heads;
template <int R> constexpr int fm_threads = R * OH / FMR * 32;
template <int R> constexpr int f_threads = fm_threads<R> < channels ? channels : fm_threads<R>;
template <int R> constexpr bool f_paired = R != FR;
template <int R> struct FlashTile {
    static_assert(R * OH % FMR == 0);
    alignas(16) u16 query[R * OH][FS], key[FK][FS], value[FK][FS];
    int bad_query[R * OH], bad_key;
};
using FlashPayload = PrefillPayload<FK>;
struct FragA {
    Word w[4];
};
struct FragB {
    Word w[2];
};
struct FragPairB {
    FragB first, second;
};
struct Acc {
    float v[4];
};
struct FlashQRange {
    int row, head, active_rows;
};
struct FlashLane {
    int query, lane;
};
struct FlashSRange {
    int col, count;
    bool full;
};
struct FlashHist {
    float top, bottom;
};
struct FlashVis {
    int pos, first, active_rows;
};
struct BatchShape {
    int rows;
    bool partial;
};
__device__ __forceinline__ FragA load_fa(const u16* p) {
    FragA r{};
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3])
                 : "r"(static_cast<Word>(__cvta_generic_to_shared(p)))
                 : "memory");
    return r;
}
template <bool Tr> __device__ __forceinline__ FragB load_fb(const u16* p) {
    FragB r{};
    const auto s = static_cast<Word>(__cvta_generic_to_shared(p));
    if constexpr (Tr)
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(r.w[0]), "=r"(r.w[1])
                     : "r"(s)
                     : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(r.w[0]), "=r"(r.w[1])
                     : "r"(s)
                     : "memory");
    return r;
}
template <bool Tr> __device__ __forceinline__ FragPairB load_fbp(const u16* p) {
    FragPairB r{};
    const auto s = static_cast<Word>(__cvta_generic_to_shared(p));
    if constexpr (Tr)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.first.w[0]), "=r"(r.first.w[1]), "=r"(r.second.w[0]),
                       "=r"(r.second.w[1])
                     : "r"(s)
                     : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.first.w[0]), "=r"(r.first.w[1]), "=r"(r.second.w[0]),
                       "=r"(r.second.w[1])
                     : "r"(s)
                     : "memory");
    return r;
}
__device__ __forceinline__ void f_mma(Acc& sum, FragA lhs, FragB rhs) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum.v[0]), "+f"(sum.v[1]), "+f"(sum.v[2]), "+f"(sum.v[3])
        : "r"(lhs.w[0]), "r"(lhs.w[1]), "r"(lhs.w[2]), "r"(lhs.w[3]), "r"(rhs.w[0]), "r"(rhs.w[1]));
}
__device__ __forceinline__ void f_dec_vec(u16* dst, const u8* src, int sc, bool& bad) {
    const auto pay = *reinterpret_cast<const uint4*>(src);
    if (sc >= 15 && sc <= 148)
        flash_store_vector<true>(dst, pay, sc, bad);
    else
        flash_store_vector<false>(dst, pay, sc, bad);
}
template <int R> __device__ void f_stage_kv(FlashTile<R>& t, const FlashPayload& raw, int first) {
    const int th = static_cast<int>(threadIdx.x);
    const int ch = (th % flash_token_lanes) * flash_vector_elements;
    const int grp = ch / mxfp8_group_size;
    for (int i = th / flash_token_lanes; i < FK; i += f_threads<R> / flash_token_lanes) {
        bool bad = false;
        f_dec_vec(&t.key[i][ch], &raw.key[i][ch], raw.key_scale[i][grp], bad);
        f_dec_vec(&t.value[i][ch], &raw.value[i][ch], raw.value_scale[i][grp], bad);
        const auto inv = __ballot_sync(warp_mask, int{bad});
        if (ch == 0 && ((inv >> (threadIdx.x & 16U)) & 0xffffU) != 0U)
            atomicMin(&t.bad_key, first + i);
    }
}
template <bool Part, int R>
__device__ void f_stage_q(FlashTile<R>& t, Attention req, FlashQRange rng) {
    const auto [row, head, arows] = rng;
    const int th = static_cast<int>(threadIdx.x);
    const int lane = th % 32;
    if (threadIdx.x == 0)
        t.bad_key = INT_MAX;
    for (int m = th / 32; m < R * OH; m += f_threads<R> / 32) {
        const bool act = !Part || m / OH < arows;
        const auto off =
            row_offset(gqa_query_heads(req.cache.kv_heads), row + (m / OH), head + (m % OH));
        bool bad = false;
#pragma unroll
        for (int c = lane; c < channels; c += 32) {
            const unsigned bits = act ? __bfloat16_as_ushort(req.queries[off + c]) : 0U;
            const unsigned mag = bits & 0x7fffU;
            const bool inv = mag > 0x4e80U || (mag != 0U && mag < 0x80U);
            t.query[m][c] = inv ? 0 : static_cast<u16>(bits);
            bad |= inv;
        }
        const auto inv = __any_sync(warp_mask, bad);
        if (lane == 0)
            t.bad_query[m] = inv;
    }
}
template <int R>
__device__ __forceinline__ void f_scores(const FlashTile<R>& t, FlashLane fg, Acc (&sc)[FSF]) {
    const auto [q, lane] = fg;
#pragma unroll 4
    for (int d = 0; d < channels; d += 16) {
        const auto qa = load_fa(&t.query[q + (lane % 16)][d + ((lane / 16) * 8)]);
        if constexpr (f_paired<R>) {
            const auto* ks =
                &t.key[(lane % 8) + ((lane / 16) * 8)][d + (static_cast<unsigned>(lane) & 8U)];
#pragma unroll
            for (int g = 0; g < FSF; g += 2) {
                const auto pr = load_fbp<false>(ks + g * 8 * FS);
                f_mma(sc[g], qa, pr.first);
                f_mma(sc[g + 1], qa, pr.second);
            }
        } else {
            const auto* ks = &t.key[lane % 8][d + (static_cast<unsigned>(lane) & 8U)];
#pragma unroll
            for (int g = 0; g < FSF; ++g)
                f_mma(sc[g], qa, load_fb<false>(ks + g * 8 * FS));
        }
    }
}
template <int Half, bool Fast>
__device__ __forceinline__ float f_softmax(FlashSRange rng, Acc (&sc)[FSF], FragA (&pr)[FVF],
                                           FlashSoftmax& st) {
    const auto [col, cnt, full] = rng;
    float mx = st.maximum;
    if (Fast && full) {
#pragma unroll
        for (auto& a : sc) {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                auto& s = a.v[(Half * 2) + it];
                s *= softmax_scale;
                mx = fmaxf(mx, s);
            }
        }
    } else {
#pragma unroll
        for (int g = 0; g < FSF; ++g) {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                auto& s = sc[g].v[(Half * 2) + it];
                s = (g * 8) + col + it < cnt ? s * softmax_scale : -CUDART_INF_F;
                mx = fmaxf(mx, s);
            }
        }
    }
    mx = fmaxf(mx, __shfl_xor_sync(warp_mask, mx, 2, 4));
    mx = fmaxf(mx, __shfl_xor_sync(warp_mask, mx, 1, 4));
    const float h = st.maximum == mx ? 1.0F : __expf(st.maximum - mx);
    float mass = 0.0F;
#pragma unroll
    for (int g = 0; g < FSF; ++g) {
        float pair[2];
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            pair[it] = mx == -CUDART_INF_F ? 0.0F : __expf(sc[g].v[(Half * 2) + it] - mx);
            mass += pair[it];
        }
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;"
            : "=r"(pr[g / 2].w[((g % 2) * 2) + Half])
            : "f"(pair[0]), "f"(pair[1]));
    }
    mass += __shfl_xor_sync(warp_mask, mass, 2, 4);
    mass += __shfl_xor_sync(warp_mask, mass, 1, 4);
    st.mass = fmaf(st.mass, h, mass);
    st.maximum = mx;
    return h;
}
template <int R>
__device__ __forceinline__ void f_values(const FlashTile<R>& t, int lane, FlashHist hist,
                                         const FragA (&pr)[FVF], Acc (&num)[channels / 8]) {
    const auto [top, bot] = hist;
    if (!f_paired<R> || __any_sync(warp_mask, int{top != 1.0F || bot != 1.0F}) != 0) {
#pragma unroll
        for (auto& a : num) {
            a.v[0] *= top;
            a.v[1] *= top;
            a.v[2] *= bot;
            a.v[3] *= bot;
        }
    }
#pragma unroll
    for (int f = 0; f < FVF; ++f) {
        const int key = f * 16;
        if constexpr (f_paired<R>) {
            const auto* vs = &t.value[key + (lane % 16)][(lane / 16) * 8];
#pragma unroll
            for (int col = 0; col < channels; col += 16) {
                const auto p = load_fbp<true>(vs + col);
                f_mma(num[col / 8], pr[f], p.first);
                f_mma(num[(col / 8) + 1], pr[f], p.second);
            }
        } else {
#pragma unroll
            for (int col = 0; col < channels; col += 8)
                f_mma(num[col / 8], pr[f], load_fb<true>(&t.value[key + (lane % 16)][col]));
        }
    }
}
template <bool Part>
__device__ void f_store(Attention req, FlashQRange rng, FlashLane fg, const FlashSoftmax (&st)[2],
                        const Acc (&num)[channels / 8]) {
    const auto [row, head, arows] = rng;
    const auto [q, lane] = fg;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int m = q + (lane / 4) + (h * 8);
        if constexpr (Part)
            if (m / OH >= arows)
                continue;
        const auto out =
            row_offset(gqa_query_heads(req.cache.kv_heads), row + (m / OH), head + (m % OH));
        const float inv = __frcp_rn(st[h].mass);
#pragma unroll
        for (int col = 0; col < channels; col += 8) {
            const int ch = col + ((lane % 4) * 2);
            const auto& s = num[col / 8];
            req.output[out + ch] = __float2bfloat16_rn(s.v[static_cast<pd>(h * 2)] * inv);
            req.output[out + ch + 1] = __float2bfloat16_rn(s.v[(h * 2) + 1] * inv);
        }
    }
}
template <bool Part, int R>
__device__ __forceinline__ void f_step(const FlashTile<R>& t, FlashLane fg, FlashVis vis,
                                       FlashSoftmax (&st)[2], Acc (&num)[channels / 8]) {
    const auto [q, lane] = fg;
    const auto [pos, first, arows] = vis;
    const int mem = q + (lane / 4);
    const int col = (lane % 4) * 2;
    const int v = pos + (mem / OH) - first + 1;
    const int tv = !Part || mem / OH < arows ? v : 0;
    const int bv = !Part || (mem + 8) / OH < arows ? v + (8 / OH) : 0;
    const bool full = first + FK <= pos + (q / OH) + 1 && (!Part || q + FMR <= arows * OH);
    Acc sc[FSF]{};
    f_scores(t, fg, sc);
    FragA pr[FVF];
    constexpr bool fast = f_paired<R>;
    const auto top = f_softmax<0, fast>({col, tv, full}, sc, pr, st[0]);
    const auto bot = f_softmax<1, fast>({col, bv, full}, sc, pr, st[1]);
    f_values(t, lane, {top, bot}, pr, num);
}
template <int R, bool Part>
__device__ __forceinline__ void f_tile(Attention req, int rows, int row, int head, FlashTile<R>& t,
                                       OrderedScratch& fb) {
    auto& raw = *reinterpret_cast<FlashPayload*>(&t + 1);
    const int pos = req.position + row;
    const int th = static_cast<int>(threadIdx.x);
    const FlashLane fg{(th / 32) * FMR, th % 32};
    const int arows = Part ? min(R, rows - row) : R;
    const int last = pos + arows;
    const int kvh = head / ratio;
    const FlashQRange qrng{row, head, arows};
    Acc num[channels / 8]{};
    FlashSoftmax st[2]{{-CUDART_INF_F, 0.0F}, {-CUDART_INF_F, 0.0F}};
    prefetch_payload<FK, f_threads<R>>(raw, req, {0, min(FK, last)}, kvh);
    f_stage_q<Part>(t, req, qrng);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    for (int first = 0; first < last; first += FK) {
        f_stage_kv(t, raw, first);
        __syncthreads();
        const int nxt = first + FK;
        if (nxt < last)
            prefetch_payload<FK, f_threads<R>>(raw, req, {nxt, min(FK, last - nxt)}, kvh);
        if (threadIdx.x < fm_threads<R>)
            f_step<Part>(t, fg, {pos, first, arows}, st, num);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    if (threadIdx.x < fm_threads<R>)
        f_store<Part>(req, qrng, fg, st, num);
    const bool bq = th < R * OH && t.bad_query[th] != 0;
    if (__syncthreads_or(static_cast<int>(bq)) != 0 || t.bad_key < last)
        for (int o = 0; o < arows; ++o)
            if (pos + o >= t.bad_key || t.bad_query[o * OH] != 0 || t.bad_query[(o * OH) + 1] != 0)
                protected_attention(fb, req, row + o, head);
}
template <int R, bool Part>
__launch_bounds__(f_threads<R>, 1)
    __global__ void flash_prefill_attention(Attention req, int rows) {
    alignas(16) extern __shared__ unsigned char shared[];
    __shared__ OrderedScratch fb;
    f_tile<R, Part>(req, rows, blockIdx.x * R, blockIdx.y * OH,
                    *reinterpret_cast<FlashTile<R>*>(shared), fb);
}
template <int R, bool Part>
__launch_bounds__(f_threads<R>, 1)
    __global__ void batched_paged_attention(const __grid_constant__ PagedAttentionBatch b) {
    alignas(16) extern __shared__ unsigned char bsh[];
    __shared__ OrderedScratch fb;
    const int tile = static_cast<int>(blockIdx.x);
    const int idx = b.locate(tile);
    f_tile<R, Part>(b.requests[idx], b.rows[idx], b.row(tile, idx, R), blockIdx.y * OH,
                    *reinterpret_cast<FlashTile<R>*>(bsh), fb);
}
Opt cfg_flash_smem(const void* k, sz bytes, int limit) {
    cudaFuncAttributes a{};
    if (const auto s = cudaFuncGetAttributes(&a, k); s != cudaSuccess)
        return s;
    if (static_cast<sz>(limit) < bytes + a.sharedSizeBytes)
        return std::nullopt;
    return cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(bytes));
}
template <int R, bool Part> Opt launch_paged_b(PagedAttentionBatch& b, int limit, cudaStream_t st) {
    const auto k = batched_paged_attention<R, Part>;
    constexpr auto bytes = sizeof(FlashTile<R>) + sizeof(FlashPayload);
    if (const auto c = cfg_flash_smem(reinterpret_cast<const void*>(k), bytes, limit);
        !c || *c != cudaSuccess)
        return c;
    int tiles = 0;
    for (int i = 0; i < b.count; ++i) {
        tiles += (b.rows[i] + R - 1) / R;
        b.tile_end[i] = tiles;
    }
    k<<<dim3(tiles, gqa_head_pairs(b.requests[0].cache)), f_threads<R>, bytes, st>>>(b);
    return cudaGetLastError();
}
std::optional<BatchShape>
prep_paged_b(PagedAttentionBatch& b, const decoder::PagedPrefillSequence* seqs, int sms, bool rag) {
    const auto& first = seqs[0];
    BatchShape sh{};
    for (int i = 0; i < b.count; ++i) {
        const auto& sq = seqs[i];
        if (default_ragged_prefill(sq.cache, sq.position, sq.rows) != rag || (rag && sq.rows > 384))
            return std::nullopt;
        if (rag)
            continue;
        const int r = sq.position >= MLP
                          ? long_flash_tile_rows(sq.rows, sms / gqa_head_pairs(first.cache))
                          : FR;
        const bool part = r != FR || sq.rows % FR != 0;
        if ((r != FR && r != flash_short_rows) || (i != 0 && (sh.rows != r || sh.partial != part)))
            return std::nullopt;
        sh = {r, part};
        b.requests[i] = {sq.cache, sq.pages.device_pages, sq.position, sq.queries, sq.output};
        b.rows[i] = sq.rows;
    }
    return sh;
}
template <int R, bool Part>
Opt launch_single_f(Attention req, int rows, cudaStream_t st, int limit) {
    const auto k = flash_prefill_attention<R, Part>;
    constexpr auto bytes = sizeof(FlashTile<R>) + sizeof(FlashPayload);
    if (const auto c = cfg_flash_smem(reinterpret_cast<const void*>(k), bytes, limit);
        !c || *c != cudaSuccess)
        return c;
    k<<<dim3((rows + R - 1) / R, gqa_head_pairs(req.cache)), f_threads<R>, bytes, st>>>(req, rows);
    return cudaGetLastError();
}
Opt launch_long_f(Attention req, int rows, cudaStream_t st, int limit) {
    int dev = 0;
    int sms = 0;
    if (const auto s = cudaGetDevice(&dev); s != cudaSuccess)
        return s;
    if (const auto s = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        s != cudaSuccess)
        return s;
    const int tr = long_flash_tile_rows(rows, sms / gqa_head_pairs(req.cache));
    if (tr == flash_short_rows)
        return launch_single_f<flash_short_rows, true>(req, rows, st, limit);
    if (tr == flash_medium_rows)
        return launch_single_f<flash_medium_rows, true>(req, rows, st, limit);
    if (tr == flash_wide_rows)
        return launch_single_f<flash_wide_rows, true>(req, rows, st, limit);
    return std::nullopt;
}
}
namespace gqa_prefill {
Opt launch_flash_prefill(Attention req, int rows, cudaStream_t st) {
    int dev = 0;
    int limit = 0;
    if (const auto s = cudaGetDevice(&dev); s != cudaSuccess)
        return s;
    if (const auto s = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        s != cudaSuccess)
        return s;
    if (rows == FC && req.position >= FC)
        if (const auto w = launch_single_f<flash_wide_rows, true>(req, rows, st, limit))
            return w;
    if (rows < FC && req.position >= MLP)
        if (const auto r = launch_long_f(req, rows, st, limit))
            return r;
    return rows % FR != 0 ? launch_single_f<FR, true>(req, rows, st, limit)
                          : launch_single_f<FR, false>(req, rows, st, limit);
}
}
using namespace gqa_prefill;
Opt decoder::try_batched_paged_prefill(const PagedPrefillSequence* seqs, int n, cudaStream_t st) {
    if ((seqs == nullptr) || n < 2 || n > paged_batch_sequences)
        return std::nullopt;
    int dev = 0;
    int sms = 0;
    if (const auto s = cudaGetDevice(&dev); s != cudaSuccess)
        return s;
    if (const auto s = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        s != cudaSuccess)
        return s;
    PagedAttentionBatch b{};
    b.count = n;
    const auto& first = seqs[0];
    const bool rag = default_ragged_prefill(first.cache, first.position, first.rows);
    bool erag = n <= 3 && sms == 148;
    bool below = false;
    for (int i = 0; i < n; ++i) {
        const auto& sq = seqs[i];
        if (sq.cache.kv_heads != first.cache.kv_heads ||
            !valid_paged_prefill_sequence(sq, min_flash_rows, max_multirow_visible_tokens))
            return std::nullopt;
        erag = erag && sq.rows == 256 && sq.position >= MLP;
        below |= sq.position < default_ragged_min_position;
    }
    if (erag && below)
        if (const auto r = launch_batched_ragged_tmem(seqs, n, st))
            return r;
    const auto sh = prep_paged_b(b, seqs, sms, rag);
    if (!sh)
        return std::nullopt;
    if (rag)
        return launch_batched_ragged_tmem(seqs, n, st);
    int limit = 0;
    if (const auto s = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        s != cudaSuccess)
        return s;
    if (sh->rows == flash_short_rows)
        return launch_paged_b<flash_short_rows, true>(b, limit, st);
    return sh->partial ? launch_paged_b<FR, true>(b, limit, st)
                       : launch_paged_b<FR, false>(b, limit, st);
}
Opt decoder::try_batched_partial_paged_prefill(const PagedPrefillSequence* seqs, int n,
                                               cudaStream_t st) {
    if ((seqs == nullptr) || n != staged_prefill_batch_size)
        return std::nullopt;
    const int rows = seqs[0].rows;
    if (rows != 256 && rows != 512)
        return std::nullopt;
    for (int i = 0; i < n; ++i) {
        const auto& sq = seqs[i];
        if (sq.rows != rows || !default_ragged_prefill(sq.cache, sq.position, sq.rows) ||
            !valid_paged_prefill_sequence(sq, min_flash_rows, max_multirow_visible_tokens))
            return std::nullopt;
    }
    const auto sub = launch_batched_ragged_tmem(seqs, n, st);
    if (!sub)
        return std::nullopt;
    const auto rec = cudaGetLastError();
    return *sub == cudaSuccess ? rec : *sub;
}
}
