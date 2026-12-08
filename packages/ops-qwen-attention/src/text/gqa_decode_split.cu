#include "sglang/ops/sm100_host.h"
#include "sglang/text/gqa/device_geometry.cuh"
#include "sglang/text/gqa_decode_split.cuh"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <math_constants.h>
namespace sglang::gqa_decode {
namespace {
using u8 = std::uint8_t;
using u32 = unsigned;
using sz = std::size_t;
using pd = std::ptrdiff_t;
using Bf16 = __nv_bfloat16;
constexpr int D = mxfp8_head_dim;
constexpr int G = mxfp8_groups;
constexpr int H = mxfp8_query_heads / mxfp8_kv_heads;
constexpr int warps = 4;
constexpr int threads = warps * 32;
constexpr int tile_tok = 16;
constexpr int chunk_tok = split_chunk_tokens;
constexpr int page_chunks = mxfp8_page_size / chunk_tok;
constexpr int stages = 2;
constexpr int k_stride = D + 32;
constexpr int v_stride = D + 16;
constexpr int sc_row = 2 * G;
constexpr int v_tiles = D / 16;
constexpr int tok_copies = D / 16;
constexpr int max_chunks = text_attention_max_tokens / chunk_tok;
constexpr int max_s_chunks = (max_chunks + max_splits - 1) / max_splits;
constexpr int max_s_pages = ((max_s_chunks + page_chunks - 1) / page_chunks) + 1;
constexpr u32 full_mask = 0xffffffffU;
constexpr u32 sc_limit = 0xa0a0a0a0U;
constexpr u32 k_bias = 0x1e1e1e1eU;
constexpr int v_bias = 142;
constexpr int f32_min_exp = -126;
constexpr int e4m3_min_exp = -9;
constexpr int f32_bias = 127;
constexpr float q_min = 0x1p-100F;
constexpr float q_lim = 0x1p30F;
constexpr float sc_scale = 0x1p-34F * 1.44269504088896341F;
constexpr float out_unscale = 0x1p-71F;
static_assert(chunk_tok == warps * tile_tok && H == 6 && max_splits <= 32);
struct Stage {
    alignas(16) u8 keys[chunk_tok * k_stride];
    alignas(16) u8 values[chunk_tok * v_stride];
    alignas(16) u8 key_scales[chunk_tok * G];
    alignas(16) u8 value_scales[chunk_tok * G];
};
struct WarpScales {
    float key[G][tile_tok];
    float value[G][tile_tok];
};
struct Query {
    uint4 words[G][32];
    bool flag[32];
};
template <int N> struct Shared {
    Stage stage[N];
    WarpScales scales[warps];
    int pages[max_s_pages];
    Query query;
};
struct Merge {
    float value[warps][H][D];
    float maximum[warps][H];
    float mass[warps][H];
    int flag[warps][H];
    float weight[warps][H];
};
static_assert(sizeof(Merge) <= sizeof(Stage) && sizeof(Stage) % 16 == 0 &&
              2 * (sizeof(Shared<stages>) + 1024) <= 233472 &&
              3 * (sizeof(Shared<1>) + 1024) <= 233472);
struct Running {
    float out[v_tiles][4];
    float maximum;
    float mass;
    u32 reference[2];
    bool flag;
};
struct WarpLane {
    int warp, lane;
};
struct WarpTileCopy {
    int kv_head, chunk, first_page;
    WarpLane thread;
};
struct QueryLane {
    int kv_head, lane;
};
struct TileRange {
    int first, position;
};
struct MmaLane {
    int warp, row, quad;
};
struct SoftmaxMask {
    float min_delta;
    u32 valid;
};
__device__ __forceinline__ Bf16 prob_residual(float w, Bf16 r) {
    return __float2bfloat16_rn(w - __bfloat162float(r));
}
template <typename Target> __device__ decoder::PagedDecodeLane resolve_input(const Target& in) {
    auto lane = resolve(in);
    if (!decoder::target_split_position(lane.position, in.end))
        lane.position = -1;
    return lane;
}
__device__ __forceinline__ void copy_16(void* dst, bool ok, const void* src) {
    const auto a = static_cast<u32>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src),
                 "r"(ok ? 16 : 0)
                 : "memory");
}
__device__ __forceinline__ void commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int Pending> __device__ __forceinline__ void wait_pending() {
    asm volatile("cp.async.wait_group %0;" ::"n"(Pending) : "memory");
}
__device__ __forceinline__ void mma(float (&s)[4], uint4 l, uint2 r) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
        : "r"(l.x), "r"(l.y), "r"(l.z), "r"(l.w), "r"(r.x), "r"(r.y));
}
__device__ __forceinline__ uint2 expand(u32 b) {
    uint2 e{};
    asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\n"
        "cvt.rn.bf16x2.e4m3x2 %0, l;\ncvt.rn.bf16x2.e4m3x2 %1, h;\n}"
        : "=r"(e.x), "=r"(e.y)
        : "r"(b));
    return e;
}
__device__ __forceinline__ int byte_of(u32 w, int i) {
    return static_cast<int>((w >> static_cast<u32>(8 * i)) & 0xffU);
}
__device__ __forceinline__ float pow2(int biased) {
    return __uint_as_float(static_cast<u32>(biased) << 23);
}
__device__ void issue_warp_tile(const int* pages, Stage& st, const decoder::PagedDecodeLane& lane,
                                WarpTileCopy copy) {
    const auto [kv, chunk, fp, thr] = copy;
    const auto [w, lid] = thr;
    const int half = chunk % page_chunks;
    const auto phys = static_cast<sz>(pages[(chunk / page_chunks) - fp]);
    const int first = chunk * chunk_tok;
    const sz pay = (phys * gqa_payload_bytes_per_page(lane.cache.kv_heads)) +
                   (((static_cast<sz>(half * chunk_tok) * lane.cache.kv_heads) + kv) * D);
#pragma unroll
    for (int s = 0; s < tile_tok * tok_copies / 32; ++s) {
        const int idx = lid + (s * 32);
        const int tok = (w * tile_tok) + (idx / tok_copies);
        const int col = idx % tok_copies * 16;
        const bool ok = first + tok <= lane.position;
        const auto src = pay + static_cast<sz>(tok * lane.cache.kv_heads * D) + col;
        copy_16(st.keys + static_cast<pd>(tok * k_stride) + col, ok, lane.cache.key_payload + src);
        copy_16(st.values + static_cast<pd>(tok * v_stride) + col, ok,
                lane.cache.value_payload + src);
    }
    static_assert(G == 8 && tile_tok == 16);
    const int tok = (w * tile_tok) + (lid % tile_tok);
    const int off = (tok % mxfp8_group_size * sc_row) + (tok / mxfp8_group_size * G);
    const bool is_v = lid >= tile_tok;
    const sz src =
        (((phys * lane.cache.kv_heads) + kv) * mxfp8_page_size * G) +
        static_cast<sz>((tok % mxfp8_group_size * (mxfp8_page_size / mxfp8_group_size) * G) +
                        (half * sc_row) + (tok / mxfp8_group_size * G));
    const auto dst = __cvta_generic_to_shared((is_v ? st.value_scales : st.key_scales) + off);
    const auto* sp = (is_v ? lane.cache.value_scales : lane.cache.key_scales) + src;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(static_cast<u32>(dst)), "l"(sp)
                 : "memory");
}
__device__ void load_query(Query& q, const Bf16* queries, QueryLane thr) {
    const auto [kv, lid] = thr;
    const int row = lid / 4;
    const int quad = lid % 4;
    const bool act = row < H;
    const auto head = (static_cast<pd>(kv) * H) + row;
    const auto* base = queries + (head * D) + (static_cast<pd>(quad) * 8);
    bool bad = false;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const uint4 raw = act ? *reinterpret_cast<const uint4*>(base + static_cast<pd>(g * 32))
                              : make_uint4(0, 0, 0, 0);
        q.words[g][lid] = raw;
        const u32 pairs[] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (const auto bits : pairs) {
            const float lo = fabsf(__uint_as_float(bits << 16));
            const float hi = fabsf(__uint_as_float(bits & 0xffff0000U));
            bad |= !(lo < q_lim) || !(hi < q_lim) || (lo != 0.0F && lo < q_min) ||
                   (hi != 0.0F && hi < q_min);
        }
    }
    q.flag[lid] = act && bad;
}
__device__ int slot_token(int w, int quad, int slot) {
    return (w * tile_tok) + (slot / 2 * 8) + (2 * quad) + (slot % 2);
}
__device__ void raise_reference(Running& run, const u32 (&next)[2]) {
    if (next[0] == run.reference[0] && next[1] == run.reference[1])
        return;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int ch = byte_of(run.reference[g / 4], g % 4) - byte_of(next[g / 4], g % 4);
        run.flag |= ch < -126 && run.maximum != -CUDART_INF_F;
        const float f = pow2(max(127 + ch, 0));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto t = 2 * static_cast<pd>(g);
            run.out[t][i] *= f;
            run.out[t + 1][i] *= f;
        }
    }
    run.reference[0] = next[0];
    run.reference[1] = next[1];
}
__device__ int prepare_scales(const Stage& st, WarpScales& sc, Running& run, TileRange range,
                              WarpLane thr) {
    const auto [first, pos] = range;
    const auto [w, lid] = thr;
    const int loc = lid / 2;
    const int half = lid % 2;
    const int tok = (w * tile_tok) + loc;
    const bool live = first + tok <= pos;
    const int off = (tok % 32 * sc_row) + (tok / 32 * G) + (4 * half);
    const auto k = *reinterpret_cast<const u32*>(st.key_scales + off);
    const auto v = *reinterpret_cast<const u32*>(st.value_scales + off);
    const bool over = live && (__vcmpgtu4(k, sc_limit) | __vcmpgtu4(v, sc_limit)) != 0U;
    run.flag |= __any_sync(full_mask, static_cast<int>(over)) != 0;
    const u32 kb = __vminu4(k, sc_limit) + k_bias;
    const u32 vb = live ? __vminu4(v, sc_limit) : 0U;
    u32 tile = vb;
#pragma unroll
    for (int s = 2; s < 32; s *= 2)
        tile = __vmaxu4(tile, __shfl_xor_sync(full_mask, tile, s));
    const u32 next[2] = {
        __vmaxu4(run.reference[0], __shfl_sync(full_mask, tile, 0)),
        __vmaxu4(run.reference[1], __shfl_sync(full_mask, tile, 1)),
    };
    raise_reference(run, next);
    const u32 ref = (half != 0) ? run.reference[1] : run.reference[0];
    int min_exp = v_bias;
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int exp = byte_of(vb, i) + v_bias - byte_of(ref, i);
        min_exp = min(min_exp, exp);
        sc.key[(4 * half) + i][loc] = pow2(byte_of(kb, i));
        sc.value[(4 * half) + i][loc] = live ? pow2(max(exp, 0)) : 0.0F;
    }
    __syncwarp();
    return __reduce_min_sync(full_mask, live ? min_exp : v_bias);
}
template <bool SharedTail = false>
__device__ void tile_scores(const Stage& st, const WarpScales& sc, const Query& q, MmaLane thr,
                            float (&score)[4], int last = 0) {
    const auto [w, row, quad] = thr;
#pragma unroll
    for (auto& v : score)
        v = 0.0F;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const auto words = q.words[g][(4 * row) + quad];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int tok = (w * tile_tok) + (t * 8) + row;
            const auto bits =
                SharedTail && tok > last
                    ? make_uint2(0, 0)
                    : *reinterpret_cast<const uint2*>(
                          st.keys +
                          static_cast<pd>((tok * k_stride) + (g * mxfp8_group_size) + (quad * 8)));
            float s[4] = {};
            mma(s, {words.x, 0U, words.y, 0U}, expand(bits.x));
            mma(s, {words.z, 0U, words.w, 0U}, expand(bits.y));
            const auto f = *reinterpret_cast<const float2*>(&sc.key[g][(t * 8) + (2 * quad)]);
            const auto e = 2 * static_cast<pd>(t);
            score[e] = fmaf(s[0], f.x, score[e]);
            score[e + 1] = fmaf(s[1], f.y, score[e + 1]);
        }
    }
}
__device__ void transposed_scores(const Stage& st, const WarpScales& sc, const Query& q,
                                  MmaLane thr, float (&score)[4]) {
    const auto [w, row, quad] = thr;
    float tr[4] = {};
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const auto words = q.words[g][(4 * row) + quad];
        const auto* k = st.keys + static_cast<pd>((((w * tile_tok) + row) * k_stride) +
                                                  (g * mxfp8_group_size) + (quad * 8));
        const auto lo = *reinterpret_cast<const uint2*>(k);
        const auto hi = *reinterpret_cast<const uint2*>(k + static_cast<pd>(8 * k_stride));
        const auto lo0 = expand(lo.x);
        const auto lo1 = expand(lo.y);
        const auto hi0 = expand(hi.x);
        const auto hi1 = expand(hi.y);
        float s[4] = {};
        mma(s, {lo0.x, hi0.x, lo0.y, hi0.y}, {words.x, words.y});
        mma(s, {lo1.x, hi1.x, lo1.y, hi1.y}, {words.z, words.w});
        const float fl = sc.key[g][row];
        const float fh = sc.key[g][row + 8];
        tr[0] = fmaf(s[0], fl, tr[0]);
        tr[1] = fmaf(s[1], fl, tr[1]);
        tr[2] = fmaf(s[2], fh, tr[2]);
        tr[3] = fmaf(s[3], fh, tr[3]);
    }
    const int l0 = (8 * quad) + (row / 2);
    const bool odd = (row % 2) != 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const auto j = static_cast<pd>(i) * 2;
        const float e0 = __shfl_sync(full_mask, tr[j], l0);
        const float e1 = __shfl_sync(full_mask, tr[j], l0 + 4);
        const float o0 = __shfl_sync(full_mask, tr[j + 1], l0);
        const float o1 = __shfl_sync(full_mask, tr[j + 1], l0 + 4);
        score[j] = odd ? o0 : e0;
        score[j + 1] = odd ? o1 : e1;
    }
}
__device__ void update(Running& run, const float (&score)[4], SoftmaxMask mask, int quad,
                       float (&weight)[4]) {
    const auto [min_d, valid] = mask;
    float logit[4];
    float tile = -CUDART_INF_F;
#pragma unroll
    for (u32 s = 0; s < 4; ++s) {
        const bool live = ((valid >> s) & 1U) != 0U;
        logit[s] = live ? score[s] * sc_scale : -CUDART_INF_F;
        run.flag |= live && !isfinite(logit[s]);
        tile = fmaxf(tile, logit[s]);
    }
    tile = fmaxf(tile, __shfl_xor_sync(full_mask, tile, 1));
    tile = fmaxf(tile, __shfl_xor_sync(full_mask, tile, 2));
    const float next = fmaxf(run.maximum, tile);
    const float base = next == -CUDART_INF_F ? 0.0F : next;
    const float prior = run.maximum - base;
    const float alpha = exp2f(prior);
    run.flag |= run.maximum != -CUDART_INF_F && prior < -126.0F;
    float sum = 0.0F;
#pragma unroll
    for (u32 s = 0; s < 4; ++s) {
        const float d = logit[s] - base;
        run.flag |= (((valid >> s) & 1U) != 0U) && d < min_d;
        weight[s] = exp2f(d);
        sum += weight[s];
    }
    run.mass = fmaf(run.mass, alpha, sum);
    run.maximum = next;
    if (__all_sync(full_mask, static_cast<int>(alpha == 1.0F)) == 0) {
        const float ev = __shfl_sync(full_mask, alpha, 8 * quad);
        const float od = __shfl_sync(full_mask, alpha, (8 * quad) + 4);
#pragma unroll
        for (auto& o : run.out) {
            o[0] *= ev;
            o[1] *= od;
            o[2] *= ev;
            o[3] *= od;
        }
    }
}
template <bool SharedTail = false, bool Compensated = false>
__device__ void accumulate(const Stage& st, const WarpScales& sc, const float (&wt)[4], MmaLane thr,
                           Running& run, int last = 0) {
    const auto [w, row, quad] = thr;
    const int tok = (w * tile_tok) + (2 * quad);
    const auto* base = st.values + static_cast<pd>((tok * v_stride) + (4 * row));
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const auto lo = *reinterpret_cast<const float2*>(&sc.value[g][static_cast<pd>(2 * quad)]);
        const auto hi = *reinterpret_cast<const float2*>(&sc.value[g][8 + (2 * quad)]);
        const float a = wt[0] * lo.x;
        const float b = wt[1] * lo.y;
        const float c = wt[2] * hi.x;
        const float d = wt[3] * hi.y;
        const auto rab = __floats2bfloat162_rn(a, b);
        const auto rcd = __floats2bfloat162_rn(c, d);
        const auto b0 = *reinterpret_cast<const u32*>(&rab);
        const auto b1 = *reinterpret_cast<const u32*>(&rcd);
        const auto* col = base + static_cast<pd>(g * mxfp8_group_size);
        const auto load_v = [&](int delta) {
            return SharedTail && tok + delta > last
                       ? 0U
                       : *reinterpret_cast<const u32*>(col + static_cast<pd>(delta * v_stride));
        };
        const auto wa = load_v(0);
        const auto wb = load_v(1);
        const auto wc = load_v(8);
        const auto wd = load_v(9);
        const auto ab_l = expand(__byte_perm(wa, wb, 0x5140U));
        const auto ab_h = expand(__byte_perm(wa, wb, 0x7362U));
        const auto cd_l = expand(__byte_perm(wc, wd, 0x5140U));
        const auto cd_h = expand(__byte_perm(wc, wd, 0x7362U));
        const uint4 ll{ab_l.x, ab_l.y, cd_l.x, cd_l.y};
        const uint4 lh{ab_h.x, ab_h.y, cd_h.x, cd_h.y};
        const auto out = 2 * static_cast<pd>(g);
        mma(run.out[out], ll, {b0, b1});
        mma(run.out[out + 1], lh, {b0, b1});
        if constexpr (Compensated) {
            const auto res = [](float x, float y, const __nv_bfloat162& r) {
                const auto p = __halves2bfloat162(prob_residual(x, __low2bfloat16(r)),
                                                  prob_residual(y, __high2bfloat16(r)));
                return *reinterpret_cast<const u32*>(&p);
            };
            const uint2 rv{res(a, b, rab), res(c, d, rcd)};
            mma(run.out[out], ll, rv);
            mma(run.out[out + 1], lh, rv);
        }
    }
}
template <bool SharedTail = false, bool Transposed = false, bool Compensated = false>
__device__ void process_tile(const Stage& st, WarpScales& sc, const Query& q, Running& run,
                             TileRange range, WarpLane thr) {
    const auto [first, pos] = range;
    const auto [w, lid] = thr;
    if (first + (w * tile_tok) > pos)
        return;
    const int row = lid / 4;
    const int quad = lid % 4;
    u32 valid = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s)
        valid |= (first + slot_token(w, quad, s) <= pos ? 1U : 0U) << static_cast<u32>(s);
    const int min_exp = prepare_scales(st, sc, run, range, thr);
    const auto min_d =
        static_cast<float>(max(f32_min_exp, f32_min_exp - e4m3_min_exp - (min_exp - f32_bias)));
    float score[4];
    if constexpr (Transposed)
        transposed_scores(st, sc, q, {w, row, quad}, score);
    else
        tile_scores<SharedTail>(st, sc, q, {w, row, quad}, score, pos - first);
    float wt[4];
    update(run, score, {min_d, valid}, quad, wt);
    accumulate<SharedTail, Compensated>(st, sc, wt, {w, row, quad}, run, pos - first);
}
__device__ void store_warp(Merge& m, const Running& run, int w, int row, int quad) {
    float mass = run.mass;
    mass += __shfl_xor_sync(full_mask, mass, 1);
    mass += __shfl_xor_sync(full_mask, mass, 2);
    u32 flag = run.flag ? 1U : 0U;
    flag |= __shfl_xor_sync(full_mask, flag, 1);
    flag |= __shfl_xor_sync(full_mask, flag, 2);
    if (quad == 0 && row < H) {
        m.maximum[w][row] = run.maximum;
        m.mass[w][row] = mass;
        m.flag[w][row] = static_cast<int>(flag);
    }
    if ((2 * quad) + 1 >= H)
        return;
#pragma unroll
    for (int t = 0; t < v_tiles; ++t) {
        const int g = t / 2;
        const float u = out_unscale * pow2(byte_of(run.reference[g / 4], g % 4) + 56);
        const int ch = (g * mxfp8_group_size) + (4 * row) + (2 * (t % 2));
        const auto ev = 2 * static_cast<pd>(quad);
        m.value[w][ev][ch] = run.out[t][0] * u;
        m.value[w][ev + 1][ch] = run.out[t][1] * u;
        m.value[w][ev][ch + 1] = run.out[t][2] * u;
        m.value[w][ev + 1][ch + 1] = run.out[t][3] * u;
    }
}
template <bool CacheWeights, int Stride = max_splits, typename State>
__device__ __forceinline__ void merge_warps(State& m, void* scratch, int kv, int split, int h,
                                            int ch) {
    float mx = -CUDART_INF_F;
    u32 flag = 0;
#pragma unroll
    for (int w = 0; w < warps; ++w) {
        mx = fmaxf(mx, m.maximum[w][h]);
        flag |= static_cast<u32>(m.flag[w][h]);
    }
    float mass = 0.0F;
    float val = 0.0F;
#pragma unroll
    for (int w = 0; w < warps; ++w) {
        const float p = m.maximum[w][h];
        const float d = p - mx;
        flag |= static_cast<u32>(p != -CUDART_INF_F && d < -126.0F);
        const float wt = p == -CUDART_INF_F ? 0.0F : exp2f(d);
        if constexpr (CacheWeights)
            m.weight[w][h] = wt;
        mass = fmaf(wt, m.mass[w][h], mass);
        if constexpr (!CacheWeights)
            val = fmaf(wt, m.value[w][h][ch], val);
    }
    auto& out = partials<Stride>(scratch, (kv * H) + h)[split];
    if constexpr (!CacheWeights)
        out.value[ch] = val;
    if (CacheWeights || ch == 0) {
        out.maximum = flag != 0 ? CUDART_NAN_F : mx;
        out.mass = mass;
    }
}
template <int Stride = max_splits>
__device__ void write_partials(const Merge& m, void* scratch, int kv, int split) {
    for (int i = static_cast<int>(threadIdx.x); i < H * D; i += threads)
        merge_warps<false, Stride>(m, scratch, kv, split, i / D, i % D);
}
__device__ void write_weighted_partials(Merge& m, void* scratch, int kv, int split,
                                        int thr = threadIdx.x) {
    if (thr < H)
        merge_warps<true>(m, scratch, kv, split, thr, 0);
    __syncthreads();
    for (int i = thr; i < H * D; i += threads) {
        const int h = i / D;
        const int ch = i % D;
        float val = 0.0F;
#pragma unroll
        for (int w = 0; w < warps; ++w)
            val = fmaf(m.weight[w][h], m.value[w][h][ch], val);
        partials(scratch, (kv * H) + h)[split].value[ch] = val;
    }
}
__device__ __forceinline__ unsigned char* split_storage() {
    alignas(16) extern __shared__ unsigned char shared_raw[];
    return shared_raw;
}
template <typename Input, bool SingleStage = false, bool AllowShort = false, int FixedSplits = 0>
__global__ void __launch_bounds__(threads, SingleStage ? 3 : 2)
    split_kernel(const __grid_constant__ Input input) {
    auto* const raw = split_storage();
    auto& sh = *reinterpret_cast<Shared<SingleStage ? 1 : stages>*>(raw);
    const auto lane = AllowShort ? resolve(input) : resolve_input(input);
    const int split = static_cast<int>(blockIdx.x);
    const int kv = static_cast<int>(blockIdx.y);
    constexpr int stride = FixedSplits ? FixedSplits : max_splits;
    const int splits = FixedSplits ? FixedSplits : split_count(lane.position);
    if (!readable(lane) || !tensor_aligned(lane) || split >= splits || kv >= lane.cache.kv_heads)
        return;
    const int chunks = lane.position / chunk_tok + 1;
    const int first = split * chunks / splits;
    const int last = (split + 1) * chunks / splits;
    const int fp = first / page_chunks;
    const int n_pages = ((last - 1) / page_chunks) - fp + 1;
    for (int i = static_cast<int>(threadIdx.x); i < n_pages; i += threads)
        sh.pages[i] = lane.pages.device_pages[fp + i];
    const int w = static_cast<int>(threadIdx.x / 32);
    const int lid = static_cast<int>(threadIdx.x % 32);
    const WarpLane thr{w, lid};
    if (w == 0)
        load_query(sh.query, lane.buffers.queries, {kv, lid});
    __syncthreads();
    Running run{};
    run.maximum = -CUDART_INF_F;
    run.flag = sh.query.flag[lid];
    if constexpr (SingleStage) {
        for (int c = first; c < last; ++c) {
            issue_warp_tile(sh.pages, sh.stage[0], lane, {kv, c, fp, thr});
            commit();
            wait_pending<0>();
            __syncwarp();
            process_tile<false, true, AllowShort>(sh.stage[0], sh.scales[w], sh.query, run,
                                                  {c * chunk_tok, lane.position}, thr);
            __syncwarp();
        }
    } else {
#pragma unroll
        for (int i = 0; i < stages - 1; ++i) {
            if (first + i < last)
                issue_warp_tile(sh.pages, sh.stage[i], lane, {kv, first + i, fp, thr});
            commit();
        }
        for (int c = first; c < last; ++c) {
            wait_pending<stages - 2>();
            __syncwarp();
            if (const int nxt = c + stages - 1; nxt < last)
                issue_warp_tile(sh.pages, sh.stage[(nxt - first) % stages], lane,
                                {kv, nxt, fp, thr});
            commit();
            process_tile<false, false, AllowShort>(sh.stage[(c - first) % stages], sh.scales[w],
                                                   sh.query, run, {c * chunk_tok, lane.position},
                                                   thr);
        }
        wait_pending<0>();
    }
    __syncthreads();
    auto& m = *reinterpret_cast<Merge*>(raw);
    store_warp(m, run, w, lid / 4, lid % 4);
    __syncthreads();
    if constexpr (SingleStage)
        write_weighted_partials(m, lane.buffers.scratch, kv, split);
    else
        write_partials<stride>(m, lane.buffers.scratch, kv, split);
}
int input_kv_heads(const TargetLane& l) {
    return (l.bound.position != nullptr) ? mxfp8_kv_heads : l.eager.cache.kv_heads;
}
int input_kv_heads(const TargetBatch& b) {
    return b.kv_heads;
}
int input_kv_heads(const EagerTargetBatch& b) {
    return b.lanes[0].cache.kv_heads;
}
template <bool SingleStage = false, bool AllowShort = false, int FixedSplits = 0, typename Input>
CuErr launch_split(const Input& in, int count, CuSt st) {
    constexpr sz sb = sizeof(Shared < SingleStage ? 1 : stages >);
    if (const auto s = sm100_host::configure_dynamic_smem(
            reinterpret_cast<const void*>(
                split_kernel<Input, SingleStage, AllowShort, FixedSplits>),
            sb);
        s != cudaSuccess)
        return s;
    int blks = max_splits;
    if constexpr (FixedSplits != 0)
        blks = FixedSplits;
    else if constexpr (AllowShort)
        blks = split_count(decoder::target_split_first_position + chunk_tok - 1);
    split_kernel<Input, SingleStage, AllowShort, FixedSplits>
        <<<dim3(blks, input_kv_heads(in), count), threads, sb, st>>>(in);
    return cudaGetLastError();
}
constexpr int reuse_rows = text_gdn_max_verify_rows;
constexpr int reuse_reqs = decoder::target_split_eager_max_rows / reuse_rows;
constexpr int reuse_threads = reuse_rows * threads;
static_assert(reuse_rows == 5 && reuse_reqs == 4);
template <typename Lane> struct ReusePacket {
    Lane rows[reuse_reqs][reuse_rows];
};
struct ReuseStorage {
    union {
        Stage stage[2];
        Merge merge[reuse_rows];
    } data;
    WarpScales scales[reuse_rows][warps];
    int pages[max_s_pages];
    Query queries[reuse_rows];
};
__device__ decoder::PagedDecodeLane reuse_lane(decoder::PagedDecodeLane l) {
    return l;
}
__device__ decoder::PagedDecodeLane reuse_lane(decoder::BoundPagedDecodeLane l) {
    const decoder::PagedDecodeLane eager{};
    return resolve(TargetLane{eager, l, text_attention_max_tokens});
}
template <typename Lane>
__global__
__launch_bounds__(reuse_threads,
                  1) void reuse_split_kernel(const __grid_constant__ ReusePacket<Lane> input) {
    auto& sh = *reinterpret_cast<ReuseStorage*>(split_storage());
    const auto& grp = input.rows[blockIdx.z];
    const auto newest = reuse_lane(grp[reuse_rows - 1]);
    const int qi = static_cast<int>(threadIdx.x / threads);
    const auto lane = reuse_lane(grp[qi]);
    const int pos = lane.position;
    const int split = static_cast<int>(blockIdx.x);
    const int kv = static_cast<int>(blockIdx.y);
    const int wt = static_cast<int>(threadIdx.x % threads);
    const int w = wt / 32;
    const int lid = wt % 32;
    const WarpLane thr{w, lid};
    const int chunks = newest.position / chunk_tok + 1;
    const int first = split * chunks / max_splits;
    const int last = (split + 1) * chunks / max_splits;
    const int fp = first / page_chunks;
    const int n_pages = ((last - 1) / page_chunks) - fp + 1;
    if (static_cast<int>(threadIdx.x) < n_pages)
        sh.pages[threadIdx.x] = newest.pages.device_pages[fp + threadIdx.x];
    auto& q = sh.queries[qi];
    auto& sc = sh.scales[qi][w];
    if (w == 0)
        load_query(q, lane.buffers.queries, {kv, lid});
    __syncthreads();
    if (qi == 0) {
        issue_warp_tile(sh.pages, sh.data.stage[0], newest, {kv, first, fp, thr});
        commit();
        wait_pending<0>();
    }
    __syncthreads();
    Running run{};
    run.maximum = -CUDART_INF_F;
    run.flag = q.flag[lid];
    const int tail = pos / chunk_tok;
    for (int c = first; c < last; ++c) {
        const int slot = (c - first) % 2;
        if (qi == 0 && c + 1 < last) {
            issue_warp_tile(sh.pages, sh.data.stage[1 - slot], newest, {kv, c + 1, fp, thr});
            commit();
        }
        if (c < tail)
            process_tile(sh.data.stage[slot], sc, q, run, {c * chunk_tok, pos}, thr);
        else
            process_tile<true>(sh.data.stage[slot], sc, q, run, {c * chunk_tok, pos}, thr);
        if (qi == 0)
            wait_pending<0>();
        __syncthreads();
    }
    auto& m = sh.data.merge[qi];
    store_warp(m, run, w, lid / 4, lid % 4);
    __syncthreads();
    write_weighted_partials(m, lane.buffers.scratch, kv, split, wt);
}
bool same_cache(const decoder::PagedDecodeLane& a, const decoder::PagedDecodeLane& b) {
    return a.pages.device_pages == b.pages.device_pages &&
           a.pages.page_count == b.pages.page_count && a.cache.kv_heads == b.cache.kv_heads &&
           a.cache.key_payload == b.cache.key_payload &&
           a.cache.value_payload == b.cache.value_payload &&
           a.cache.key_scales == b.cache.key_scales &&
           a.cache.value_scales == b.cache.value_scales && a.cache.page_count == b.cache.page_count;
}
bool make_reuse_packet(const EagerTargetBatch& batch, int count,
                       ReusePacket<decoder::PagedDecodeLane>& pkt) {
    if (count != reuse_reqs * reuse_rows || batch.end != text_attention_max_tokens)
        return false;
    int lens[reuse_reqs]{};
    int groups = 0;
    for (int i = 0; i < count; ++i) {
        const auto& r = batch.lanes[i];
        if (r.position < 32768 || r.position >= 40960 || !readable(r) ||
            !valid_buffers(r.buffers) || !tensor_aligned(r))
            return false;
        int g = 0;
        while (g < groups && !same_cache(pkt.rows[g][0], r))
            ++g;
        if (g == groups) {
            if (groups == reuse_reqs)
                return false;
            ++groups;
        }
        const int idx = lens[g];
        const int st = idx == 0 ? r.position : pkt.rows[g][0].position;
        if (idx >= reuse_rows || r.position != st + idx || r.position / chunk_tok != st / chunk_tok)
            return false;
        pkt.rows[g][idx] = r;
        ++lens[g];
    }
    return true;
}
template <typename Lane> OptErr launch_reuse(const ReusePacket<Lane>& pkt, int kv_heads, CuSt st) {
    if (const auto pending = cudaPeekAtLastError(); pending != cudaSuccess)
        return pending;
    if (const auto s = sm100_host::configure_dynamic_smem(
            reinterpret_cast<const void*>(reuse_split_kernel<Lane>), sizeof(ReuseStorage));
        s != cudaSuccess)
        return s;
    reuse_split_kernel<Lane>
        <<<dim3(max_splits, kv_heads, reuse_reqs), reuse_threads, sizeof(ReuseStorage), st>>>(pkt);
    return cudaGetLastError();
}
}
OptErr try_launch_reuse(const EagerTargetBatch& b, int count, CuSt st) {
    ReusePacket<decoder::PagedDecodeLane> pkt;
    return make_reuse_packet(b, count, pkt) ? launch_reuse(pkt, pkt.rows[0][0].cache.kv_heads, st)
                                            : std::nullopt;
}
OptErr try_launch_reuse(const TargetBatch& b, int kv_heads, CuSt st) {
    ReusePacket<decoder::BoundPagedDecodeLane> pkt{};
    for (int l = 0; l < reuse_reqs; ++l)
        for (int r = 0; r < reuse_rows; ++r)
            pkt.rows[l][r] = b.lanes[(r * reuse_reqs) + l];
    return launch_reuse(pkt, kv_heads, st);
}
SplitVariant split_variant(const decoder::PagedDecodeLane* lanes, int count, int end,
                           bool allow_reuse) {
    if (end != text_attention_max_tokens || count < 2 * text_gdn_max_verify_rows)
        return SplitVariant::multi_stage;
    if (allow_reuse && count == decoder::target_split_eager_max_rows) {
        EagerTargetBatch b{{}, end};
        std::copy_n(lanes, count, b.lanes);
        ReusePacket<decoder::PagedDecodeLane> reuse;
        if (make_reuse_packet(b, count, reuse))
            return SplitVariant::reuse;
    }
    const bool wide = std::all_of(lanes, lanes + count, [](const auto& l) {
        return tensor_aligned(l) && supports_eager_wide_split(l.position);
    });
    return wide ? SplitVariant::single_stage : SplitVariant::multi_stage;
}
CuErr launch_short(const TargetBatch& b, int count, CuSt st) {
    return b.single_stage ? launch_split<true, true>(b, count, st)
                          : launch_split<false, true>(b, count, st);
}
CuErr launch_short(const EagerTargetBatch& b, int count, CuSt st) {
    return count >= 2 * text_gdn_max_verify_rows ? launch_split<true, true>(b, count, st)
                                                 : launch_split<false, true>(b, count, st);
}
CuErr launch(TargetLane l, CuSt st) {
    return launch_split(l, 1, st);
}
CuErr launch(const TargetBatch& b, int count, CuSt st) {
    return b.single_stage ? launch_split<true>(b, count, st) : launch_split(b, count, st);
}
CuErr launch(const EagerTargetBatch& b, int count, CuSt st) {
    return count >= 2 * text_gdn_max_verify_rows && b.end == text_attention_max_tokens
               ? launch_split<true>(b, count, st)
               : launch_multistage(b, count, st);
}
CuErr launch_multistage(const EagerTargetBatch& b, int count, CuSt st) {
    return launch_split(b, count, st);
}
CuErr launch_multistage32(const EagerTargetBatch& b, int count, CuSt st) {
    return launch_split<false, false, 32>(b, count, st);
}
}
