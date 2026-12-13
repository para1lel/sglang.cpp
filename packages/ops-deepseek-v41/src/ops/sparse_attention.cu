#include "sglang/ops_deepseek_v41/detail/ops.h"
#include "sglang/ops_deepseek_v41/detail/internal.h"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <bit>
#include <cmath>
namespace sglang::deepseek_v41 {
namespace {
using bf16 = __nv_bfloat16;
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using ull = unsigned long long;
using i32t = int32_t;
using i64t = int64_t;
template <class T, class U> __host__ __device__ constexpr T as(const U& v) {
    return static_cast<T>(v);
}
__device__ __forceinline__ u16 bf_bits(float v) {
    return __bfloat16_as_ushort(__float2bfloat16(v));
}
constexpr i32t kWarps = 4, kWarp = 32, kThreads = kWarps * kWarp, kTile = 16,
               kStride = head_width + 8, kValFrags = head_width / (kWarps * 8), kHeads = 64,
               kGroupHeads = 8, kRotary = 64, kQuant = 32, kSwa = 128, kSplit = 64,
               kPartStride = head_width + 2, kElems = sizeof(uint4) / sizeof(u16),
               kGroups = head_width / kElems, kRpb = kThreads / kGroups,
               kTop = max_index_topk + kSwa, kMaxRetLanes = 64, kLaneRecs = 136, kWinTile = 4,
               kWinBlks = kLaneRecs / kWinTile;
constexpr u32 kFull = 0xffffffffU;
constexpr float kLog2E = 1.4426950408889634F, kFastScale = 0.04419417382415922F;
struct AttentionTile {
    alignas(32) u16 query[kTile][kStride], kv[kTile][kStride], probs[kTile][kTile];
    float scores[kTile][kTile], maxima[kTile], mass[kTile], retention[kTile];
    const u8* records[kTile];
};
struct Numerator {
    float v[4];
};
struct PackedInputs {
    const bf16* query;
    const QuerySpan* spans;
    const i32t* selected;
    const float* rotary;
};
struct PackedPart {
    i32t row, head, split, splits, heads;
};
struct FastScratch {
    i32t *indices, *lengths;
};
struct RetScratch {
    u8* win_rec;
    i32t *win_ids, *glob_ids;
};
__device__ __forceinline__ uint4 load_a(const u16* data) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(as<u32>(__cvta_generic_to_shared(data)))
                 : "memory");
    return v;
}
template <bool Trans> __device__ __forceinline__ uint2 load_b(const u16* data) {
    uint2 v;
    const auto sm = as<u32>(__cvta_generic_to_shared(data));
    if constexpr (Trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(v.x), "=r"(v.y)
                     : "r"(sm)
                     : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(v.x), "=r"(v.y)
                     : "r"(sm)
                     : "memory");
    return v;
}
__device__ __forceinline__ void mma(Numerator& s, uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(s.v[0]), "+f"(s.v[1]), "+f"(s.v[2]), "+f"(s.v[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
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
__device__ const u8* global_rec(CacheView c, QuerySpan s, i32t idx) {
    if (idx < 0 || idx >= s.global_visible)
        return nullptr;
    const i32t p = c.pages[as<i64t>(s.page_offset) + (idx / c.page_rows)];
    return p >= 0
               ? c.global + (((as<i64t>(p) * c.page_rows) + (idx % c.page_rows)) * global_row_bytes)
               : nullptr;
}
template <bool Interleaved = false> __device__ void score_tile(AttentionTile& tile, float scale) {
    const i32t warp = as<i32t>(threadIdx.x) / kWarp;
    if (warp >= kTile / 8)
        return;
    const i32t lane = as<i32t>(threadIdx.x) % kWarp;
    const i32t col = (warp * 8) + ((lane % 4) * 2);
    const i32t head = lane / 4;
    Numerator dot{};
    Numerator first{};
    for (i32t k = 0; k < head_width; k += kTile)
        mma(Interleaved && (k / 64) % 2 == 0 ? first : dot,
            load_a(&tile.query[lane % 16][k + ((lane / 16) * 8)]),
            load_b<false>(&tile.kv[(warp * 8) + (lane % 8)][k + ((lane / 8) % 2 * 8)]));
    for (i32t h = 0; h < 2; ++h)
        for (i32t i = 0; i < 2; ++i)
            tile.scores[head + (h * 8)][col + i] =
                tile.records[col + i] != nullptr
                    ? (first.v[(h * 2) + i] + dot.v[(h * 2) + i]) * scale
                    : -CUDART_INF_F;
}
__device__ void normalize_tile(AttentionTile& tile) {
    const i32t h = as<i32t>(threadIdx.x) / 8;
    const i32t lane = as<i32t>(threadIdx.x) % 8;
    const i32t col = lane * 2;
    const float a = tile.scores[h][col];
    const float b = tile.scores[h][col + 1];
    const float prior = tile.maxima[h];
    const float m = shfl_red<true>(fmaxf(prior, fmaxf(a, b)));
    const float u = m == -CUDART_INF_F ? 0.0F : expf(a - m);
    const float v = m == -CUDART_INF_F ? 0.0F : expf(b - m);
    tile.probs[h][col] = bf_bits(u), tile.probs[h][col + 1] = bf_bits(v);
    const float mass = shfl_red<false>(u + v);
    if (lane == 0) {
        const float ret = prior == m ? 1.0F : expf(prior - m);
        tile.maxima[h] = m, tile.retention[h] = ret, tile.mass[h] = fmaf(tile.mass[h], ret, mass);
    }
}
__device__ void accumulate_tile(const AttentionTile& tile, Numerator (&out)[kValFrags]) {
    const i32t lane = as<i32t>(threadIdx.x) % kWarp;
    const i32t warp = as<i32t>(threadIdx.x) / kWarp;
    const i32t head = lane / 4;
    const float top = tile.retention[head];
    const float bot = tile.retention[head + 8];
    const auto p = load_a(&tile.probs[lane % 16][(as<i64t>(lane) / 16) * 8]);
#pragma unroll
    for (i32t i = 0; i < kValFrags; ++i) {
        auto& acc = out[i];
        acc.v[0] *= top, acc.v[1] *= top, acc.v[2] *= bot, acc.v[3] *= bot;
        mma(acc, p, load_b<true>(&tile.kv[lane % 16][as<i64t>(warp + (i * kWarps)) * 8]));
    }
}
__device__ unsigned unpack_pair(const __half2& in, float scale) {
    const auto v = __half22float2(in);
    const auto b = as<__nv_bfloat162_raw>(__floats2bfloat162_rn(v.x * scale, v.y * scale));
    return as<unsigned>(b.x) | (as<unsigned>(b.y) << 16U);
}
__device__ uint4 unpack_kv(const u8* rec, i32t grp, bool global) {
    unsigned p[4];
    float s = __uint_as_float(as<u32>(rec[head_width + (grp / 4)]) << 23U);
    if (global) {
        __nv_fp8_e4m3 sc{};
        sc.__x = rec[(head_width / 2) + (grp / 2)], s = as<float>(sc);
    }
    const u64 bits = global ? u64{reinterpret_cast<const u32*>(rec)[grp]}
                            : reinterpret_cast<const u64*>(rec)[grp];
#pragma unroll
    for (u32 i = 0; i < 4; ++i)
        p[i] =
            unpack_pair(global ? __nv_cvt_fp4x2_to_halfraw2(as<u8>(bits >> (i * 8U)), __NV_E2M1)
                               : __nv_cvt_fp8x2_to_halfraw2(as<u16>(bits >> (i * 16U)), __NV_E4M3),
                        s);
    return {p[0], p[1], p[2], p[3]};
}
__device__ float* partial_at(float* ws, PackedPart p) {
    return ws + (((((as<i64t>(p.row) * p.splits) + p.split) * p.heads) + p.head) * kPartStride);
}
__device__ bool single_swa_prefill(QuerySpan s) {
    return s.attention_phase == attention_prefill && s.swa_end - s.swa_first <= kSplit;
}
__device__ void stage_query(AttentionTile& tile, const bf16* query, const float* trig,
                            bool single_block = false) {
    const i32t t = as<i32t>(threadIdx.x);
    if (t < kTile)
        tile.maxima[t] = -CUDART_INF_F, tile.mass[t] = 0.0F;
    for (i32t i = t; i < kTile * kGroups; i += kThreads) {
        const i32t col = (i % kGroups) * kElems;
        auto* out = tile.query[i / kGroups] + col;
        if (trig == nullptr || col < head_width - kRotary) {
            *reinterpret_cast<uint4*>(out) = reinterpret_cast<const uint4*>(query)[i];
        } else {
            const auto* in = query + (as<i64t>(i) * kElems);
            const i32t basis = (col - (head_width - kRotary)) / 2;
#pragma unroll
            for (i32t p = 0; p < kElems / 2; ++p) {
                const size_t idx = size_t{as<u32>(p)} * 2;
                const float a = __bfloat162float(in[idx]);
                const float b = __bfloat162float(in[idx + 1]);
                const float c = trig[basis + p];
                const float s = trig[(kRotary / 2) + basis + p];
                out[idx] = bf_bits(single_block ? fmaf(a, c, b * -s) : fmaf(b, -s, a * c)),
                out[idx + 1] = bf_bits(fmaf(a, s, b * c));
            }
        }
    }
}
__device__ void stage_kv(AttentionTile& tile, CacheView c, QuerySpan span, const i32t* selected,
                         i32t top, i32t first) {
    const i32t t = as<i32t>(threadIdx.x);
    if (t < kTile) {
        const i32t key = first + t;
        const u8* rec = nullptr;
        if (key < top)
            rec = global_rec(c, span, selected[key]);
        else if (key < top + span.swa_end - span.swa_first)
            rec = window_rec(c, span, span.swa_first + key - top);
        tile.records[t] = rec;
    }
    __syncthreads();
    for (i32t i = t; i < kTile * kGroups; i += kThreads) {
        const i32t k = i / kGroups;
        const i32t g = i % kGroups;
        const auto* r = tile.records[k];
        *reinterpret_cast<uint4*>(tile.kv[k] + (as<i64t>(g) * kElems)) =
            r == nullptr ? uint4{} : unpack_kv(r, g, first + k < top);
    }
    __syncthreads();
}
struct DraftAttnSpec {
    i32t heads;
    float scale;
};
__global__ void draft_window_kernel(const bf16* query, const float* sink, const QuerySpan* spans,
                                    CacheView cache, bf16* output, DraftAttnSpec spec) {
    __shared__ AttentionTile tile;
    const i32t row = as<i32t>(blockIdx.x);
    const i32t first_head = as<i32t>(blockIdx.y) * kTile;
    const i64t off = ((as<i64t>(row) * spec.heads) + first_head) * head_width;
    const QuerySpan span = spans[row];
    Numerator acc[kValFrags]{};
    stage_query(tile, query + off, nullptr), __syncthreads();
    for (i32t first = 0; first < span.swa_end - span.swa_first; first += kTile)
        stage_kv(tile, cache, span, nullptr, 0, first), score_tile(tile, spec.scale),
            __syncthreads(), normalize_tile(tile), __syncthreads(), accumulate_tile(tile, acc),
            __syncthreads();
    const i32t lane = as<i32t>(threadIdx.x) % kWarp;
    const i32t warp = as<i32t>(threadIdx.x) / kWarp;
    for (i32t half = 0; half < 2; ++half) {
        const i32t h = (lane / 4) + (half * 8);
        const float sv = sink[first_head + h];
        const float m = fmaxf(tile.maxima[h], sv);
        const float ret = tile.mass[h] > 0.0F ? expf(tile.maxima[h] - m) : 0.0F;
        const float tot = fmaf(tile.mass[h], ret, m == -CUDART_INF_F ? 0.0F : expf(sv - m));
        const float norm = tot > 0.0F ? ret / tot : 0.0F;
#pragma unroll
        for (i32t i = 0; i < kValFrags; ++i) {
            const i32t col = ((warp + (i * kWarps)) * 8) + ((lane % 4) * 2);
            const i64t hoff = off + (as<i64t>(h) * head_width) + col;
            const size_t hv = size_t{as<u32>(half)} * 2;
            output[hoff] = __float2bfloat16(acc[i].v[hv] * norm),
            output[hoff + 1] = __float2bfloat16(acc[i].v[hv + 1] * norm);
        }
    }
}
__device__ void normalize_split(AttentionTile& tile, i32t count, float (&scores)[kTile][kSplit],
                                float log2_scale) {
    const i32t head = as<i32t>(threadIdx.x) / 8;
    const i32t lane = as<i32t>(threadIdx.x) % 8;
    const i32t width = ((count + kTile - 1) / kTile) * kTile;
    float m = -CUDART_INF_F;
    float mass = 0.0F;
    for (i32t i = lane; i < width; i += 8)
        m = fmaxf(m, scores[head][i]);
    m = shfl_red<true>(m) * (log2_scale != 0.0F ? log2_scale : 1.0F);
    for (i32t i = lane; i < width; i += 8) {
        const float sc = scores[head][i];
        float v = 0.0F;
        if (m != -CUDART_INF_F)
            v = log2_scale != 0.0F ? exp2f(fmaf(sc, log2_scale, -m)) : expf(sc - m);
        scores[head][i] = v, mass += v;
    }
    mass = shfl_red<false>(mass);
    if (lane == 0)
        tile.maxima[head] = m, tile.mass[head] = mass, tile.retention[head] = 1.0F;
}
template <bool Mixed>
__global__ void sparse_packed_kernel(PackedInputs in, SparseAttentionPlan plan, float* ws) {
    __shared__ AttentionTile tile;
    __shared__ float scores[kTile][kSplit];
    const PackedPart part{
        as<i32t>(blockIdx.x), as<i32t>(blockIdx.y) * kTile,
        as<i32t>(blockIdx.z), as<i32t>(gridDim.z),
        plan.heads,
    };
    const i32t t = as<i32t>(threadIdx.x);
    const QuerySpan span = in.spans[part.row];
    const i32t top = max(0, min(span.global_visible, plan.top_k));
    const i32t begin = part.split * kSplit;
    const i32t end = min(begin + kSplit, top + span.swa_end - span.swa_first);
    if (begin >= end) {
        if (t < kTile)
            partial_at(ws, {
                               part.row,
                               part.head + t,
                               part.split,
                               part.splits,
                               part.heads,
                           })[head_width + 1] = 0.0F;
        return;
    }
    const i64t off = ((as<i64t>(part.row) * part.heads) + part.head) * head_width;
    const i32t* ids = top == 0 ? nullptr : in.selected + (as<i64t>(part.row) * plan.top_k);
    Numerator acc[kValFrags]{};
    const bool single = !Mixed && single_swa_prefill(span);
    stage_query(tile, in.query + off, in.rotary + (as<i64t>(part.row) * kRotary), single),
        __syncthreads();
    for (i32t first = begin; first < end; first += kTile) {
        stage_kv(tile, plan.cache, span, ids, top, first);
        single ? score_tile<true>(tile, 1.0F) : score_tile(tile, plan.scale), __syncthreads();
        for (i32t i = t; i < kTile * kTile; i += kThreads)
            scores[i / kTile][first - begin + (i % kTile)] = tile.scores[i / kTile][i % kTile];
        __syncthreads();
    }
    normalize_split(tile, end - begin, scores, single ? plan.scale * kLog2E : 0.0F),
        __syncthreads();
    for (i32t first = begin; first < end; first += kTile) {
        if (end - begin > kTile)
            stage_kv(tile, plan.cache, span, ids, top, first);
        for (i32t i = t; i < kTile * kTile; i += kThreads)
            tile.probs[i / kTile][i % kTile] =
                bf_bits(scores[i / kTile][first - begin + (i % kTile)]);
        __syncthreads(), accumulate_tile(tile, acc);
    }
    const i32t lane = t % kWarp;
    const i32t warp = t / kWarp;
#pragma unroll
    for (i32t half = 0; half < 2; ++half) {
        const i32t h = (lane / 4) + (half * 8);
        auto* out = partial_at(ws, {part.row, part.head + h, part.split, part.splits, part.heads});
        if (t < 32 && lane % 4 == 0)
            out[head_width] = tile.maxima[h], out[head_width + 1] = tile.mass[h];
#pragma unroll
        for (i32t i = 0; i < kValFrags; ++i) {
            const i32t col = ((warp + (i * kWarps)) * 8) + ((lane % 4) * 2);
            const size_t hv = size_t{as<u32>(half)} * 2;
            out[col] = acc[i].v[hv], out[col + 1] = acc[i].v[hv + 1];
        }
    }
}
__device__ float2 combine_splits(float* ws, float sink, PackedPart p, i32t col) {
    float m = sink;
    for (i32t s = 0; s < p.splits; ++s)
        if (const auto* d = partial_at(ws, {p.row, p.head, s, p.splits, p.heads});
            d[head_width + 1] > 0.0F)
            m = fmaxf(m, d[head_width]);
    if (m == -CUDART_INF_F)
        return {0.0F, 0.0F};
    float mass = expf(sink - m);
    float num = 0.0F;
    for (i32t s = 0; s < p.splits; ++s)
        if (const auto* d = partial_at(ws, {p.row, p.head, s, p.splits, p.heads});
            d[head_width + 1] > 0.0F) {
            const float ret = expf(d[head_width] - m);
            mass = fmaf(d[head_width + 1], ret, mass), num = fmaf(d[col], ret, num);
        }
    return {num, mass > 0.0F ? __fdividef(1.0F, mass) : 0.0F};
}
template <bool Mixed = false>
__global__ void pack_packed_output(float* ws, const float* sink, PackedInputs in,
                                   SparseAttentionOutput out, i32t splits, i32t heads) {
    constexpr i32t chunks = head_width / kQuant;
    const i32t row = as<i32t>(blockIdx.x);
    const i32t t = as<i32t>(threadIdx.x);
    const i32t lane = t % kWarp;
    const i32t grp = (as<i32t>(blockIdx.y) * kWarps) + (t / kWarp);
    const i32t head = ((grp / (kGroupHeads * chunks)) * kGroupHeads) + (grp % kGroupHeads);
    const i32t col = (((grp / kGroupHeads) % chunks) * kQuant) + lane;
    const PackedPart part{row, head, 0, splits, heads};
    const bool single = !Mixed && single_swa_prefill(in.spans[row]);
    float2 red{0.0F, 0.0F};
    if (single) {
        if (const auto* d = partial_at(ws, part); d[head_width + 1] != 0.0F)
            red = {
                d[col],
                __fdividef(1.0F, d[head_width + 1] + exp2f((sink[head] * kLog2E) - d[head_width])),
            };
    } else {
        red = combine_splits(ws, sink[head], part, col);
    }
    float number = red.x;
    if (col >= head_width - kRotary) {
        const auto* trig = in.rotary + (as<i64t>(row) * kRotary);
        const i32t pair = (col - (head_width - kRotary)) / 2;
        const float other = __shfl_xor_sync(kFull, number, 1);
        const float s = lane % 2 == 0 ? trig[(kRotary / 2) + pair] : -trig[(kRotary / 2) + pair];
        number = single && lane % 2 == 0 ? fmaf(number, trig[pair], other * s)
                                         : fmaf(other, s, number * trig[pair]);
    }
    const float maxv = shfl_red<true, kWarp>(fabsf(number));
    const u32 exp = ((__float_as_uint(fmaxf(maxv * red.y, 1.0e-4F) / 448.0F) - 1U) >> 23U) + 1U;
    const i64t off = (as<i64t>(row) * heads * chunks) + grp;
    out.values[(off * kQuant) + lane] = __nv_cvt_float_to_fp8(
        number * (red.y * __uint_as_float((254U - exp) << 23U)), __NV_SATFINITE, __NV_E4M3);
    if (lane == 0)
        out.scales[off] = as<u8>(exp);
}
__global__ void rotary_rows_kernel(const i32t* pos, const float* freq, float* out, i32t rows) {
    constexpr i32t pairs = kRotary / 2;
    const i64t i = (as<i64t>(blockIdx.x) * kThreads) + threadIdx.x;
    const i64t row = i / pairs;
    if (row < rows) {
        const i32t p = as<i32t>(i % pairs);
        auto* c = out + (row * kRotary) + p;
        sincosf(as<float>(pos == nullptr ? row : pos[row]) * freq[p], c + pairs, c);
    }
}
template <bool Mixed>
cudaError_t run_packed(PackedInputs in, const float* sink, SparseAttentionOutput out,
                       SparseAttentionPlan plan, float* ws, i32t splits, cudaStream_t s) {
    sparse_packed_kernel<Mixed>
        <<<dim3(plan.rows, plan.heads / kTile, splits), kThreads, 0, s>>>(in, plan, ws);
    if (const auto st = cudaGetLastError(); st != cudaSuccess)
        return st;
    pack_packed_output<Mixed>
        <<<dim3(plan.rows, plan.heads * (head_width / kQuant) / kWarps), kThreads, 0, s>>>(
            ws, sink, in, out, splits, plan.heads);
    return cudaGetLastError();
}
__device__ uintptr_t resolve_swa(CacheView c, QuerySpan s, int off) {
    const int pos = s.swa_first + off;
    const bool chunk = pos >= s.swa_chunk_first;
    if (pos >= s.swa_end || (!chunk && s.swa_ring_rows <= 0))
        return 0;
    const i64t phys = chunk ? s.swa_chunk_base + pos - s.swa_chunk_first
                            : s.swa_ring_base + (pos % s.swa_ring_rows);
    const auto* src = chunk ? c.swa_chunk : c.swa_ring;
    return phys >= 0 && src != nullptr ? reinterpret_cast<uintptr_t>(src + (phys * swa_row_bytes))
                                       : 0;
}
__device__ uintptr_t resolve_global(CacheView c, int pages, QuerySpan s, int idx) {
    if (idx < 0 || idx >= s.global_visible)
        return 0;
    const int p = c.pages[s.page_offset + (idx / c.page_rows)];
    if (p < 0 || p >= pages)
        return 0;
    return reinterpret_cast<uintptr_t>(
               c.global +
               (((as<i64t>(p) * c.page_rows) + (idx % c.page_rows)) * global_row_bytes)) |
           uintptr_t{1};
}
__device__ uint4 load_record(const u8* rec, bool global, int g) {
    if (rec == nullptr)
        return {};
    if (global) {
        const auto bits = reinterpret_cast<const u32*>(rec)[g];
        u32 sc{};
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;"
            : "=r"(sc)
            : "h"(as<u16>(rec[(head_width / 2) + (g / 2)] * 257U)));
        const auto u4 = [sc](u32 d) {
            const auto b = __nv_cvt_fp4x2_to_bf162raw(as<u8>(d), __NV_E2M1);
            u32 o{};
            asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(o) : "r"(u32{b.x} | (u32{b.y} << 16)), "r"(sc));
            return o;
        };
        return {u4(bits), u4(bits >> 8U), u4(bits >> 16U), u4(bits >> 24U)};
    }
    const auto bits = reinterpret_cast<const u64*>(rec)[g];
    const auto sc = as<u16>(rec[head_width + (g / 4)] * 257U);
    const auto u8x = [sc](u64 d) {
        u32 o{};
        asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;"
            : "=r"(o)
            : "h"(as<u16>(d)), "h"(sc));
        return o;
    };
    return {u8x(bits), u8x(bits >> 16U), u8x(bits >> 32U), u8x(bits >> 48U)};
}
size_t padded_rows(i32t rows) noexcept {
    return ((as<size_t>(rows) + 3) / 4) * 4;
}
FastScratch scratch_at(void* ws, i32t rows) noexcept {
    auto* idx = static_cast<i32t*>(ws);
    return {idx, idx + (padded_rows(rows) * kTop)};
}
__global__ void prepare_prefill(PrefillBatch b, FastScratch s) {
    const auto row = as<i32t>(blockIdx.x);
    const auto t = as<i32t>(threadIdx.x);
    const auto sp = b.spans[row];
    const auto win = sp.swa_end - sp.swa_first;
    const bool ok =
        (b.top_k == 0 || (sp.global_visible >= 0 && sp.global_visible <= b.global_rows)) &&
        sp.swa_first >= b.window_first && win >= 0 && win <= kSwa &&
        sp.swa_end - b.window_first <= b.kv_rows - b.global_rows;
    const auto top = ok ? min(b.top_k, sp.global_visible) : 0;
    const auto cnt = ok ? top + win : 0;
    auto* idx = s.indices + (as<size_t>(row) * kTop);
    const auto* sel = b.selected + (as<size_t>(row) * b.top_k);
    for (i32t i = t; i < top; i += kThreads)
        idx[i] = resolve_global(b.source, b.physical_pages, sp, sel[i]) != 0 ? sel[i] : -1;
    for (i32t i = t; i < cnt - top; i += kThreads)
        idx[top + i] = resolve_swa(b.source, sp, i) != 0
                           ? b.global_rows + (sp.swa_first - b.window_first) + i
                           : -1;
    if (t == 0)
        s.lengths[row] = cnt;
}
__device__ i32t compact_index(uintptr_t rec, ull* addrs, unsigned mask) {
    if (rec == 0)
        return -1;
    const auto key = as<ull>(rec);
    auto h = as<unsigned>((rec >> 4) ^ (rec >> 32) ^ (rec & 1U));
    h = (h ^ (h >> 16)) * 0x7feb352dU, h ^= h >> 15;
    for (unsigned slot = h & mask;; slot = (slot + 1) & mask)
        if (const auto prev = atomicCAS(addrs + slot, 0ULL, key); prev == 0 || prev == key)
            return as<i32t>(slot);
}
__global__ void prepare_compact_prefill(PrefillBatch b, PrefillCache c, FastScratch s, ull* addrs,
                                        unsigned mask) {
    const auto row = as<i32t>(blockIdx.x);
    const auto t = as<i32t>(threadIdx.x);
    const auto sp = b.spans[row];
    const auto top = min(b.top_k, max(0, sp.global_visible));
    const auto win = sp.swa_first >= 0 && sp.swa_chunk_first >= 0 && sp.swa_end >= sp.swa_first
                         ? min(sp.swa_end - sp.swa_first, kSwa)
                         : 0;
    const auto cnt = top + win;
    auto* idx = s.indices + (as<size_t>(row) * kTop);
    const auto* sel = b.selected + (as<size_t>(row) * b.top_k);
    for (auto i = t; i < kTop; i += kThreads) {
        uintptr_t rec = 0;
        if (i < top) {
            if (const i32t k = sel[i]; k >= 0 && k < sp.global_visible && sp.page_offset >= 0 &&
                                       sp.page_offset < c.page_table_rows &&
                                       k / c.source.page_rows < c.page_table_rows - sp.page_offset)
                rec = resolve_global(c.source, c.physical_pages, sp, k);
        } else if (i < cnt) {
            const i32t off = i - top;
            const i32t pos = sp.swa_first + off;
            const bool ok =
                pos >= sp.swa_chunk_first
                    ? (sp.swa_chunk_base >= 0 &&
                       sp.swa_chunk_base < as<i64t>(c.chunk_rows) - (pos - sp.swa_chunk_first))
                    : (sp.swa_ring_rows > 0 && sp.swa_ring_base >= 0 &&
                       sp.swa_ring_base <= as<i64t>(c.ring_rows) - sp.swa_ring_rows);
            rec = ok ? resolve_swa(c.source, sp, off) : 0;
        }
        idx[i] = compact_index(rec, addrs, mask);
    }
    if (t == 0)
        s.lengths[row] = cnt;
}
__global__ void gather_compact_prefill(const ull* addrs, uint4* kv, int slots) {
    const auto t = as<i32t>(threadIdx.x);
    const auto g = t % kGroups;
    for (auto row = (as<i32t>(blockIdx.x) * kRpb) + (t / kGroups); row < slots;
         row += as<i32t>(gridDim.x) * kRpb)
        if (const auto r = as<uintptr_t>(addrs[row]); r != 0)
            kv[(row * kGroups) + g] =
                load_record(reinterpret_cast<const u8*>(r & ~uintptr_t{1}), (r & 1) != 0, g);
}
__global__ void gather_prefill(PrefillCache c, uint4* out, i32t rows) {
    const auto t = as<i32t>(threadIdx.x);
    const int row = (as<i32t>(blockIdx.x) * kRpb) + (t / kGroups);
    if (row >= rows)
        return;
    auto win = c.first;
    win.swa_end = c.window_end;
    const auto r = row < c.global_rows ? resolve_global(c.source, c.physical_pages, win, row)
                                       : resolve_swa(c.source, win, row - c.global_rows);
    out[(row * kGroups) + (t % kGroups)] =
        load_record(reinterpret_cast<const u8*>(r & ~uintptr_t{1}), (r & 1) != 0, t % kGroups);
}
i32t compact_slots(i32t rows, i32t top_k) noexcept {
    return as<i32t>(std::bit_ceil(as<unsigned>(((rows * (top_k + kSwa) * 5) + 3) / 4)));
}
bool retained_ok(i32t r) noexcept {
    return r > 0 && r <= 384;
}
__device__ void prep_ret_row(const RetainedBatch& b, RetScratch s, i32t blk) {
    const auto t = as<i32t>(threadIdx.x);
    const auto sp = b.spans[blk];
    const auto& c = b.plan.cache;
    const bool act = sp.attention_phase == attention_decode;
    if (b.plan.top_k != 0)
        for (i32t k = t; k < max_index_topk; k += 256) {
            const auto id = (as<i64t>(blk) * max_index_topk) + k;
            i32t g = -1;
            if (act && k < b.plan.top_k)
                if (const i32t idx = b.selected[(as<i64t>(blk) * b.plan.top_k) + k];
                    idx >= 0 && idx < sp.global_visible)
                    if (const i32t p = c.pages[sp.page_offset + (idx / c.page_rows)];
                        p >= 0 && p < b.physical_pages)
                        g = (p * c.page_rows) + (idx % c.page_rows);
            s.glob_ids[id] = g;
        }
    if (t >= kSwa)
        return;
    i32t w = -1;
    if (act) {
        const i32t lane = as<i32t>(sp.swa_ring_base / kSwa);
        i32t first_row = blk;
        while (first_row > 0 && b.spans[first_row - 1].attention_phase == attention_decode &&
               b.spans[first_row - 1].swa_ring_base == sp.swa_ring_base)
            --first_row;
        const i32t pos = sp.swa_first + t;
        const i32t slot = pos - b.spans[first_row].swa_first;
        if (lane >= 0 && lane < kMaxRetLanes && pos < sp.swa_end && slot >= 0 && slot < kLaneRecs)
            w = (lane * kLaneRecs) + slot;
    }
    s.win_ids[(as<i64t>(blk) * kSwa) + t] = w;
}
__global__ void prepare_retained(RetainedBatch b, RetScratch s) {
    const auto blk = as<i32t>(blockIdx.x);
    const auto t = as<i32t>(threadIdx.x);
    const auto rows = b.plan.rows;
    if (blk < rows) {
        prep_ret_row(b, s, blk);
        return;
    }
    const i32t wb = blk - rows;
    const i32t lane = wb / kWinBlks;
    const i64t rbase = as<i64t>(lane) * kSwa;
    __shared__ i32t first_row;
    if (t == 0)
        first_row = -1;
    __syncthreads();
    for (i32t idx = t; idx < rows; idx += 256) {
        const auto s0 = b.spans[idx];
        if (s0.attention_phase == attention_decode && s0.swa_ring_base == rbase &&
            (idx == 0 || b.spans[idx - 1].attention_phase != attention_decode ||
             b.spans[idx - 1].swa_ring_base != rbase))
            first_row = idx;
    }
    __syncthreads();
    constexpr i32t vpr = swa_row_bytes / sizeof(uint4);
    if (first_row < 0 || t >= vpr * kWinTile)
        return;
    i32t last_row = first_row;
    while (last_row + 1 < rows && b.spans[last_row + 1].attention_phase == attention_decode &&
           b.spans[last_row + 1].swa_ring_base == rbase)
        ++last_row;
    const auto first = b.spans[first_row];
    const i32t slot = ((wb % kWinBlks) * kWinTile) + (t / vpr);
    const i32t pos = first.swa_first + slot;
    if (pos >= b.spans[last_row].swa_end)
        return;
    const bool ring = pos < first.swa_chunk_first;
    const u8* src = ring ? b.plan.cache.swa_ring : b.plan.cache.swa_chunk;
    const i64t rec = ring ? first.swa_ring_base + (pos % first.swa_ring_rows)
                          : first.swa_chunk_base + pos - first.swa_chunk_first;
    const i64t dst = (as<i64t>(lane) * kLaneRecs) + slot;
    reinterpret_cast<uint4*>(s.win_rec)[(dst * vpr) + (t % vpr)] =
        reinterpret_cast<const uint4*>(src)[(rec * vpr) + (t % vpr)];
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
    draft_window_kernel<<<dim3(n, h / kTile), kThreads, 0, s>>>(
        static_cast<const bf16*>(q), sk, sp, c, static_cast<bf16*>(out), DraftAttnSpec{h, sc});
    return cudaGetLastError();
}
size_t sparse_attention_workspace(int32_t n, int32_t k) {
    return n > 0 && k >= 0 && k <= max_index_topk
               ? as<size_t>(n) * ((kSwa + k + kSplit - 1) / kSplit) * kHeads * kPartStride * 4
               : 0;
}
cudaError_t sparse_attention_mxfp8(const void* q, const float* sk, const QuerySpan* sp,
                                   const int32_t* sel, const float* rot, SparseAttentionOutput out,
                                   SparseAttentionPlan p, void* ws, cudaStream_t s) {
    if (p.rows == 0)
        return cudaSuccess;
    const auto& c = p.cache;
    if (p.heads == 0)
        p.heads = kHeads;
    if ((p.heads != kHeads && p.heads != 32 && p.heads != kTile) ||
        sparse_attention_workspace(p.rows, p.top_k) == 0 || !(p.scale > 0.0F) || q == nullptr ||
        sk == nullptr || sp == nullptr || rot == nullptr || out.values == nullptr ||
        out.scales == nullptr || ws == nullptr ||
        (c.swa_ring == nullptr && c.swa_chunk == nullptr) ||
        (p.top_k != 0 &&
         (sel == nullptr || c.global == nullptr || c.pages == nullptr || c.page_rows <= 0)))
        return cudaErrorInvalidValue;
    const PackedInputs in{static_cast<const bf16*>(q), sp, sel, rot};
    const i32t spc = (kSwa + p.top_k + kSplit - 1) / kSplit;
    auto* fw = static_cast<float*>(ws);
    return p.top_k != 0 ? run_packed<true>(in, sk, out, p, fw, spc, s)
                        : run_packed<false>(in, sk, out, p, fw, spc, s);
}
cudaError_t attention_rotary_rows(const int32_t* pos, const float* freq, float* rot, int32_t n,
                                  cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || freq == nullptr || rot == nullptr)
        return cudaErrorInvalidValue;
    constexpr i32t rpb = kThreads / (kRotary / 2);
    rotary_rows_kernel<<<((n - 1) / rpb) + 1, kThreads, 0, s>>>(pos, freq, rot, n);
    return cudaGetLastError();
}
int32_t fused_sparse_prefill_shared_kv_limit() {
    return 1048576;
}
cudaError_t gather_sparse_prefill(PrefillCache c, void* kv, cudaStream_t s) {
    const auto& f = c.first;
    const int n = c.global_rows + (c.window_end - f.swa_first);
    if (kv == nullptr || f.swa_first < 0 || c.window_end < f.swa_first || f.swa_chunk_first < 0 ||
        c.global_rows < 0 || n <= 0 || n > fused_sparse_prefill_shared_kv_limit())
        return cudaErrorInvalidValue;
    c.first.global_visible = c.global_rows;
    gather_prefill<<<(n + kRpb - 1) / kRpb, kThreads, 0, s>>>(c, static_cast<uint4*>(kv), n);
    return cudaGetLastError();
}
size_t fast_sparse_prefill_workspace(int32_t n) {
    return n > 0 && n <= 4096 ? padded_rows(n) * (kTop + 1) * sizeof(int32_t) : 0;
}
cudaError_t fast_sparse_prefill(PrefillBatch b, void* ws, cudaStream_t s) {
    if (fast_sparse_prefill_workspace(b.rows) == 0 || b.scale != kFastScale || b.kv_rows <= 0 ||
        b.top_k < 0 || b.top_k > max_index_topk || b.query == nullptr || ws == nullptr)
        return cudaErrorInvalidValue;
    const auto sc = scratch_at(ws, b.rows);
    prepare_prefill<<<b.rows, kThreads, 0, s>>>(b, sc);
    const auto st = cudaGetLastError();
    return st != cudaSuccess ? st : launch_mega_prefill({b, sc.indices, sc.lengths, kTop, s});
}
size_t compact_sparse_prefill_workspace(int32_t n) {
    return n > 0 && n <= compact_sparse_prefill_tile_limit
               ? fast_sparse_prefill_workspace(n) +
                     (as<size_t>(compact_slots(n, max_index_topk)) * sizeof(ull))
               : 0;
}
cudaError_t compact_sparse_prefill(PrefillBatch b, PrefillCache c, void* ws, cudaStream_t s) {
    if (compact_sparse_prefill_workspace(b.rows) == 0 || b.scale != kFastScale || b.top_k <= 0 ||
        b.top_k > max_index_topk || b.query == nullptr || ws == nullptr || c.physical_pages <= 0 ||
        c.source.page_rows <= 0)
        return cudaErrorInvalidValue;
    const auto sc = scratch_at(ws, b.rows);
    const auto slots = compact_slots(b.rows, b.top_k);
    auto* addrs =
        reinterpret_cast<ull*>(static_cast<u8*>(ws) + fast_sparse_prefill_workspace(b.rows));
    auto st = cudaMemsetAsync(addrs, 0, slots * sizeof(*addrs), s);
    if (st == cudaSuccess)
        prepare_compact_prefill<<<b.rows, kThreads, 0, s>>>(b, c, sc, addrs,
                                                            as<unsigned>(slots - 1)),
            st = cudaGetLastError();
    if (st == cudaSuccess)
        gather_compact_prefill<<<std::max(1, slots / 128), kThreads, 0, s>>>(
            addrs, static_cast<uint4*>(b.kv), slots),
            st = cudaGetLastError();
    if (st != cudaSuccess)
        return st;
    b.kv_rows = slots;
    return launch_mega_prefill({b, sc.indices, sc.lengths, kTop, s});
}
uint64_t retained_sparse_workspace(int32_t n) {
    return retained_ok(n) ? (as<size_t>(kMaxRetLanes) * kLaneRecs * swa_row_bytes) +
                                (as<size_t>(n) * (kSwa + max_index_topk) * 4)
                          : 0;
}
cudaError_t retained_sparse_attention(RetainedBatch b, cudaStream_t s) {
    const auto n = b.plan.rows;
    const auto& c = b.plan.cache;
    const bool has_glob = b.plan.top_k != 0;
    if (b.plan.top_k < 0 || b.plan.top_k > max_index_topk || !retained_ok(n) ||
        (has_glob && (b.physical_pages <= 0 || (c.page_rows != 128 && c.page_rows != 256) ||
                      b.physical_pages > INT32_MAX / c.page_rows)))
        return cudaErrorInvalidValue;
    auto* base = static_cast<u8*>(b.workspace);
    auto* wids =
        reinterpret_cast<i32t*>(base + (as<size_t>(kMaxRetLanes) * kLaneRecs * swa_row_bytes));
    const RetScratch sc{base, wids, wids + (as<size_t>(n) * kSwa)};
    prepare_retained<<<n + (kMaxRetLanes * kWinBlks), 256, 0, s>>>(b, sc);
    const auto st = cudaPeekAtLastError();
    return st != cudaSuccess ? st
                             : launch_retained_mla({
                                   b,
                                   sc.win_rec,
                                   sc.win_ids,
                                   sc.glob_ids,
                                   kMaxRetLanes,
                                   kLaneRecs,
                                   s,
                               });
}
}
