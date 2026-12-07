#include "sglang/ops/deepseek_v41.h"
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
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
template <class T> __host__ __device__ constexpr i32t i32(T v) {
    return static_cast<i32t>(v);
}
template <class T> __host__ __device__ constexpr i64t i64(T v) {
    return static_cast<i64t>(v);
}
__device__ __forceinline__ u16 bf_bits(float v) {
    return __bfloat16_as_ushort(__float2bfloat16(v));
}
constexpr i32t kWarps = 4, kWarp = 32, kThreads = kWarps * kWarp, kTile = 16;
constexpr i32t kStride = head_width + 8, kValFrags = head_width / (kWarps * 8);
constexpr i32t kHeads = 64, kGroupHeads = 8, kRotary = 64, kQuant = 32, kSwa = 128, kSplit = 64;
constexpr i32t kPartStride = head_width + 2, kElems = sizeof(uint4) / sizeof(u16);
constexpr i32t kGroups = head_width / kElems;
constexpr u32 kFull = 0xffffffffU;
constexpr float kLog2E = 1.4426950408889634F;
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
    i32t row, head, split, splits;
};
__device__ __forceinline__ uint4 load_a(const u16* data) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(static_cast<u32>(__cvta_generic_to_shared(data)))
                 : "memory");
    return v;
}
template <bool Trans> __device__ __forceinline__ uint2 load_b(const u16* data) {
    uint2 v;
    const auto sm = static_cast<u32>(__cvta_generic_to_shared(data));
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
    const i32t page = c.pages[i64(s.page_offset) + (idx / c.page_rows)];
    return page >= 0
               ? c.global + (((i64(page) * c.page_rows) + (idx % c.page_rows)) * global_row_bytes)
               : nullptr;
}
template <bool Interleaved = false> __device__ void score_tile(AttentionTile& tile, float scale) {
    const i32t warp = i32(threadIdx.x) / kWarp;
    if (warp >= kTile / 8)
        return;
    const i32t lane = i32(threadIdx.x) % kWarp;
    const i32t col = (warp * 8) + ((lane % 4) * 2);
    const i32t head = lane / 4;
    Numerator dot{};
    Numerator first{};
    for (i32t k = 0; k < head_width; k += kTile)
        mma(Interleaved && (k / 64) % 2 == 0 ? first : dot,
            load_a(&tile.query[lane % 16][k + ((lane / 16) * 8)]),
            load_b<false>(&tile.kv[(warp * 8) + (lane % 8)][k + ((lane / 8) % 2 * 8)]));
    for (i32t half = 0; half < 2; ++half)
        for (i32t i = 0; i < 2; ++i) {
            const i32t c = (half * 2) + i;
            tile.scores[head + (half * 8)][col + i] =
                tile.records[col + i] != nullptr ? (first.v[c] + dot.v[c]) * scale : -CUDART_INF_F;
        }
}
__device__ void normalize_tile(AttentionTile& tile) {
    const i32t h = i32(threadIdx.x) / 8;
    const i32t lane = i32(threadIdx.x) % 8;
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
    const i32t lane = i32(threadIdx.x) % kWarp;
    const i32t warp = i32(threadIdx.x) / kWarp;
    const i32t head = lane / 4;
    const float top = tile.retention[head];
    const float bot = tile.retention[head + 8];
    const auto p = load_a(&tile.probs[lane % 16][(i64(lane) / 16) * 8]);
#pragma unroll
    for (i32t i = 0; i < kValFrags; ++i) {
        auto& acc = out[i];
        acc.v[0] *= top, acc.v[1] *= top, acc.v[2] *= bot, acc.v[3] *= bot;
        mma(acc, p, load_b<true>(&tile.kv[lane % 16][i64(warp + (i * kWarps)) * 8]));
    }
}
__device__ unsigned unpack_pair(const __half2& in, float scale) {
    const auto v = __half22float2(in);
    const auto b = static_cast<__nv_bfloat162_raw>(__floats2bfloat162_rn(v.x * scale, v.y * scale));
    return static_cast<unsigned>(b.x) | (static_cast<unsigned>(b.y) << 16U);
}
__device__ uint4 unpack_kv(const u8* rec, i32t grp, bool global) {
    unsigned p[4];
    float s = __uint_as_float(static_cast<u32>(rec[head_width + (grp / 4)]) << 23U);
    if (global) {
        __nv_fp8_e4m3 sc{};
        sc.__x = rec[(head_width / 2) + (grp / 2)], s = static_cast<float>(sc);
    }
    const u64 bits = global ? u64{reinterpret_cast<const u32*>(rec)[grp]}
                            : reinterpret_cast<const u64*>(rec)[grp];
#pragma unroll
    for (u32 i = 0; i < 4; ++i)
        p[i] = unpack_pair(
            global ? __nv_cvt_fp4x2_to_halfraw2(static_cast<u8>(bits >> (i * 8U)), __NV_E2M1)
                   : __nv_cvt_fp8x2_to_halfraw2(static_cast<u16>(bits >> (i * 16U)), __NV_E4M3),
            s);
    return {p[0], p[1], p[2], p[3]};
}
__device__ float* partial_at(float* ws, PackedPart p) {
    return ws + (((((i64(p.row) * p.splits) + p.split) * kHeads) + p.head) * kPartStride);
}
__device__ bool single_swa_prefill(QuerySpan s) {
    return s.attention_phase == SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL &&
           s.swa_end - s.swa_first <= kSplit;
}
__device__ void stage_query(AttentionTile& tile, const bf16* query, const float* trig,
                            bool single_block = false) {
    const i32t t = i32(threadIdx.x);
    if (t < kTile)
        tile.maxima[t] = -CUDART_INF_F, tile.mass[t] = 0.0F;
    for (i32t i = t; i < kTile * kGroups; i += kThreads) {
        const i32t col = (i % kGroups) * kElems;
        auto* out = tile.query[i / kGroups] + col;
        if (trig == nullptr || col < head_width - kRotary) {
            *reinterpret_cast<uint4*>(out) = reinterpret_cast<const uint4*>(query)[i];
        } else {
            const auto* in = query + (i64(i) * kElems);
            const i32t basis = (col - (head_width - kRotary)) / 2;
#pragma unroll
            for (i32t p = 0; p < kElems / 2; ++p) {
                const size_t idx = size_t{static_cast<u32>(p)} * 2;
                const float a = __bfloat162float(in[idx]);
                const float b = __bfloat162float(in[idx + 1]);
                const float c = trig[basis + p];
                const float s = trig[(kRotary / 2) + basis + p];
                out[idx] = bf_bits(single_block ? fmaf(a, c, b * -s) : fmaf(b, -s, a * c));
                out[idx + 1] = bf_bits(fmaf(a, s, b * c));
            }
        }
    }
}
__device__ void stage_kv(AttentionTile& tile, CacheView c, QuerySpan span, const i32t* selected,
                         i32t top, i32t first) {
    const i32t t = i32(threadIdx.x);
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
        *reinterpret_cast<uint4*>(tile.kv[k] + (i64(g) * kElems)) =
            r == nullptr ? uint4{} : unpack_kv(r, g, first + k < top);
    }
    __syncthreads();
}
__global__ void draft_window_kernel(const bf16* query, const float* sink, const QuerySpan* spans,
                                    CacheView cache, bf16* output, float scale) {
    __shared__ AttentionTile tile;
    const i32t row = i32(blockIdx.x);
    const i32t first_head = i32(blockIdx.y) * kTile;
    const i64t off = ((i64(row) * kHeads) + first_head) * head_width;
    const QuerySpan span = spans[row];
    Numerator acc[kValFrags]{};
    stage_query(tile, query + off, nullptr), __syncthreads();
    for (i32t first = 0; first < span.swa_end - span.swa_first; first += kTile)
        stage_kv(tile, cache, span, nullptr, 0, first), score_tile(tile, scale), __syncthreads(),
            normalize_tile(tile), __syncthreads(), accumulate_tile(tile, acc), __syncthreads();
    const i32t lane = i32(threadIdx.x) % kWarp;
    const i32t warp = i32(threadIdx.x) / kWarp;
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
            const i64t hoff = off + (i64(h) * head_width) + col;
            const size_t hv = size_t{static_cast<u32>(half)} * 2;
            output[hoff] = __float2bfloat16(acc[i].v[hv] * norm);
            output[hoff + 1] = __float2bfloat16(acc[i].v[hv + 1] * norm);
        }
    }
}
__device__ void normalize_split(AttentionTile& tile, i32t count, float (&scores)[kTile][kSplit],
                                float log2_scale) {
    const i32t head = i32(threadIdx.x) / 8;
    const i32t lane = i32(threadIdx.x) % 8;
    const i32t width = ((count + kTile - 1) / kTile) * kTile;
    float m = -CUDART_INF_F;
    for (i32t i = lane; i < width; i += 8)
        m = fmaxf(m, scores[head][i]);
    m = shfl_red<true>(m) * (log2_scale != 0.0F ? log2_scale : 1.0F);
    float mass = 0.0F;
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
    const i32t b_row = i32(blockIdx.x);
    const PackedPart part{b_row, i32(blockIdx.y) * kTile, i32(blockIdx.z), i32(gridDim.z)};
    const i32t t = i32(threadIdx.x);
    const QuerySpan span = in.spans[part.row];
    const i32t top = max(0, min(span.global_visible, plan.top_k));
    const i32t begin = part.split * kSplit;
    const i32t end = min(begin + kSplit, top + span.swa_end - span.swa_first);
    if (begin >= end) {
        if (t < kTile)
            partial_at(ws, {part.row, part.head + t, part.split, part.splits})[head_width + 1] =
                0.0F;
        return;
    }
    const i64t off = ((i64(part.row) * kHeads) + part.head) * head_width;
    const i32t* ids = top == 0 ? nullptr : in.selected + (i64(part.row) * plan.top_k);
    Numerator acc[kValFrags]{};
    const bool single = !Mixed && single_swa_prefill(span);
    stage_query(tile, in.query + off, in.rotary + (i64(part.row) * kRotary), single);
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
        auto* out = partial_at(ws, {part.row, part.head + h, part.split, part.splits});
        if (t < 32 && lane % 4 == 0)
            out[head_width] = tile.maxima[h], out[head_width + 1] = tile.mass[h];
#pragma unroll
        for (i32t i = 0; i < kValFrags; ++i) {
            const i32t col = ((warp + (i * kWarps)) * 8) + ((lane % 4) * 2);
            const size_t hv = size_t{static_cast<u32>(half)} * 2;
            out[col] = acc[i].v[hv], out[col + 1] = acc[i].v[hv + 1];
        }
    }
}
__device__ float2 combine_splits(float* ws, float sink, PackedPart p, i32t col) {
    float m = sink;
    for (i32t s = 0; s < p.splits; ++s) {
        const auto* d = partial_at(ws, {p.row, p.head, s, p.splits});
        if (d[head_width + 1] > 0.0F)
            m = fmaxf(m, d[head_width]);
    }
    if (m == -CUDART_INF_F)
        return {0.0F, 0.0F};
    float mass = expf(sink - m);
    float num = 0.0F;
    for (i32t s = 0; s < p.splits; ++s) {
        const auto* d = partial_at(ws, {p.row, p.head, s, p.splits});
        if (d[head_width + 1] > 0.0F) {
            const float ret = expf(d[head_width] - m);
            mass = fmaf(d[head_width + 1], ret, mass), num = fmaf(d[col], ret, num);
        }
    }
    return {num, mass > 0.0F ? __fdividef(1.0F, mass) : 0.0F};
}
template <bool Mixed = false>
__global__ void pack_packed_output(float* ws, const float* sink, PackedInputs in,
                                   SparseAttentionOutput out, i32t splits) {
    constexpr i32t chunks = head_width / kQuant;
    const i32t row = i32(blockIdx.x);
    const i32t t = i32(threadIdx.x);
    const i32t lane = t % kWarp;
    const i32t grp = (i32(blockIdx.y) * kWarps) + (t / kWarp);
    const i32t head = ((grp / (kGroupHeads * chunks)) * kGroupHeads) + (grp % kGroupHeads);
    const i32t col = (((grp / kGroupHeads) % chunks) * kQuant) + lane;
    const PackedPart part{row, head, 0, splits};
    const bool single = !Mixed && single_swa_prefill(in.spans[row]);
    float2 red{0.0F, 0.0F};
    if (single) {
        const auto* d = partial_at(ws, part);
        if (d[head_width + 1] != 0.0F)
            red.x = d[col],
            red.y =
                __fdividef(1.0F, d[head_width + 1] + exp2f((sink[head] * kLog2E) - d[head_width]));
    } else {
        red = combine_splits(ws, sink[head], part, col);
    }
    float number = red.x;
    if (col >= head_width - kRotary) {
        const auto* trig = in.rotary + (i64(row) * kRotary);
        const i32t pair = (col - (head_width - kRotary)) / 2;
        const float other = __shfl_xor_sync(kFull, number, 1);
        const float s = lane % 2 == 0 ? trig[(kRotary / 2) + pair] : -trig[(kRotary / 2) + pair];
        number = single && lane % 2 == 0 ? fmaf(number, trig[pair], other * s)
                                         : fmaf(other, s, number * trig[pair]);
    }
    const float maxv = shfl_red<true, kWarp>(fabsf(number));
    const u32 exp = ((__float_as_uint(fmaxf(maxv * red.y, 1.0e-4F) / 448.0F) - 1U) >> 23U) + 1U;
    const i64t off = (i64(row) * kHeads * chunks) + grp;
    out.values[(off * kQuant) + lane] = __nv_cvt_float_to_fp8(
        number * (red.y * __uint_as_float((254U - exp) << 23U)), __NV_SATFINITE, __NV_E4M3);
    if (lane == 0)
        out.scales[off] = static_cast<u8>(exp);
}
__global__ void rotary_rows_kernel(const i32t* pos, const float* freq, float* out, i32t rows) {
    constexpr i32t pairs = kRotary / 2;
    const i64t i = (i64(blockIdx.x) * kThreads) + threadIdx.x;
    const i64t row = i / pairs;
    if (row < rows) {
        const i32t p = i32(i % pairs);
        auto* c = out + (row * kRotary) + p;
        sincosf(static_cast<float>(pos == nullptr ? row : pos[row]) * freq[p], c + pairs, c);
    }
}
i32t split_count(i32t top_k) {
    return (kSwa + top_k + kSplit - 1) / kSplit;
}
template <bool Mixed>
cudaError_t run_packed(PackedInputs in, const float* sink, SparseAttentionOutput out,
                       SparseAttentionPlan plan, float* ws, i32t splits, cudaStream_t s) {
    sparse_packed_kernel<Mixed>
        <<<dim3(plan.rows, kHeads / kTile, splits), kThreads, 0, s>>>(in, plan, ws);
    const auto st = cudaGetLastError();
    if (st != cudaSuccess)
        return st;
    pack_packed_output<Mixed>
        <<<dim3(plan.rows, kHeads * (head_width / kQuant) / kWarps), kThreads, 0, s>>>(ws, sink, in,
                                                                                       out, splits);
    return cudaGetLastError();
}
}
cudaError_t sparse_attention(const void* query, const float* sink, const QuerySpan* spans,
                             CacheView cache, const int32_t* selected, void* output, int32_t rows,
                             int32_t heads, int32_t top_k, float scale, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || heads != kHeads || top_k != 0 || selected != nullptr || !(scale > 0.0F) ||
        query == nullptr || sink == nullptr || spans == nullptr || output == nullptr ||
        cache.swa_ring == nullptr || cache.swa_chunk == nullptr)
        return cudaErrorInvalidValue;
    draft_window_kernel<<<dim3(rows, kHeads / kTile), kThreads, 0, stream>>>(
        static_cast<const bf16*>(query), sink, spans, cache, static_cast<bf16*>(output), scale);
    return cudaGetLastError();
}
size_t sparse_attention_workspace(int32_t rows, int32_t top_k) {
    return rows > 0 && top_k >= 0 && top_k <= max_index_topk
               ? static_cast<size_t>(rows) * split_count(top_k) * kHeads * kPartStride *
                     sizeof(float)
               : 0;
}
cudaError_t sparse_attention_mxfp8(const void* query, const float* sink, const QuerySpan* spans,
                                   const int32_t* selected, const float* rotary,
                                   SparseAttentionOutput output, SparseAttentionPlan plan,
                                   void* workspace, cudaStream_t stream) {
    if (plan.rows == 0)
        return cudaSuccess;
    const auto& c = plan.cache;
    if (sparse_attention_workspace(plan.rows, plan.top_k) == 0 || !(plan.scale > 0.0F) ||
        query == nullptr || sink == nullptr || spans == nullptr || rotary == nullptr ||
        output.values == nullptr || output.scales == nullptr || workspace == nullptr ||
        (c.swa_ring == nullptr && c.swa_chunk == nullptr) ||
        (plan.top_k != 0 &&
         (selected == nullptr || c.global == nullptr || c.pages == nullptr || c.page_rows <= 0)))
        return cudaErrorInvalidValue;
    const PackedInputs in{static_cast<const bf16*>(query), spans, selected, rotary};
    const i32t splits = split_count(plan.top_k);
    auto* ws = static_cast<float*>(workspace);
    return plan.top_k != 0 ? run_packed<true>(in, sink, output, plan, ws, splits, stream)
                           : run_packed<false>(in, sink, output, plan, ws, splits, stream);
}
cudaError_t attention_rotary_rows(const int32_t* pos, const float* inv_freq, float* rotary,
                                  int32_t rows, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || inv_freq == nullptr || rotary == nullptr)
        return cudaErrorInvalidValue;
    constexpr int32_t rpb = kThreads / (kRotary / 2);
    rotary_rows_kernel<<<((rows - 1) / rpb) + 1, kThreads, 0, stream>>>(pos, inv_freq, rotary,
                                                                        rows);
    return cudaGetLastError();
}
}
