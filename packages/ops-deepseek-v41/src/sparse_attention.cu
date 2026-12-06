#include "sglang/ops/deepseek_v41.h"
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
namespace sglang::deepseek_v41 {
namespace {
constexpr int32_t kWarps = 4;
constexpr int32_t kWarp = 32;
constexpr int32_t kThreads = kWarps * kWarp;
constexpr int32_t kTile = 16;
constexpr int32_t kStride = head_width + 8;
constexpr int32_t kValFrags = head_width / (kWarps * 8);
constexpr int32_t kHeads = 64;
constexpr int32_t kGroupHeads = 8;
constexpr int32_t kRotary = 64;
constexpr int32_t kQuant = 32;
constexpr int32_t kSwa = 128;
constexpr int32_t kSplit = 64;
constexpr int32_t kPartStride = head_width + 2;
constexpr uint32_t kFull = 0xffffffffU;
constexpr float kLog2E = 1.4426950408889634F;
struct AttentionTile {
    alignas(32) uint16_t query[kTile][kStride];
    alignas(32) uint16_t kv[kTile][kStride];
    alignas(32) uint16_t probs[kTile][kTile];
    float scores[kTile][kTile];
    float maxima[kTile];
    float mass[kTile];
    float retention[kTile];
    const uint8_t* records[kTile];
};
struct Numerator {
    float v[4];
};
__device__ __forceinline__ uint4 load_a(const uint16_t* data) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(data)))
                 : "memory");
    return v;
}
template <bool Trans> __device__ __forceinline__ uint2 load_b(const uint16_t* data) {
    uint2 v;
    const auto sm = static_cast<uint32_t>(__cvta_generic_to_shared(data));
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
__device__ const uint8_t* window_rec(CacheView c, QuerySpan s, int32_t pos) {
    return pos >= s.swa_chunk_first
               ? c.swa_chunk + ((s.swa_chunk_base + pos - s.swa_chunk_first) * swa_row_bytes)
               : c.swa_ring + ((s.swa_ring_base + (pos % s.swa_ring_rows)) * swa_row_bytes);
}
__device__ const uint8_t* global_rec(CacheView c, QuerySpan s, int32_t idx) {
    if (idx < 0 || idx >= s.global_visible)
        return nullptr;
    const int32_t page = c.pages[static_cast<int64_t>(s.page_offset) + (idx / c.page_rows)];
    return page >= 0
               ? c.global + (((static_cast<int64_t>(page) * c.page_rows) + (idx % c.page_rows)) *
                             global_row_bytes)
               : nullptr;
}
template <bool Interleaved = false> __device__ void score_tile(AttentionTile& tile, float scale) {
    const int32_t warp = static_cast<int32_t>(threadIdx.x) / kWarp;
    if (warp >= kTile / 8)
        return;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % kWarp;
    const int32_t col = (warp * 8) + ((lane % 4) * 2);
    const int32_t head = lane / 4;
    Numerator dot{};
    Numerator first{};
    for (int32_t k = 0; k < head_width; k += kTile) {
        const auto q = load_a(&tile.query[lane % 16][k + ((lane / 16) * 8)]);
        const auto kv = load_b<false>(&tile.kv[(warp * 8) + (lane % 8)][k + ((lane / 8) % 2 * 8)]);
        mma(Interleaved && (k / 64) % 2 == 0 ? first : dot, q, kv);
    }
    for (int32_t half = 0; half < 2; ++half) {
        for (int32_t i = 0; i < 2; ++i) {
            const int32_t c = (half * 2) + i;
            const int32_t key = col + i;
            tile.scores[head + (half * 8)][key] =
                tile.records[key] != nullptr ? (first.v[c] + dot.v[c]) * scale : -CUDART_INF_F;
        }
    }
}
__device__ void normalize_tile(AttentionTile& tile) {
    const int32_t h = static_cast<int32_t>(threadIdx.x) / 8;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % 8;
    const int32_t col = lane * 2;
    const float a = tile.scores[h][col];
    const float b = tile.scores[h][col + 1];
    const float prior = tile.maxima[h];
    float m = fmaxf(prior, fmaxf(a, b));
    for (int32_t d = 4; d > 0; d /= 2)
        m = fmaxf(m, __shfl_xor_sync(kFull, m, d, 8));
    const float u = m == -CUDART_INF_F ? 0.0F : expf(a - m);
    const float v = m == -CUDART_INF_F ? 0.0F : expf(b - m);
    tile.probs[h][col] = __bfloat16_as_ushort(__float2bfloat16(u));
    tile.probs[h][col + 1] = __bfloat16_as_ushort(__float2bfloat16(v));
    float mass = u + v;
    for (int32_t d = 4; d > 0; d /= 2)
        mass += __shfl_xor_sync(kFull, mass, d, 8);
    if (lane == 0) {
        const float ret = prior == m ? 1.0F : expf(prior - m);
        tile.maxima[h] = m;
        tile.retention[h] = ret;
        tile.mass[h] = fmaf(tile.mass[h], ret, mass);
    }
}
__device__ void accumulate_tile(const AttentionTile& tile, Numerator (&output)[kValFrags]) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % kWarp;
    const int32_t warp = static_cast<int32_t>(threadIdx.x) / kWarp;
    const int32_t head = lane / 4;
    const float top = tile.retention[head];
    const float bot = tile.retention[head + 8];
    const auto p = load_a(&tile.probs[lane % 16][(static_cast<int64_t>(lane) / 16) * 8]);
#pragma unroll
    for (int32_t i = 0; i < kValFrags; ++i) {
        const auto v =
            load_b<true>(&tile.kv[lane % 16][static_cast<int64_t>(warp + (i * kWarps)) * 8]);
        auto& acc = output[i];
        acc.v[0] *= top;
        acc.v[1] *= top;
        acc.v[2] *= bot;
        acc.v[3] *= bot;
        mma(acc, p, v);
    }
}
__device__ unsigned unpack_pair(const __half2& in, float scale) {
    const auto v = __half22float2(in);
    const auto b = static_cast<__nv_bfloat162_raw>(__floats2bfloat162_rn(v.x * scale, v.y * scale));
    return static_cast<unsigned>(b.x) | (static_cast<unsigned>(b.y) << 16U);
}
__device__ uint4 unpack_kv(const uint8_t* rec, int32_t grp, bool global) {
    if (global) {
        const auto bits = reinterpret_cast<const uint32_t*>(rec)[grp];
        __nv_fp8_e4m3 sc{};
        sc.__x = rec[(head_width / 2) + (grp / 2)];
        const auto s = static_cast<float>(sc);
        return {
            unpack_pair(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(bits), __NV_E2M1), s),
            unpack_pair(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(bits >> 8U), __NV_E2M1), s),
            unpack_pair(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(bits >> 16U), __NV_E2M1),
                        s),
            unpack_pair(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(bits >> 24U), __NV_E2M1),
                        s),
        };
    }
    const auto bits = reinterpret_cast<const uint2*>(rec)[grp];
    const float s = __uint_as_float(static_cast<uint32_t>(rec[head_width + (grp / 4)]) << 23U);
    return {
        unpack_pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(bits.x), __NV_E4M3), s),
        unpack_pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(bits.x >> 16U), __NV_E4M3), s),
        unpack_pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(bits.y), __NV_E4M3), s),
        unpack_pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(bits.y >> 16U), __NV_E4M3), s),
    };
}
struct PackedInputs {
    const __nv_bfloat16* query;
    const QuerySpan* spans;
    const int32_t* selected;
    const float* rotary;
};
struct PackedPart {
    int32_t row;
    int32_t head;
    int32_t split;
    int32_t splits;
};
__device__ float* partial_at(float* ws, PackedPart p) {
    return ws + (((((static_cast<int64_t>(p.row) * p.splits) + p.split) * kHeads) + p.head) *
                 kPartStride);
}
__device__ bool single_swa_prefill(QuerySpan s) {
    return s.attention_phase == SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL &&
           s.swa_end - s.swa_first <= kSplit;
}
__device__ void stage_query(AttentionTile& tile, const __nv_bfloat16* query, const float* trig,
                            bool single_block = false) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    if (t < kTile) {
        tile.maxima[t] = -CUDART_INF_F;
        tile.mass[t] = 0.0F;
    }
    constexpr int32_t elems = sizeof(uint4) / sizeof(uint16_t);
    constexpr int32_t chunk = head_width / elems;
    for (int32_t i = t; i < kTile * chunk; i += kThreads) {
        const int32_t col = (i % chunk) * elems;
        auto* out = tile.query[i / chunk] + col;
        if (trig == nullptr || col < head_width - kRotary) {
            *reinterpret_cast<uint4*>(out) = reinterpret_cast<const uint4*>(query)[i];
        } else {
            const auto* in = query + (static_cast<int64_t>(i) * elems);
            const int32_t basis = (col - (head_width - kRotary)) / 2;
#pragma unroll
            for (int32_t p = 0; p < elems / 2; ++p) {
                const auto p2 = static_cast<int64_t>(p) * 2;
                const float a = __bfloat162float(in[p2]);
                const float b = __bfloat162float(in[p2 + 1]);
                const float c = trig[basis + p];
                const float s = trig[(kRotary / 2) + basis + p];
                out[p2] = __bfloat16_as_ushort(
                    __float2bfloat16(single_block ? fmaf(a, c, b * -s) : fmaf(b, -s, a * c)));
                out[p2 + 1] = __bfloat16_as_ushort(__float2bfloat16(fmaf(a, s, b * c)));
            }
        }
    }
}
__device__ void stage_kv(AttentionTile& tile, CacheView cache, QuerySpan span,
                         const int32_t* selected, int32_t top, int32_t first) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    if (t < kTile) {
        const int32_t key = first + t;
        if (key < top)
            tile.records[t] = global_rec(cache, span, selected[key]);
        else if (key < top + span.swa_end - span.swa_first)
            tile.records[t] = window_rec(cache, span, span.swa_first + key - top);
        else
            tile.records[t] = nullptr;
    }
    __syncthreads();
    constexpr int32_t elems = sizeof(uint4) / sizeof(uint16_t);
    constexpr int32_t groups = head_width / elems;
    for (int32_t i = t; i < kTile * groups; i += kThreads) {
        const int32_t k = i / groups;
        const int32_t g = i % groups;
        const auto* r = tile.records[k];
        *reinterpret_cast<uint4*>(tile.kv[k] + (static_cast<int64_t>(g) * elems)) =
            r == nullptr ? uint4{} : unpack_kv(r, g, first + k < top);
    }
    __syncthreads();
}
__global__ void draft_window_kernel(const __nv_bfloat16* query, const float* sink,
                                    const QuerySpan* spans, CacheView cache, __nv_bfloat16* output,
                                    float scale) {
    __shared__ AttentionTile tile;
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto first_head = static_cast<int32_t>(blockIdx.y) * kTile;
    const int64_t off = ((static_cast<int64_t>(row) * kHeads) + first_head) * head_width;
    const QuerySpan span = spans[row];
    const int32_t count = span.swa_end - span.swa_first;
    Numerator acc[kValFrags]{};
    stage_query(tile, query + off, nullptr);
    __syncthreads();
    for (int32_t first = 0; first < count; first += kTile) {
        stage_kv(tile, cache, span, nullptr, 0, first);
        score_tile(tile, scale);
        __syncthreads();
        normalize_tile(tile);
        __syncthreads();
        accumulate_tile(tile, acc);
        __syncthreads();
    }
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % kWarp;
    const int32_t warp = static_cast<int32_t>(threadIdx.x) / kWarp;
    for (int32_t half = 0; half < 2; ++half) {
        const int32_t h = (lane / 4) + (half * 8);
        const float sv = sink[first_head + h];
        const float m = fmaxf(tile.maxima[h], sv);
        const float ret = tile.mass[h] > 0.0F ? expf(tile.maxima[h] - m) : 0.0F;
        const float tot = fmaf(tile.mass[h], ret, m == -CUDART_INF_F ? 0.0F : expf(sv - m));
        const float norm = tot > 0.0F ? ret / tot : 0.0F;
#pragma unroll
        for (int32_t i = 0; i < kValFrags; ++i) {
            const int32_t col = ((warp + (i * kWarps)) * 8) + ((lane % 4) * 2);
            const int64_t c = static_cast<int64_t>(half) * 2;
            const auto hoff = off + (static_cast<int64_t>(h) * head_width) + col;
            output[hoff] = __float2bfloat16(acc[i].v[c] * norm);
            output[hoff + 1] = __float2bfloat16(acc[i].v[c + 1] * norm);
        }
    }
}
__device__ void normalize_split(AttentionTile& tile, int32_t count, float (&scores)[kTile][kSplit],
                                float log2_scale) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t head = t / 8;
    const int32_t lane = t % 8;
    const int32_t width = ((count + kTile - 1) / kTile) * kTile;
    float m = -CUDART_INF_F;
    for (int32_t i = lane; i < width; i += 8)
        m = fmaxf(m, scores[head][i]);
    for (int32_t d = 4; d > 0; d /= 2)
        m = fmaxf(m, __shfl_xor_sync(kFull, m, d, 8));
    if (log2_scale != 0.0F)
        m *= log2_scale;
    float mass = 0.0F;
    for (int32_t i = lane; i < width; i += 8) {
        const float sc = scores[head][i];
        float v = 0.0F;
        if (m != -CUDART_INF_F)
            v = log2_scale != 0.0F ? exp2f(fmaf(sc, log2_scale, -m)) : expf(sc - m);
        scores[head][i] = v;
        mass += v;
    }
    for (int32_t d = 4; d > 0; d /= 2)
        mass += __shfl_xor_sync(kFull, mass, d, 8);
    if (lane == 0) {
        tile.maxima[head] = m;
        tile.mass[head] = mass;
        tile.retention[head] = 1.0F;
    }
}
template <bool Mixed>
__global__ void sparse_packed_kernel(PackedInputs in, SparseAttentionPlan plan, float* ws) {
    __shared__ AttentionTile tile;
    __shared__ float scores[kTile][kSplit];
    const PackedPart part{
        static_cast<int32_t>(blockIdx.x),
        static_cast<int32_t>(blockIdx.y) * kTile,
        static_cast<int32_t>(blockIdx.z),
        static_cast<int32_t>(gridDim.z),
    };
    const auto t = static_cast<int32_t>(threadIdx.x);
    const QuerySpan span = in.spans[part.row];
    const auto top = max(0, min(span.global_visible, plan.top_k));
    const auto begin = part.split * kSplit;
    const auto end = min(begin + kSplit, top + span.swa_end - span.swa_first);
    if (begin >= end) {
        if (t < kTile) {
            auto loc = part;
            loc.head += t;
            partial_at(ws, loc)[head_width + 1] = 0.0F;
        }
        return;
    }
    const auto off = ((static_cast<int64_t>(part.row) * kHeads) + part.head) * head_width;
    const auto* ids =
        top == 0 ? nullptr : in.selected + (static_cast<int64_t>(part.row) * plan.top_k);
    const auto* trig = in.rotary + (static_cast<int64_t>(part.row) * kRotary);
    Numerator acc[kValFrags]{};
    const bool single = !Mixed && single_swa_prefill(span);
    stage_query(tile, in.query + off, trig, single);
    __syncthreads();
    for (int32_t first = begin; first < end; first += kTile) {
        stage_kv(tile, plan.cache, span, ids, top, first);
        single ? score_tile<true>(tile, 1.0F) : score_tile(tile, plan.scale);
        __syncthreads();
        for (int32_t i = t; i < kTile * kTile; i += kThreads)
            scores[i / kTile][first - begin + (i % kTile)] = tile.scores[i / kTile][i % kTile];
        __syncthreads();
    }
    normalize_split(tile, end - begin, scores, single ? plan.scale * kLog2E : 0.0F);
    __syncthreads();
    for (int32_t first = begin; first < end; first += kTile) {
        if (end - begin > kTile)
            stage_kv(tile, plan.cache, span, ids, top, first);
        for (int32_t i = t; i < kTile * kTile; i += kThreads)
            tile.probs[i / kTile][i % kTile] = __bfloat16_as_ushort(
                __float2bfloat16(scores[i / kTile][first - begin + (i % kTile)]));
        __syncthreads();
        accumulate_tile(tile, acc);
    }
    const int32_t lane = t % kWarp;
    const int32_t warp = t / kWarp;
#pragma unroll
    for (int32_t half = 0; half < 2; ++half) {
        const int32_t h = (lane / 4) + (half * 8);
        auto loc = part;
        loc.head += h;
        auto* out = partial_at(ws, loc);
        if (t < 32 && lane % 4 == 0) {
            out[head_width] = tile.maxima[h];
            out[head_width + 1] = tile.mass[h];
        }
#pragma unroll
        for (int32_t i = 0; i < kValFrags; ++i) {
            const int32_t col = ((warp + (i * kWarps)) * 8) + ((lane % 4) * 2);
            const int64_t c = static_cast<int64_t>(half) * 2;
            out[col] = acc[i].v[c];
            out[col + 1] = acc[i].v[c + 1];
        }
    }
}
struct PackReduction {
    float number = 0.0F;
    float factor = 0.0F;
};
struct PackMeta {
    const float* sink;
    const float* rotary;
};
__device__ PackReduction combine_splits(float* ws, float sink, PackedPart part, int32_t col) {
    float m = sink;
    for (int32_t s = 0; s < part.splits; ++s) {
        part.split = s;
        const auto* d = partial_at(ws, part);
        if (d[head_width + 1] > 0.0F)
            m = fmaxf(m, d[head_width]);
    }
    if (m == -CUDART_INF_F)
        return {};
    float mass = expf(sink - m);
    float number = 0.0F;
    for (int32_t s = 0; s < part.splits; ++s) {
        part.split = s;
        const auto* d = partial_at(ws, part);
        if (d[head_width + 1] > 0.0F) {
            const float ret = expf(d[head_width] - m);
            mass = fmaf(d[head_width + 1], ret, mass);
            number = fmaf(d[col], ret, number);
        }
    }
    return {number, mass > 0.0F ? __fdividef(1.0F, mass) : 0.0F};
}
template <bool Mixed = false>
__global__ void pack_packed_output(float* ws, PackMeta meta, const QuerySpan* spans,
                                   SparseAttentionOutput out, int32_t splits) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto t = static_cast<int32_t>(threadIdx.x);
    constexpr int32_t chunks = head_width / kQuant;
    const int32_t grp = (static_cast<int32_t>(blockIdx.y) * kWarps) + (t / kWarp);
    const int32_t lane = t % kWarp;
    const int32_t head = ((grp / (kGroupHeads * chunks)) * kGroupHeads) + (grp % kGroupHeads);
    const int32_t col = (((grp / kGroupHeads) % chunks) * kQuant) + lane;
    PackedPart part{row, head, 0, splits};
    const bool single = !Mixed && single_swa_prefill(spans[row]);
    PackReduction red{};
    if (single) {
        const auto* d = partial_at(ws, part);
        if (d[head_width + 1] != 0.0F) {
            red.number = d[col];
            red.factor = __fdividef(1.0F, d[head_width + 1] +
                                              exp2f((meta.sink[head] * kLog2E) - d[head_width]));
        }
    } else {
        red = combine_splits(ws, meta.sink[head], part, col);
    }
    float number = red.number;
    const float factor = red.factor;
    if (col >= head_width - kRotary) {
        const auto* trig = meta.rotary + (static_cast<int64_t>(row) * kRotary);
        const int32_t pair = (col - (head_width - kRotary)) / 2;
        const float other = __shfl_xor_sync(kFull, number, 1);
        const float s = lane % 2 == 0 ? trig[(kRotary / 2) + pair] : -trig[(kRotary / 2) + pair];
        number = single && lane % 2 == 0 ? fmaf(number, trig[pair], other * s)
                                         : fmaf(other, s, number * trig[pair]);
    }
    float maxv = fabsf(number);
    for (int32_t d = kWarp / 2; d > 0; d /= 2)
        maxv = fmaxf(maxv, __shfl_xor_sync(kFull, maxv, d));
    const uint32_t exp =
        ((__float_as_uint(fmaxf(maxv * factor, 1.0e-4F) / 448.0F) - 1U) >> 23U) + 1U;
    const auto off = (static_cast<int64_t>(row) * kHeads * chunks) + grp;
    out.values[(off * kQuant) + lane] = __nv_cvt_float_to_fp8(
        number * (factor * __uint_as_float((254U - exp) << 23U)), __NV_SATFINITE, __NV_E4M3);
    if (lane == 0)
        out.scales[off] = static_cast<uint8_t>(exp);
}
__global__ void rotary_rows_kernel(const int32_t* pos, const float* freq, float* out,
                                   int32_t rows) {
    constexpr int32_t pairs = kRotary / 2;
    const auto i = (static_cast<int64_t>(blockIdx.x) * kThreads) + threadIdx.x;
    const int64_t row = i / pairs;
    if (row < rows) {
        const auto p = static_cast<int32_t>(i % pairs);
        auto* c = out + (row * kRotary) + p;
        sincosf(static_cast<float>(pos == nullptr ? row : pos[row]) * freq[p], c + pairs, c);
    }
}
int32_t split_count(int32_t top_k) {
    return (kSwa + top_k + kSplit - 1) / kSplit;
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
        static_cast<const __nv_bfloat16*>(query), sink, spans, cache,
        static_cast<__nv_bfloat16*>(output), scale);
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
    const int32_t splits = split_count(plan.top_k);
    auto* ws = static_cast<float*>(workspace);
    const PackedInputs in{static_cast<const __nv_bfloat16*>(query), spans, selected, rotary};
    const dim3 grid(plan.rows, kHeads / kTile, splits);
    if (plan.top_k != 0)
        sparse_packed_kernel<true><<<grid, kThreads, 0, stream>>>(in, plan, ws);
    else
        sparse_packed_kernel<false><<<grid, kThreads, 0, stream>>>(in, plan, ws);
    if (const auto st = cudaGetLastError(); st != cudaSuccess)
        return st;
    const dim3 og(plan.rows, kHeads * (head_width / kQuant) / kWarps);
    const PackMeta meta{sink, rotary};
    if (plan.top_k != 0)
        pack_packed_output<true><<<og, kThreads, 0, stream>>>(ws, meta, spans, output, splits);
    else
        pack_packed_output<<<og, kThreads, 0, stream>>>(ws, meta, spans, output, splits);
    return cudaGetLastError();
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
