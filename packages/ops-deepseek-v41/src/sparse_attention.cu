#include "sglang/ops/deepseek_v41.h"

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <math_constants.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int32_t warps = 4;
constexpr int32_t warp_width = 32;
constexpr int32_t threads = warps * warp_width;
constexpr int32_t tile_size = 16;
constexpr int32_t stride = head_width + 8;
constexpr int32_t value_fragments = head_width / (warps * 8);
constexpr int32_t packed_heads = 64;
constexpr int32_t group_heads = 8;
constexpr int32_t rotary_width = 64;
constexpr int32_t quant_width = 32;
constexpr int32_t swa_width = 128;
constexpr int32_t split_width = 64;
constexpr int32_t partial_stride = head_width + 2;
constexpr uint32_t full_warp = 0xffffffffU;

struct AttentionTile {
    alignas(32) uint16_t query[tile_size][stride];
    alignas(32) uint16_t kv[tile_size][stride];
    alignas(32) uint16_t probabilities[tile_size][tile_size];
    float scores[tile_size][tile_size];
    float maxima[tile_size];
    float mass[tile_size];
    float retention[tile_size];
    const uint8_t* records[tile_size];
};

struct Numerator {
    float values[4];
};

__device__ __forceinline__ uint4 load_a(const uint16_t* data) {
    uint4 value;
    const auto shared = static_cast<uint32_t>(__cvta_generic_to_shared(data));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "r"(shared)
                 : "memory");
    return value;
}

template <bool transpose> __device__ __forceinline__ uint2 load_b(const uint16_t* data) {
    uint2 value;
    const auto shared = static_cast<uint32_t>(__cvta_generic_to_shared(data));
    if constexpr (transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(value.x), "=r"(value.y)
                     : "r"(shared)
                     : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(value.x), "=r"(value.y)
                     : "r"(shared)
                     : "memory");
    }
    return value;
}

__device__ __forceinline__ void mma(Numerator& sum, uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum.values[0]), "+f"(sum.values[1]), "+f"(sum.values[2]), "+f"(sum.values[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ float decode_e4m3(uint8_t bits) {
    __nv_fp8_e4m3 value{};
    value.__x = bits;
    return static_cast<float>(value);
}

__device__ uint16_t cache_value(const uint8_t* record, int32_t column, bool is_global) {
    float value = NAN;
    if (is_global) {
        constexpr float fp4[] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
        const auto code = static_cast<uint32_t>(record[column / 2]) >> (4U * (column % 2U));
        const float magnitude =
            fp4[code & 7U] * decode_e4m3(record[(head_width / 2) + (column / 16)]);
        value = (code & 8U) == 0 ? magnitude : -magnitude;
    } else {
        const uint32_t scale = record[head_width + (column / 32)];
        value = decode_e4m3(record[column]) * __uint_as_float(scale << 23);
    }
    return __bfloat16_as_ushort(__float2bfloat16(value));
}

__device__ const uint8_t* window_record(CacheView cache, QuerySpan span, int32_t position) {
    if (position >= span.swa_chunk_first) {
        return cache.swa_chunk +
               ((span.swa_chunk_base + position - span.swa_chunk_first) * swa_row_bytes);
    }
    return cache.swa_ring +
           ((span.swa_ring_base + (position % span.swa_ring_rows)) * swa_row_bytes);
}

__device__ const uint8_t* global_record(CacheView cache, QuerySpan span, int32_t index) {
    if (index < 0 || index >= span.global_visible) {
        return nullptr;
    }
    const int32_t page =
        cache.pages[static_cast<int64_t>(span.page_offset) + (index / cache.page_rows)];
    return page >= 0
               ? cache.global +
                     (((static_cast<int64_t>(page) * cache.page_rows) + (index % cache.page_rows)) *
                      global_row_bytes)
               : nullptr;
}

__device__ void stage_query(AttentionTile& tile, const __nv_bfloat16* query, int32_t heads) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    if (t < tile_size) {
        tile.maxima[t] = -CUDART_INF_F;
        tile.mass[t] = 0.0F;
    }
    for (int32_t i = t; i < tile_size * head_width; i += threads) {
        const int32_t h = i / head_width;
        tile.query[h][i % head_width] = h < heads ? __bfloat16_as_ushort(query[i]) : 0;
    }
}

__device__ void stage_kv(AttentionTile& tile, CacheView cache, QuerySpan span,
                         const int32_t* selected, int32_t top_k, int32_t first) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t window = span.swa_end - span.swa_first;
    if (t < tile_size) {
        const int32_t pos = first + t;
        const uint8_t* record = nullptr;
        if (pos < window) {
            record = window_record(cache, span, span.swa_first + pos);
        } else if (pos - window < top_k) {
            record = global_record(cache, span, selected[pos - window]);
        }
        tile.records[t] = record;
    }
    __syncthreads();
    for (int32_t i = t; i < tile_size * head_width; i += threads) {
        const int32_t key = i / head_width;
        const int32_t col = i % head_width;
        const auto* record = tile.records[key];
        tile.kv[key][col] = record != nullptr ? cache_value(record, col, first + key >= window) : 0;
    }
    __syncthreads();
}

enum class ScoreOrder { sequential, contiguous, interleaved };

template <ScoreOrder order = ScoreOrder::sequential>
__device__ void score_tile(AttentionTile& tile, float scale) {
    const int32_t warp = static_cast<int32_t>(threadIdx.x) / warp_width;
    if (warp >= tile_size / 8) {
        return;
    }
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % warp_width;
    const int32_t column = (warp * 8) + ((lane % 4) * 2);
    const int32_t head = lane / 4;
    Numerator dot{};
    Numerator first_half{};
    for (int32_t k = 0; k < head_width; k += tile_size) {
        if constexpr (order == ScoreOrder::contiguous) {
            if (k == head_width / 2) {
                first_half = dot;
                dot = Numerator{};
            }
        }
        const auto q = load_a(&tile.query[lane % 16][k + ((lane / 16) * 8)]);
        const auto kv = load_b<false>(&tile.kv[(warp * 8) + (lane % 8)][k + ((lane / 8) % 2 * 8)]);
        if constexpr (order == ScoreOrder::interleaved) {
            constexpr int32_t score_rail_width = 64;
            auto& rail = (k / score_rail_width) % 2 == 0 ? first_half : dot;
            mma(rail, q, kv);
        } else {
            mma(dot, q, kv);
        }
    }
    for (int32_t half = 0; half < 2; ++half) {
        for (int32_t i = 0; i < 2; ++i) {
            const int32_t component = (half * 2) + i;
            const float score = first_half.values[component] + dot.values[component];
            const int32_t key = column + i;
            tile.scores[head + (half * 8)][key] =
                tile.records[key] != nullptr ? score * scale : -CUDART_INF_F;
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
    float maximum = fmaxf(prior, fmaxf(a, b));
    for (int32_t delta = 4; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, delta, 8));
    }
    const float u = maximum == -CUDART_INF_F ? 0.0F : expf(a - maximum);
    const float v = maximum == -CUDART_INF_F ? 0.0F : expf(b - maximum);
    tile.probabilities[h][col] = __bfloat16_as_ushort(__float2bfloat16(u));
    tile.probabilities[h][col + 1] = __bfloat16_as_ushort(__float2bfloat16(v));
    float mass = u + v;
    for (int32_t delta = 4; delta > 0; delta /= 2) {
        mass += __shfl_xor_sync(0xffffffffU, mass, delta, 8);
    }
    if (lane == 0) {
        const float retained = prior == maximum ? 1.0F : expf(prior - maximum);
        tile.maxima[h] = maximum;
        tile.retention[h] = retained;
        tile.mass[h] = fmaf(tile.mass[h], retained, mass);
    }
}

__device__ void accumulate_tile(const AttentionTile& tile, Numerator (&output)[value_fragments]) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % warp_width;
    const int32_t warp = static_cast<int32_t>(threadIdx.x) / warp_width;
    const int32_t head = lane / 4;
    const float top = tile.retention[head];
    const float bottom = tile.retention[head + 8];
    const int64_t probability_column = (static_cast<int64_t>(lane) / 16) * 8;
    const auto p = load_a(&tile.probabilities[lane % 16][probability_column]);
#pragma unroll
    for (int32_t i = 0; i < value_fragments; ++i) {
        const int32_t col = (warp + (i * warps)) * 8;
        const auto v = load_b<true>(&tile.kv[lane % 16][col]);
        auto& acc = output[i];
        acc.values[0] *= top;
        acc.values[1] *= top;
        acc.values[2] *= bottom;
        acc.values[3] *= bottom;
        mma(acc, p, v);
    }
}

__device__ void store_output(const AttentionTile& tile, const float* sink, __nv_bfloat16* output,
                             int32_t heads, const Numerator (&accumulator)[value_fragments]) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % warp_width;
    const int32_t warp = static_cast<int32_t>(threadIdx.x) / warp_width;
    for (int32_t half = 0; half < 2; ++half) {
        const int32_t h = (lane / 4) + (half * 8);
        if (h >= heads) {
            continue;
        }
        const float maximum = fmaxf(tile.maxima[h], sink[h]);
        const float retained = tile.mass[h] > 0.0F ? expf(tile.maxima[h] - maximum) : 0.0F;
        const float sink_mass = maximum == -CUDART_INF_F ? 0.0F : expf(sink[h] - maximum);
        const float total = fmaf(tile.mass[h], retained, sink_mass);
        const float norm = total > 0.0F ? retained / total : 0.0F;
#pragma unroll
        for (int32_t i = 0; i < value_fragments; ++i) {
            const int32_t col = ((warp + (i * warps)) * 8) + ((lane % 4) * 2);
            const auto& a = accumulator[i];
            const int64_t component = static_cast<int64_t>(half) * 2;
            output[(h * head_width) + col] = __float2bfloat16(a.values[component] * norm);
            output[(h * head_width) + col + 1] = __float2bfloat16(a.values[component + 1] * norm);
        }
    }
}

struct AttentionShape {
    int32_t heads;
    int32_t top_k;
    float scale;
};

__global__ void sparse_kernel(const __nv_bfloat16* query, const float* sink, const QuerySpan* spans,
                              CacheView cache, const int32_t* selected, __nv_bfloat16* output,
                              AttentionShape shape) {
    __shared__ AttentionTile tile;
    const auto row = static_cast<int32_t>(blockIdx.x);
    const int32_t first_head = static_cast<int32_t>(blockIdx.y) * tile_size;
    const int32_t active = min(shape.heads - first_head, tile_size);
    const int64_t offset = ((static_cast<int64_t>(row) * shape.heads) + first_head) * head_width;
    const QuerySpan span = spans[row];
    const int32_t count = span.swa_end - span.swa_first + shape.top_k;
    const auto* ids =
        shape.top_k == 0 ? nullptr : selected + (static_cast<int64_t>(row) * shape.top_k);
    Numerator accumulator[value_fragments]{};
    stage_query(tile, query + offset, active);
    __syncthreads();
    for (int32_t first = 0; first < count; first += tile_size) {
        stage_kv(tile, cache, span, ids, shape.top_k, first);
        score_tile(tile, shape.scale);
        __syncthreads();
        normalize_tile(tile);
        __syncthreads();
        accumulate_tile(tile, accumulator);
        __syncthreads();
    }
    store_output(tile, sink + first_head, output + offset, active, accumulator);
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

__device__ float* partial_at(float* workspace, PackedPart part) {
    const auto row = (static_cast<int64_t>(part.row) * part.splits) + part.split;
    return workspace + (((row * packed_heads) + part.head) * partial_stride);
}

__device__ float rotary_value(float a, float b, float cosine, float sine) {
    return fmaf(b, sine, a * cosine);
}

__device__ float rotary_even(float a, float b, float cosine, float sine) {
    return fmaf(a, cosine, b * sine);
}

__device__ bool single_swa_prefill(QuerySpan span) {
    return span.attention_phase == SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL &&
           span.swa_end - span.swa_first <= split_width;
}

__device__ void stage_rotated_query(AttentionTile& tile, const __nv_bfloat16* query,
                                    const float* trig, bool single_block = false) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    if (t < tile_size) {
        tile.maxima[t] = -CUDART_INF_F;
        tile.mass[t] = 0.0F;
    }
    constexpr int32_t elements = sizeof(uint4) / sizeof(uint16_t);
    constexpr int32_t chunk = head_width / elements;
    for (int32_t i = t; i < tile_size * chunk; i += threads) {
        const int32_t head = i / chunk;
        const int32_t col = (i % chunk) * elements;
        auto* out = tile.query[head] + col;
        if (col < head_width - rotary_width) {
            *reinterpret_cast<uint4*>(out) = reinterpret_cast<const uint4*>(query)[i];
        } else {
            const auto* in = query + (static_cast<int64_t>(i) * elements);
            const int32_t basis = (col - (head_width - rotary_width)) / 2;
#pragma unroll
            for (int32_t pair = 0; pair < elements / 2; ++pair) {
                const int64_t column = static_cast<int64_t>(pair) * 2;
                const float a = __bfloat162float(in[column]);
                const float b = __bfloat162float(in[column + 1]);
                const float c = trig[basis + pair];
                const float s = trig[(rotary_width / 2) + basis + pair];
                const float even =
                    single_block ? rotary_even(a, b, c, -s) : rotary_value(a, b, c, -s);
                out[column] = __bfloat16_as_ushort(__float2bfloat16(even));
                out[column + 1] = __bfloat16_as_ushort(__float2bfloat16(rotary_value(b, a, c, s)));
            }
        }
    }
}

__device__ unsigned unpack_pair(const __half2& input, float scale) {
    const auto values = __half22float2(input);
    const auto bits =
        static_cast<__nv_bfloat162_raw>(__floats2bfloat162_rn(values.x * scale, values.y * scale));
    return static_cast<unsigned>(bits.x) | (static_cast<unsigned>(bits.y) << 16U);
}

__device__ uint4 unpack_kv(const uint8_t* record, int32_t group, bool global) {
    if (global) {
        const auto bits = reinterpret_cast<const uint32_t*>(record)[group];
        const auto scale = decode_e4m3(record[(head_width / 2) + (group / 2)]);
        return {
            unpack_pair(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(bits), __NV_E2M1), scale),
            unpack_pair(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(bits >> 8U), __NV_E2M1),
                        scale),
            unpack_pair(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(bits >> 16U), __NV_E2M1),
                        scale),
            unpack_pair(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(bits >> 24U), __NV_E2M1),
                        scale),
        };
    }
    const auto bits = reinterpret_cast<const uint2*>(record)[group];
    const auto exp = static_cast<uint32_t>(record[head_width + (group / 4)]);
    const auto scale = __uint_as_float(exp << 23U);
    return {
        unpack_pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(bits.x), __NV_E4M3), scale),
        unpack_pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(bits.x >> 16U), __NV_E4M3),
                    scale),
        unpack_pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(bits.y), __NV_E4M3), scale),
        unpack_pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(bits.y >> 16U), __NV_E4M3),
                    scale),
    };
}

#include "draft_window.inc"

template <bool banked = false>
__device__ void stage_packed_kv(AttentionTile& tile, CacheView cache, QuerySpan span,
                                const int32_t* selected, int32_t top, int32_t first) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t window = span.swa_end - span.swa_first;
    if (t < tile_size) {
        const int32_t key = first + t;
        const uint8_t* record = nullptr;
        if constexpr (banked) {
            if (key < window) {
                record = window_record(cache, span, span.swa_first + key);
            } else if (key >= swa_width && key < swa_width + top) {
                record = global_record(cache, span, selected[key - swa_width]);
            }
        } else {
            if (key < top) {
                record = global_record(cache, span, selected[key]);
            } else if (key < top + window) {
                record = window_record(cache, span, span.swa_first + key - top);
            }
        }
        tile.records[t] = record;
    }
    __syncthreads();
    constexpr int32_t elements = sizeof(uint4) / sizeof(uint16_t);
    constexpr int32_t groups = head_width / elements;
    for (int32_t i = t; i < tile_size * groups; i += threads) {
        const int32_t key = i / groups;
        const int32_t group = i % groups;
        const auto* record = tile.records[key];
        const bool global = banked ? first + key >= swa_width : first + key < top;
        const auto values = record == nullptr ? uint4{} : unpack_kv(record, group, global);
        *reinterpret_cast<uint4*>(tile.kv[key] + (static_cast<int64_t>(group) * elements)) = values;
    }
    __syncthreads();
}

__device__ void store_partial(const AttentionTile& tile, float* workspace, PackedPart part,
                              const Numerator (&acc)[value_fragments]) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = t % warp_width;
    const int32_t warp = t / warp_width;
#pragma unroll
    for (int32_t half = 0; half < 2; ++half) {
        const int32_t h = (lane / 4) + (half * 8);
        auto location = part;
        location.head += h;
        auto* output = partial_at(workspace, location);
        if (t < 32 && lane % 4 == 0) {
            output[head_width] = tile.maxima[h];
            output[head_width + 1] = tile.mass[h];
        }
#pragma unroll
        for (int32_t i = 0; i < value_fragments; ++i) {
            const int32_t col = ((warp + (i * warps)) * 8) + ((lane % 4) * 2);
            const int64_t component = static_cast<int64_t>(half) * 2;
            output[col] = acc[i].values[component];
            output[col + 1] = acc[i].values[component + 1];
        }
    }
}

__device__ void save_split_scores(const AttentionTile& tile,
                                  float (&scores)[tile_size][split_width], int32_t offset) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    for (int32_t i = t; i < tile_size * tile_size; i += threads) {
        scores[i / tile_size][offset + (i % tile_size)] = tile.scores[i / tile_size][i % tile_size];
    }
}

constexpr float log2_e = 1.4426950408889634F;

__device__ void normalize_split(AttentionTile& tile, int32_t count,
                                float (&scores)[tile_size][split_width], float log2_scale) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t head = t / 8;
    const int32_t lane = t % 8;
    const int32_t width = ((count + tile_size - 1) / tile_size) * tile_size;
    float maximum = -CUDART_INF_F;
    for (int32_t i = lane; i < width; i += 8) {
        maximum = fmaxf(maximum, scores[head][i]);
    }
    for (int32_t delta = 4; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(full_warp, maximum, delta, 8));
    }
    if (log2_scale != 0.0F) {
        maximum *= log2_scale;
    }
    float mass = 0.0F;
    for (int32_t i = lane; i < width; i += 8) {
        float value = 0.0F;
        if (maximum != -CUDART_INF_F) {
            const float score = scores[head][i];
            value = log2_scale != 0.0F ? exp2f(fmaf(score, log2_scale, -maximum))
                                       : expf(score - maximum);
        }
        scores[head][i] = value;
        mass += value;
    }
    for (int32_t delta = 4; delta > 0; delta /= 2) {
        mass += __shfl_xor_sync(full_warp, mass, delta, 8);
    }
    if (lane == 0) {
        tile.maxima[head] = maximum;
        tile.mass[head] = mass;
        tile.retention[head] = 1.0F;
    }
}

__device__ void use_split_probabilities(AttentionTile& tile,
                                        const float (&scores)[tile_size][split_width],
                                        int32_t offset) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    for (int32_t i = t; i < tile_size * tile_size; i += threads) {
        const float value = scores[i / tile_size][offset + (i % tile_size)];
        tile.probabilities[i / tile_size][i % tile_size] =
            __bfloat16_as_ushort(__float2bfloat16(value));
    }
}

template <bool mixed>
__device__ void sparse_packed_part(PackedInputs input, SparseAttentionPlan plan, float* workspace,
                                   AttentionTile& tile, float (&scores)[tile_size][split_width]) {
    const auto part = PackedPart{
        static_cast<int32_t>(blockIdx.x),
        static_cast<int32_t>(blockIdx.y) * tile_size,
        static_cast<int32_t>(blockIdx.z),
        static_cast<int32_t>(gridDim.z),
    };
    const QuerySpan span = input.spans[part.row];
    const auto top = max(0, min(span.global_visible, plan.top_k));
    const auto begin = part.split * split_width;
    const auto end = min(begin + split_width, top + span.swa_end - span.swa_first);
    if (begin >= end) {
        const auto t = static_cast<int32_t>(threadIdx.x);
        if (t < tile_size) {
            auto location = part;
            location.head += t;
            partial_at(workspace, location)[head_width + 1] = 0.0F;
        }
        return;
    }
    const auto offset = ((static_cast<int64_t>(part.row) * packed_heads) + part.head) * head_width;
    const auto* ids =
        top == 0 ? nullptr : input.selected + (static_cast<int64_t>(part.row) * plan.top_k);
    const auto* trig = input.rotary + (static_cast<int64_t>(part.row) * rotary_width);
    Numerator accumulator[value_fragments]{};
    const bool single_block = !mixed && single_swa_prefill(span);
    stage_rotated_query(tile, input.query + offset, trig, single_block);
    __syncthreads();
    for (int32_t first = begin; first < end; first += tile_size) {
        stage_packed_kv(tile, plan.cache, span, ids, top, first);
        if (single_block) {
            score_tile<ScoreOrder::interleaved>(tile, 1.0F);
        } else {
            score_tile(tile, plan.scale);
        }
        __syncthreads();
        save_split_scores(tile, scores, first - begin);
        __syncthreads();
    }
    normalize_split(tile, end - begin, scores, single_block ? plan.scale * log2_e : 0.0F);
    __syncthreads();
    for (int32_t first = begin; first < end; first += tile_size) {
        if (end - begin > tile_size) {
            stage_packed_kv(tile, plan.cache, span, ids, top, first);
        }
        use_split_probabilities(tile, scores, first - begin);
        __syncthreads();
        accumulate_tile(tile, accumulator);
    }
    store_partial(tile, workspace, part, accumulator);
}

constexpr float initial_origin = -1.0e30F;

struct RetainedWorkspace {
    float* values;
    float* maxima;
};

struct RetainedPart {
    PackedPart location;
    QuerySpan span;
    const int32_t* ids;
    int32_t top;
    int32_t begin;
    int32_t end;
};

__device__ RetainedPart retained_part(PackedInputs input, SparseAttentionPlan plan) {
    const auto part = PackedPart{
        static_cast<int32_t>(blockIdx.x),
        static_cast<int32_t>(blockIdx.y) * tile_size,
        static_cast<int32_t>(blockIdx.z),
        static_cast<int32_t>(gridDim.z),
    };
    const auto span = input.spans[part.row];
    const auto top = max(0, min(span.global_visible, plan.top_k));
    const int32_t begin = part.split * split_width;
    const int32_t extent = begin < swa_width ? span.swa_end - span.swa_first : swa_width + top;
    const auto* ids = input.selected + (static_cast<int64_t>(part.row) * plan.top_k);
    return {part, span, ids, top, begin, min(begin + split_width, extent)};
}

__device__ float* split_maxima(RetainedWorkspace scratch, PackedPart part) {
    const auto row = (static_cast<int64_t>(part.row) * part.splits) + part.split;
    return scratch.maxima + (row * packed_heads) + part.head;
}

__device__ void retained_score_part(PackedInputs input, SparseAttentionPlan plan,
                                    RetainedWorkspace scratch, AttentionTile& tile,
                                    float (&scores)[tile_size][split_width]) {
    const auto p = retained_part(input, plan);
    const auto t = static_cast<int32_t>(threadIdx.x);
    if (p.begin >= p.end) {
        if (t < tile_size) {
            split_maxima(scratch, p.location)[t] = -CUDART_INF_F;
        }
        return;
    }
    const auto row = static_cast<int64_t>(p.location.row);
    const auto offset = ((row * packed_heads) + p.location.head) * head_width;
    stage_rotated_query(tile, input.query + offset, input.rotary + (row * rotary_width));
    __syncthreads();
    for (int32_t first = p.begin; first < p.end; first += tile_size) {
        stage_packed_kv<true>(tile, plan.cache, p.span, p.ids, p.top, first);
        score_tile<ScoreOrder::contiguous>(tile, 1.0F);
        __syncthreads();
        save_split_scores(tile, scores, first - p.begin);
        __syncthreads();
    }
    const int32_t width = ((p.end - p.begin + tile_size - 1) / tile_size) * tile_size;
    const int32_t lane = t % 8;
    const int32_t head = t / 8;
    auto location = p.location;
    location.head += head;
    auto* output = partial_at(scratch.values, location);
    float maximum = -CUDART_INF_F;
    for (int32_t i = lane; i < width; i += 8) {
        const float score = scores[head][i];
        output[i] = score;
        maximum = fmaxf(maximum, score);
    }
    for (int32_t delta = 4; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(full_warp, maximum, delta, 8));
    }
    if (lane == 0) {
        split_maxima(scratch, location)[0] = maximum * (plan.scale * log2_e);
    }
}

template <bool mixed>
__global__ void sparse_packed_kernel(PackedInputs input, SparseAttentionPlan plan,
                                     RetainedWorkspace scratch) {
    __shared__ AttentionTile tile;
    __shared__ float scores[tile_size][split_width];
    if constexpr (mixed) {
        if (input.spans[blockIdx.x].attention_phase == SGLANG_DEEPSEEK_V41_ATTENTION_DECODE) {
            retained_score_part(input, plan, scratch, tile, scores);
            return;
        }
    }
    sparse_packed_part<mixed>(input, plan, scratch.values, tile, scores);
}

__device__ void retained_origins(AttentionTile& tile, RetainedWorkspace scratch, PackedPart part) {
    const auto lane = static_cast<int32_t>(threadIdx.x);
    if (lane >= warp_width) {
        return;
    }
    auto location = part;
    location.head = (part.head / warp_width) * warp_width;
    float origin = initial_origin;
    for (int32_t split = 0; split <= part.split; ++split) {
        location.split = split;
        const float maximum = split_maxima(scratch, location)[lane];
        if (__any_sync(full_warp, static_cast<int32_t>(maximum - origin > 6.0F)) != 0) {
            origin = fmaxf(origin, maximum);
        }
    }
    const int32_t local = lane - (part.head % warp_width);
    if (local >= 0 && local < tile_size) {
        tile.maxima[local] = origin;
    }
}

__device__ void retained_probabilities(AttentionTile& tile, float* workspace, float scale,
                                       PackedPart part, int32_t offset) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t head = t / 8;
    const int32_t key = (t % 8) * 2;
    part.head += head;
    const auto* scores = partial_at(workspace, part) + offset;
    const float origin = tile.maxima[head];
    const float a = exp2f(fmaf(scores[key], scale, -origin));
    const float b = exp2f(fmaf(scores[key + 1], scale, -origin));
    tile.probabilities[head][key] = __bfloat16_as_ushort(__float2bfloat16(a));
    tile.probabilities[head][key + 1] = __bfloat16_as_ushort(__float2bfloat16(b));
    float mass = a + b;
    for (int32_t delta = 4; delta > 0; delta /= 2) {
        mass += __shfl_xor_sync(full_warp, mass, delta, 8);
    }
    if (key == 0) {
        tile.mass[head] += mass;
    }
}

__global__ void retained_value_kernel(PackedInputs input, SparseAttentionPlan plan,
                                      RetainedWorkspace scratch) {
    __shared__ AttentionTile tile;
    if (input.spans[blockIdx.x].attention_phase != SGLANG_DEEPSEEK_V41_ATTENTION_DECODE) {
        return;
    }
    const auto p = retained_part(input, plan);
    const auto t = static_cast<int32_t>(threadIdx.x);
    if (p.begin >= p.end) {
        if (t < tile_size) {
            auto location = p.location;
            location.head += t;
            partial_at(scratch.values, location)[head_width + 1] = 0.0F;
        }
        return;
    }
    retained_origins(tile, scratch, p.location);
    if (t < tile_size) {
        tile.mass[t] = 0.0F;
        tile.retention[t] = 1.0F;
    }
    Numerator accumulator[value_fragments]{};
    __syncthreads();
    for (int32_t first = p.begin; first < p.end; first += tile_size) {
        stage_packed_kv<true>(tile, plan.cache, p.span, p.ids, p.top, first);
        retained_probabilities(tile, scratch.values, plan.scale * log2_e, p.location,
                               first - p.begin);
        __syncthreads();
        accumulate_tile(tile, accumulator);
        __syncthreads();
    }
    store_partial(tile, scratch.values, p.location, accumulator);
}

struct MergeInputs {
    float* workspace;
    const float* sink;
    const float* rotary;
    const QuerySpan* spans;
};

struct MergedOutput {
    float numerator;
    float inverse_mass;
};

__device__ MergedOutput reduce_parts(MergeInputs input, PackedPart part, int32_t column) {
    const float sink = input.sink[part.head];
    float maximum = sink;
    for (int32_t split = 0; split < part.splits; ++split) {
        part.split = split;
        const auto* data = partial_at(input.workspace, part);
        if (data[head_width + 1] > 0.0F) {
            maximum = fmaxf(maximum, data[head_width]);
        }
    }
    if (maximum == -CUDART_INF_F) {
        return {};
    }
    float mass = expf(sink - maximum);
    float numerator = 0.0F;
    for (int32_t split = 0; split < part.splits; ++split) {
        part.split = split;
        const auto* data = partial_at(input.workspace, part);
        if (data[head_width + 1] > 0.0F) {
            const float retained = expf(data[head_width] - maximum);
            mass = fmaf(data[head_width + 1], retained, mass);
            numerator = fmaf(data[column], retained, numerator);
        }
    }
    return {numerator, mass > 0.0F ? __fdividef(1.0F, mass) : 0.0F};
}

__device__ MergedOutput reduce_retained(MergeInputs input, PackedPart part, int32_t column) {
    float origin = initial_origin;
    float mass = 0.0F;
    float numerator = 0.0F;
    for (int32_t split = 0; split < part.splits; ++split) {
        part.split = split;
        const auto* data = partial_at(input.workspace, part);
        if (data[head_width + 1] > 0.0F) {
            const float next = data[head_width];
            const float retain = exp2f(origin - next);
            mass = fmaf(mass, retain, data[head_width + 1]);
            numerator = fmaf(numerator, retain, data[column]);
            origin = next;
        }
    }
    if (mass == 0.0F) {
        return {};
    }
    const float sink = input.sink[part.head] * log2_e;
    return {numerator, __fdividef(1.0F, mass + exp2f(sink - origin))};
}

__device__ MergedOutput reduce_single_swa(MergeInputs input, PackedPart part, int32_t column) {
    const auto* data = partial_at(input.workspace, part);
    const float mass = data[head_width + 1];
    if (mass == 0.0F) {
        return {};
    }
    const float sink = input.sink[part.head] * log2_e;
    return {data[column], __fdividef(1.0F, mass + exp2f(sink - data[head_width]))};
}

template <bool mixed = false>
__global__ void pack_packed_output(MergeInputs input, SparseAttentionOutput output,
                                   int32_t splits) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto t = static_cast<int32_t>(threadIdx.x);
    constexpr int32_t chunks = head_width / quant_width;
    const int32_t group = (static_cast<int32_t>(blockIdx.y) * warps) + (t / warp_width);
    const int32_t lane = t % warp_width;
    const int32_t head = ((group / (group_heads * chunks)) * group_heads) + (group % group_heads);
    const int32_t column = (((group / group_heads) % chunks) * quant_width) + lane;
    const auto part = PackedPart{row, head, 0, splits};
    const bool retained =
        mixed && input.spans[row].attention_phase == SGLANG_DEEPSEEK_V41_ATTENTION_DECODE;
    const bool single_block = !mixed && single_swa_prefill(input.spans[row]);
    MergedOutput merged{};
    if (single_block) {
        merged = reduce_single_swa(input, part, column);
    } else {
        merged =
            retained ? reduce_retained(input, part, column) : reduce_parts(input, part, column);
    }
    auto [number, factor] = merged;
    if (column >= head_width - rotary_width) {
        const auto* trig = input.rotary + (static_cast<int64_t>(row) * rotary_width);
        const int32_t pair = (column - (head_width - rotary_width)) / 2;
        const float other = __shfl_xor_sync(full_warp, number, 1);
        const float sin =
            lane % 2 == 0 ? trig[(rotary_width / 2) + pair] : -trig[(rotary_width / 2) + pair];
        number = single_block && lane % 2 == 0 ? rotary_even(number, other, trig[pair], sin)
                                               : rotary_value(number, other, trig[pair], sin);
    }
    float maximum = fabsf(number);
    for (int32_t delta = warp_width / 2; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(full_warp, maximum, delta));
    }
    const float scale = fmaxf(maximum * factor, 1.0e-4F) / 448.0F;
    const uint32_t exponent = ((__float_as_uint(scale) - 1U) >> 23U) + 1U;
    const float inverse = __uint_as_float((254U - exponent) << 23U);
    const auto offset = (static_cast<int64_t>(row) * packed_heads * chunks) + group;
    output.values[(offset * quant_width) + lane] =
        __nv_cvt_float_to_fp8(number * (factor * inverse), __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) {
        output.scales[offset] = static_cast<uint8_t>(exponent);
    }
}

__global__ void rotary_rows_kernel(const int32_t* positions, const float* frequencies,
                                   float* output, int32_t rows) {
    constexpr int32_t pairs = rotary_width / 2;
    const auto i = (static_cast<int64_t>(blockIdx.x) * threads) + threadIdx.x;
    const int64_t row = i / pairs;
    if (row < rows) {
        const auto pair = static_cast<int32_t>(i % pairs);
        const float angle =
            static_cast<float>(positions == nullptr ? row : positions[row]) * frequencies[pair];
        auto* cosine = output + (row * rotary_width) + pair;
        sincosf(angle, cosine + pairs, cosine);
    }
}

int32_t split_count(int32_t top_k) {
    return (swa_width + top_k + split_width - 1) / split_width;
}
}

cudaError_t sparse_attention(const void* query, const float* sink, const QuerySpan* spans,
                             CacheView cache, const int32_t* selected, void* output, int32_t rows,
                             int32_t heads, int32_t top_k, float scale, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || heads <= 0 || heads > 65535 || top_k < 0 || top_k > max_index_topk ||
        !(scale > 0.0F) || query == nullptr || sink == nullptr || spans == nullptr ||
        output == nullptr || (cache.swa_ring == nullptr && cache.swa_chunk == nullptr) ||
        (top_k != 0 && (selected == nullptr || cache.global == nullptr || cache.pages == nullptr ||
                        cache.page_rows <= 0))) {
        return cudaErrorInvalidValue;
    }
    if (rows == single_draft_rows && heads == packed_heads && top_k == 0 && selected == nullptr &&
        cache.swa_ring != nullptr && cache.swa_chunk != nullptr && cache.global == nullptr &&
        cache.pages == nullptr && reinterpret_cast<uintptr_t>(query) % alignof(uint4) == 0 &&
        reinterpret_cast<uintptr_t>(cache.swa_ring) % alignof(uint2) == 0 &&
        reinterpret_cast<uintptr_t>(cache.swa_chunk) % alignof(uint2) == 0) {
        draft_window_kernel<<<dim3(rows, packed_heads / tile_size), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(query), sink, spans, cache,
            static_cast<__nv_bfloat16*>(output), scale);
        return cudaGetLastError();
    }
    sparse_kernel<<<dim3(rows, ((heads - 1) / tile_size) + 1), threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(query), sink, spans, cache, selected,
        static_cast<__nv_bfloat16*>(output),
        AttentionShape{.heads = heads, .top_k = top_k, .scale = scale});
    return cudaGetLastError();
}

size_t sparse_attention_workspace(int32_t rows, int32_t top_k) {
    return rows > 0 && top_k >= 0 && top_k <= max_index_topk
               ? static_cast<size_t>(rows) * split_count(top_k) * packed_heads *
                     (partial_stride + (top_k != 0 ? 1 : 0)) * sizeof(float)
               : 0;
}

cudaError_t sparse_attention_mxfp8(const void* query, const float* sink, const QuerySpan* spans,
                                   const int32_t* selected, const float* rotary,
                                   SparseAttentionOutput output, SparseAttentionPlan plan,
                                   void* workspace, cudaStream_t stream) {
    if (plan.rows == 0) {
        return cudaSuccess;
    }
    const auto& cache = plan.cache;
    if (sparse_attention_workspace(plan.rows, plan.top_k) == 0 || !(plan.scale > 0.0F) ||
        query == nullptr || sink == nullptr || spans == nullptr || rotary == nullptr ||
        output.values == nullptr || output.scales == nullptr || workspace == nullptr ||
        (cache.swa_ring == nullptr && cache.swa_chunk == nullptr) ||
        (plan.top_k != 0 && (selected == nullptr || cache.global == nullptr ||
                             cache.pages == nullptr || cache.page_rows <= 0))) {
        return cudaErrorInvalidValue;
    }
    const int32_t splits = split_count(plan.top_k);
    auto* data = static_cast<float*>(workspace);
    const PackedInputs input{static_cast<const __nv_bfloat16*>(query), spans, selected, rotary};
    const dim3 grid(plan.rows, packed_heads / tile_size, splits);
    if (plan.top_k != 0) {
        const auto elements =
            static_cast<size_t>(plan.rows) * splits * packed_heads * partial_stride;
        const auto scratch = RetainedWorkspace{data, data + elements};
        sparse_packed_kernel<true><<<grid, threads, 0, stream>>>(input, plan, scratch);
        if (const auto status = cudaGetLastError(); status != cudaSuccess) {
            return status;
        }
        retained_value_kernel<<<grid, threads, 0, stream>>>(input, plan, scratch);
    } else {
        sparse_packed_kernel<false><<<grid, threads, 0, stream>>>(input, plan, {data, nullptr});
    }
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        return status;
    }
    constexpr int32_t groups = packed_heads * (head_width / quant_width) / warps;
    const MergeInputs merge{data, sink, rotary, spans};
    const dim3 output_grid(plan.rows, groups);
    if (plan.top_k != 0) {
        pack_packed_output<true><<<output_grid, threads, 0, stream>>>(merge, output, splits);
    } else {
        pack_packed_output<<<output_grid, threads, 0, stream>>>(merge, output, splits);
    }
    return cudaGetLastError();
}

cudaError_t attention_rotary_rows(const int32_t* positions, const float* inv_freq, float* rotary,
                                  int32_t rows, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || inv_freq == nullptr || rotary == nullptr) {
        return cudaErrorInvalidValue;
    }
    constexpr int32_t rows_per_block = threads / (rotary_width / 2);
    rotary_rows_kernel<<<((rows - 1) / rows_per_block) + 1, threads, 0, stream>>>(
        positions, inv_freq, rotary, rows);
    return cudaGetLastError();
}
}
