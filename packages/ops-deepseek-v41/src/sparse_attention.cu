#include "sglang/ops/deepseek_v41.h"

#include <cuda_bf16.h>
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

__device__ void score_tile(AttentionTile& tile, float scale) {
    const int32_t warp = static_cast<int32_t>(threadIdx.x) / warp_width;
    if (warp >= tile_size / 8) {
        return;
    }
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % warp_width;
    const int32_t column = (warp * 8) + ((lane % 4) * 2);
    const int32_t head = lane / 4;
    Numerator dot{};
    for (int32_t k = 0; k < head_width; k += tile_size) {
        const auto q = load_a(&tile.query[lane % 16][k + ((lane / 16) * 8)]);
        const auto kv = load_b<false>(&tile.kv[(warp * 8) + (lane % 8)][k + ((lane / 8) % 2 * 8)]);
        mma(dot, q, kv);
    }
    for (int32_t half = 0; half < 2; ++half) {
        for (int32_t i = 0; i < 2; ++i) {
            const int32_t key = column + i;
            tile.scores[head + (half * 8)][key] =
                tile.records[key] != nullptr ? dot.values[(half * 2) + i] * scale : -CUDART_INF_F;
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
    sparse_kernel<<<dim3(rows, ((heads - 1) / tile_size) + 1), threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(query), sink, spans, cache, selected,
        static_cast<__nv_bfloat16*>(output),
        AttentionShape{.heads = heads, .top_k = top_k, .scale = scale});
    return cudaGetLastError();
}

}
