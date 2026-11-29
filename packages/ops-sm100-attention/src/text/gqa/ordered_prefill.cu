#include "sglang/text/mxfp8_gqa_prefill_common.cuh"
#include "sglang/decoder_cuda.cuh"
#include "sglang/text_attention.h"

#include <climits>

namespace sglang {
namespace {

using namespace gqa_prefill;

__global__ void tiled_prefill_attention(Attention request, const int* position) {
    __shared__ OrderedTile<float> shared;
    if (position != nullptr)
        request.position = *position;
    ordered_attention(shared, request,
                      {static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y) * ordered_heads});
}

__launch_bounds__(channels, 4) __global__ void protected_prefill_attention(Attention request) {
    __shared__ OrderedScratch shared;
    protected_attention(shared, request, static_cast<int>(blockIdx.x),
                        static_cast<int>(blockIdx.y) * ordered_heads);
}

constexpr int wide_rows = 4;
constexpr int paired_rows = 2;
constexpr int score_warps = channels / mxfp8_group_size;
constexpr int scale_stride = (mxfp8_page_size / mxfp8_group_size) * mxfp8_groups;
constexpr int score_lanes = 8;
constexpr int groups_per_warp = mxfp8_group_size / score_lanes;
constexpr int group_passes = mxfp8_groups / groups_per_warp;
static_assert(groups_per_warp == 4 && mxfp8_groups % groups_per_warp == 0);

struct TileOffsets {
    std::size_t payload;
    std::size_t scale;
};

struct TileTokens {
    int first_visible;
    int end;
};

template <int Heads, bool Staged>
__device__ void tile_scores(OrderedTile<float, Heads>& shared, Mxfp8KvCache cache,
                            TileOffsets offsets, int end, WarpLane thread,
                            const float4 (&queries)[group_passes][Heads],
                            const PrefillPayload<keys_per_tile>* raw) {
    const auto [warp, lane] = thread;
    const auto [payload, scale] = offsets;
    const int group_in_warp = lane / score_lanes;
    for (int token = warp; token < end; token += score_warps) {
        float dots[Heads]{};
#pragma unroll
        for (int pass = 0; pass < group_passes; ++pass) {
            const int group = (pass * groups_per_warp) + group_in_warp;
            const int channel = (group * mxfp8_group_size) + (lane % score_lanes);
            const int payload_delta = (token * cache.kv_heads * channels) + channel;
            const int scale_delta = (token * scale_stride) + group;
            const auto* key =
                Staged ? &raw->key[token][channel] : cache.key_payload + payload + payload_delta;
            const auto exponent =
                Staged ? raw->key_scale[token][group] : cache.key_scales[scale + scale_delta];
            const float key0 = ordered_decode({key[0], exponent});
            const float key1 = ordered_decode({key[score_lanes], exponent});
            constexpr int key2_offset = 2 * score_lanes;
            constexpr int key3_offset = 3 * score_lanes;
            const float key2 = ordered_decode({key[key2_offset], exponent});
            const float key3 = ordered_decode({key[key3_offset], exponent});
#pragma unroll
            for (int head = 0; head < Heads; ++head) {
                const auto query = queries[pass][head];
                const float low = __fadd_rn(__fmul_rn(query.x, key0), __fmul_rn(query.z, key2));
                const float high = __fadd_rn(__fmul_rn(query.y, key1), __fmul_rn(query.w, key3));
                float value = low + high;
#pragma unroll
                for (int delta = score_lanes / 2; delta > 0; delta /= 2) {
                    value += __shfl_down_sync(warp_mask, value, delta, score_lanes);
                }
                dots[head] += value;
#pragma unroll
                for (int group_lane = score_lanes; group_lane < mxfp8_group_size;
                     group_lane += score_lanes) {
                    dots[head] += __shfl_sync(warp_mask, value, group_lane);
                }
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int head = 0; head < Heads; ++head) {
                shared.scores[head][token] = dots[head] * softmax_scale;
            }
        }
    }
}

template <int Heads, bool SkipUnitHistory>
__device__ bool tile_weights(OrderedTile<float, Heads>& shared, int count, bool& invalid_score,
                             WarpLane thread, float& maximum) {
    const auto [warp, lane] = thread;
    if (warp >= Heads || count == 0) {
        return true;
    }
    const float prior = maximum;
    const float score = lane < count ? shared.scores[warp][lane] : -CUDART_INF_F;
    if constexpr (SkipUnitHistory) {
        if (isfinite(prior) && __all_sync(warp_mask, score <= prior)) {
            if (lane < count) {
                invalid_score |= !isfinite(score);
                shared.history_weight[warp][lane] = 1.0F;
                shared.token_weight[warp][lane] = expf(score - prior);
            }
            return true;
        }
    }
    const float prefix = ordered_prefix(fmaxf(prior, score), lane);
    const float previous = __shfl_up_sync(warp_mask, prefix, 1);
    maximum = __shfl_sync(warp_mask, prefix, count - 1);
    if (lane < count) {
        invalid_score |= !isfinite(score);
        shared.history_weight[warp][lane] = expf((lane == 0 ? prior : previous) - prefix);
        shared.token_weight[warp][lane] = expf(score - prefix);
    }
    return false;
}

template <bool Staged>
__device__ __forceinline__ float tile_value(Mxfp8KvCache cache, TileOffsets offsets, int token,
                                            int channel, int warp,
                                            const PrefillPayload<keys_per_tile>* raw) {
    const int payload_delta = (token * cache.kv_heads * channels) + channel;
    const int scale_delta = (token * scale_stride) + warp;
    return Staged ? ordered_decode({raw->value[token][channel], raw->value_scale[token][warp]})
                  : ordered_decode({
                        cache.value_payload[offsets.payload + payload_delta],
                        cache.value_scales[offsets.scale + scale_delta],
                    });
}

template <bool UnitHistory, int Heads>
__device__ __forceinline__ void ordered_value_step(OrderedTile<float, Heads>& shared, int head,
                                                   int token, float value, float& weighted) {
    const float history = UnitHistory ? weighted : shared.history_weight[head][token] * weighted;
    weighted = fmaf(shared.token_weight[head][token], value, history);
}

template <int Heads, bool Staged, bool UnitHistory>
__device__ void tile_values(OrderedTile<float, Heads>& shared, Mxfp8KvCache cache,
                            TileOffsets offsets, TileTokens tokens, int channel, int warp,
                            float (&weighted)[Heads], const PrefillPayload<keys_per_tile>* raw) {
    const auto [first_visible, end] = tokens;
    const int count = max(0, min(keys_per_tile, first_visible));
#pragma unroll 4
    for (int token = 0; token < count; ++token) {
        const float value = tile_value<Staged>(cache, offsets, token, channel, warp, raw);
#pragma unroll
        for (int head = 0; head < Heads; ++head) {
            ordered_value_step<UnitHistory>(shared, head, token, value, weighted[head]);
        }
    }
    for (int token = count; token < end; ++token) {
        const float value = tile_value<Staged>(cache, offsets, token, channel, warp, raw);
#pragma unroll
        for (int head = ordered_heads; head < Heads; ++head) {
            if (token < first_visible + (head / ordered_heads)) {
                ordered_value_step<UnitHistory>(shared, head, token, value, weighted[head]);
            }
        }
    }
}

template <int Heads>
__device__ __forceinline__ void load_tile_queries(Attention request, PrefillQuery first, int lane,
                                                  float4 (&query)[group_passes][Heads]) {
    const auto [row, head] = first;
    const int query_heads = gqa_query_heads(request.cache.kv_heads);
    constexpr int third = 2 * score_lanes;
    constexpr int fourth = 3 * score_lanes;
#pragma unroll
    for (int member = 0; member < Heads; ++member) {
        const auto offset = row_offset(query_heads, row + (member / ordered_heads),
                                       head + (member % ordered_heads));
#pragma unroll
        for (int pass = 0; pass < group_passes; ++pass) {
            const int group = (pass * groups_per_warp) + (lane / score_lanes);
            const auto index = offset + static_cast<std::size_t>((group * mxfp8_group_size) +
                                                                 (lane % score_lanes));
            query[pass][member] = {
                __bfloat162float(request.queries[index]),
                __bfloat162float(request.queries[index + score_lanes]),
                __bfloat162float(request.queries[index + third]),
                __bfloat162float(request.queries[index + fourth]),
            };
        }
    }
}

template <int Heads>
__device__ __forceinline__ float tile_mass(const OrderedTile<float, Heads>& shared, WarpLane thread,
                                           int visible, bool unit_history, float mass) {
    const auto [warp, lane] = thread;
    if (warp < Heads && lane == 0) {
        for (int index = 0; index < visible; ++index) {
            const float weight = shared.token_weight[warp][index];
            mass = unit_history ? mass + weight
                                : fmaf(shared.history_weight[warp][index], mass, weight);
        }
    }
    return mass;
}

template <int Heads, bool Staged>
__device__ int tile_attention(OrderedTile<float, Heads>& shared, Attention request, int row,
                              int head, PrefillPayload<keys_per_tile>* stages) {
    static_assert(Heads <= score_warps);
    constexpr int tile_rows = Heads / ordered_heads;
    const int channel = static_cast<int>(threadIdx.x);
    const int warp = channel / mxfp8_group_size;
    const int lane = channel % mxfp8_group_size;
    const int kv_head = head / ratio;
    const int last = request.position + row;
    const int query_heads = gqa_query_heads(request.cache.kv_heads);
    float4 query[group_passes][Heads];
    float weighted[Heads]{};
    load_tile_queries(request, {row, head}, lane, query);
    float mass = 0.0F;
    float maximum = -CUDART_INF_F;
    bool invalid_score = false;
    const int total = last + tile_rows;
    if constexpr (Staged) {
        prefetch_payload<keys_per_tile, channels>(stages[0], request,
                                                  {0, min(keys_per_tile, total)}, kv_head);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    for (int first = 0; first < total; first += keys_per_tile) {
        const int first_visible = last - first + 1;
        const int end = min(keys_per_tile, last - first + tile_rows);
        const int visible = max(0, min(keys_per_tile, first_visible + (warp / ordered_heads)));
        const int stage = (first / keys_per_tile) % 2;
        if constexpr (Staged) {
            const int next = first + keys_per_tile;
            if (next < total) {
                prefetch_payload<keys_per_tile, channels>(
                    stages[1 - stage], request, {next, min(keys_per_tile, total - next)}, kv_head);
            }
        }
        TileOffsets offsets{};
        if constexpr (!Staged) {
            const int page = request.pages[first / mxfp8_page_size];
            const int token = first % mxfp8_page_size;
            offsets.payload = payload_offset(request.cache.kv_heads, page, token, kv_head);
            offsets.scale = scale_offset(request.cache.kv_heads, {page, token, kv_head});
        }
        const auto* raw = Staged ? stages + stage : nullptr;
        tile_scores<Heads, Staged>(shared, request.cache, offsets, end, {warp, lane}, query, raw);
        __syncthreads();
        const bool unit_history =
            tile_weights<Heads, Staged>(shared, visible, invalid_score, {warp, lane}, maximum);
        bool all_unit_history = false;
        if constexpr (Staged) {
            all_unit_history = __syncthreads_and(unit_history);
        } else {
            __syncthreads();
        }
        const TileTokens tokens{first_visible, end};
        if (all_unit_history) {
            tile_values<Heads, Staged, true>(shared, request.cache, offsets, tokens, channel, warp,
                                             weighted, raw);
        } else {
            tile_values<Heads, Staged, false>(shared, request.cache, offsets, tokens, channel, warp,
                                              weighted, raw);
        }
        mass = tile_mass(shared, {warp, lane}, visible, all_unit_history, mass);
        if constexpr (Staged) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
    }
    if (warp < Heads && lane == 0)
        shared.denominator[warp] = mass;
    auto invalid = static_cast<unsigned>(score_recovery_mask<Heads>({warp, lane}, invalid_score));
#pragma unroll
    for (int member = 0; member < Heads; ++member) {
        const auto offset = row_offset(query_heads, row + (member / ordered_heads),
                                       head + (member % ordered_heads));
        const float result = weighted[member] / shared.denominator[member];
        request.output[offset + channel] = __float2bfloat16_rn(result);
        invalid |= static_cast<unsigned>(!isfinite(result)) << static_cast<unsigned>(member);
    }
    return static_cast<int>(invalid);
}

template <int Rows, bool Staged>
__device__ __forceinline__ void
run_ordered_tile(OrderedTile<float, Rows * ordered_heads>& shared, OrderedScratch& fallback,
                 Attention request, int row, int head, PrefillPayload<keys_per_tile>* stages) {
    const int invalid =
        tile_attention<Rows * ordered_heads, Staged>(shared, request, row, head, stages);
    if (__syncthreads_or(invalid != 0)) {
        constexpr unsigned mask = (1U << static_cast<unsigned>(ordered_heads)) - 1U;
        for (int offset = 0; offset < Rows; ++offset) {
            const auto shift = static_cast<unsigned>(offset * ordered_heads);
            const int failed = static_cast<int>((static_cast<unsigned>(invalid) >> shift) & mask);
            if (__syncthreads_or(failed != 0)) {
                recover_wide(fallback.wide, request, row + offset, head, failed);
            }
        }
    }
}

template <int Rows, int Blocks, bool Staged = false, bool PairTail = false>
__launch_bounds__(channels, Blocks)
    __global__ void multirow_prefill_attention(Attention request, int rows) {
    __shared__ OrderedTile<float, Rows * ordered_heads> shared;
    __shared__ OrderedScratch fallback;
    const int tile = static_cast<int>(blockIdx.x);
    const int full_tiles = rows / Rows;
    const int head = static_cast<int>(blockIdx.y) * ordered_heads;
    PrefillPayload<keys_per_tile>* stages = nullptr;
    if constexpr (Staged) {
        __shared__ PrefillPayload<keys_per_tile> storage[2];
        stages = storage;
    }
    if (tile < full_tiles) {
        run_ordered_tile<Rows, Staged>(shared, fallback, request, tile * Rows, head, stages);
        return;
    }
    int tail = (full_tiles * Rows) + (tile - full_tiles);
    if constexpr (PairTail) {
        if (rows % Rows >= paired_rows) {
            if (tile == full_tiles) {
                __shared__ OrderedTile<float, paired_rows * ordered_heads> paired;
                run_ordered_tile<paired_rows, Staged>(paired, fallback, request, tail, head,
                                                      stages);
                return;
            }
            ++tail;
        }
    }
    protected_attention(fallback, request, tail, head);
}

std::optional<cudaError_t> try_paired_prefill(const Attention& request, Mxfp8PageTable pages,
                                              cudaStream_t stream,
                                              decoder::PairedPrefillScratch scratch) {
    const auto& cache = request.cache;
    const int position = request.position;
    const bool staged_position =
        position % flash_chunk == 0 || (position >= 8192 && position % mxfp8_page_size != 0);
    const bool staging_eligible =
        staged_position && position <= max_multirow_visible_tokens - flash_chunk;
    if (staging_eligible && scratch.keys != nullptr && scratch.values != nullptr) {
        if (const auto status = launch_staged_tmem_prefill(cache, pages, position, request.queries,
                                                           request.output, stream, scratch)) {
            return status;
        }
    }
    return launch_paired_tmem_prefill(cache, pages, position, request.queries, request.output,
                                      stream);
}

std::optional<cudaError_t> try_ragged_prefill(const Attention& request, Mxfp8PageTable pages,
                                              int rows, int visible, cudaStream_t stream) {
    const auto& [cache, _, position, queries, output] = request;
    if (visible > max_multirow_visible_tokens) {
        if (rows >= 1 && rows < flash_chunk && visible <= text_attention_max_tokens) {
            return launch_tmem_prefill(cache, pages, position, queries, output, stream, rows);
        }
        return std::nullopt;
    }
    const bool ragged = default_ragged_prefill(cache, position, rows) ||
                        default_ragged_prefill_tail({cache, pages, position, rows, queries, output},
                                                    max_multirow_visible_tokens);
    if (!ragged && !raw_pipeline_before_flash(cache, rows, visible))
        return std::nullopt;
    return launch_tmem_prefill(cache, pages, position, queries, output, stream, rows);
}

template <int Rows, int Blocks, bool Staged = false, bool PairTail = false>
cudaError_t launch_ordered_tiles(Attention request, int rows, cudaStream_t stream) {
    void* args[] = {&request, &rows};
    const int tail = rows % Rows;
    const int extra_tiles = PairTail ? (tail / paired_rows) + (tail % paired_rows) : tail;
    const dim3 blocks((rows / Rows) + extra_tiles, gqa_head_pairs(request.cache));
    return cudaLaunchKernel(multirow_prefill_attention<Rows, Blocks, Staged, PairTail>, blocks,
                            channels, args, 0, stream);
}

cudaError_t launch_ordered_prefill(Attention request, int rows, int visible, bool stage_payloads,
                                   cudaStream_t stream) {
    const int head_pairs = gqa_head_pairs(request.cache);
    constexpr int min_staged_visible = 8192;
    constexpr int min_wide_tail_rows = 32;
    constexpr int min_paired_tail_rows = 12;
    constexpr int min_paired_rows = 64;
    constexpr int min_wide_rows = 128;
    constexpr int min_cooperative_position = 4 * mxfp8_page_size;
    if (stage_payloads && rows >= min_paired_rows && rows < min_flash_rows &&
        request.position >= min_cooperative_position && visible < min_staged_visible) {
        return rows < min_wide_rows
                   ? launch_ordered_tiles<wide_rows, 2, true, true>(request, rows, stream)
                   : launch_ordered_tiles<wide_rows, 2, true>(request, rows, stream);
    }
    if (stage_payloads && rows >= 2 && rows < min_flash_rows && visible >= min_staged_visible) {
        if (rows >= min_wide_tail_rows) {
            return launch_ordered_tiles<wide_rows, 2, true>(request, rows, stream);
        }
        if (rows >= min_paired_tail_rows && rows % paired_rows == 0) {
            return launch_ordered_tiles<paired_rows, 3, true>(request, rows, stream);
        }
        return launch_ordered_tiles<1, 4, true>(request, rows, stream);
    }
    if (rows < min_paired_rows || visible > max_multirow_visible_tokens) {
        void* args[] = {&request};
        return cudaLaunchKernel(protected_prefill_attention, dim3(rows, head_pairs), channels, args,
                                0, stream);
    }
    return rows >= min_wide_rows ? launch_ordered_tiles<wide_rows, 2>(request, rows, stream)
                                 : launch_ordered_tiles<paired_rows, 3>(request, rows, stream);
}

}

cudaError_t decoder::tensor_core_multirow_prefill_gqa(Mxfp8KvCache cache, Mxfp8PageTable pages,
                                                      int position, int rows, const Bf16* queries,
                                                      Bf16* output, cudaStream_t stream,
                                                      PairedPrefillScratch scratch) {
    if (rows == 0)
        return cudaSuccess;
    if (position < 0 || rows < 0 || position > INT_MAX - rows)
        return cudaErrorInvalidValue;
    Attention request{cache, pages.device_pages, position, queries, output};
    const int visible = position + rows;
    if (const auto status = try_ragged_prefill(request, pages, rows, visible, stream)) {
        return *status;
    }
    const bool aligned_payloads =
        reinterpret_cast<std::uintptr_t>(cache.key_payload) % alignof(uint4) == 0 &&
        reinterpret_cast<std::uintptr_t>(cache.value_payload) % alignof(uint4) == 0;
    const bool flash_eligible = aligned_payloads && visible <= text_attention_max_tokens;
    if (flash_eligible && rows == flash_chunk) {
        if (const auto status = try_paired_prefill(request, pages, stream, scratch)) {
            return *status;
        }
    }
    if (flash_eligible && rows >= min_flash_rows && rows <= flash_chunk) {
        if (const auto status = launch_flash_prefill(request, rows, stream))
            return *status;
    }
    const bool aligned_scales =
        reinterpret_cast<std::uintptr_t>(cache.key_scales) % alignof(std::uint64_t) == 0 &&
        reinterpret_cast<std::uintptr_t>(cache.value_scales) % alignof(std::uint64_t) == 0;
    return launch_ordered_prefill(request, rows, visible, flash_eligible && aligned_scales, stream);
}

cudaError_t decoder::tensor_core_multirow_prefill_gqa(Mxfp8KvCache cache, Mxfp8PageTable pages,
                                                      int position, int rows, const Bf16* queries,
                                                      Bf16* output, cudaStream_t stream,
                                                      GqaGeometry geometry) {
    if (rows == 0)
        return cudaSuccess;
    if (!gqa_geometry_matches(geometry, cache))
        return cudaErrorInvalidValue;
    return tensor_core_multirow_prefill_gqa(cache, pages, position, rows, queries, output, stream,
                                            PairedPrefillScratch{});
}

cudaError_t decoder::tensor_core_prefill_gqa(Mxfp8KvCache cache, Mxfp8PageTable pages,
                                             GqaPrefillRows rows, const Bf16* queries, Bf16* output,
                                             cudaStream_t stream, const int* device_position) {
    Attention request{cache, pages.device_pages, rows.position, queries, output};
    void* args[] = {&request, static_cast<void*>(&device_position)};
    return cudaLaunchKernel(tiled_prefill_attention, dim3(rows.count, gqa_head_pairs(cache)),
                            channels, args, 0, stream);
}

}
