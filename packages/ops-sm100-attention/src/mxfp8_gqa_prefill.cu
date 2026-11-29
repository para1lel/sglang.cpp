#include "sglang/text/mxfp8_gqa_prefill_common.cuh"
#include "sglang/decoder_cuda.cuh"

#include <climits>

namespace sglang {
namespace {

using namespace gqa_prefill;

constexpr int flash_mma_rows = 16;
constexpr int flash_stride = channels + 8;

template <int Rows> constexpr int flash_math_threads = Rows * ordered_heads / flash_mma_rows * 32;

template <int Rows>
constexpr int flash_threads =
    flash_math_threads<Rows> < channels ? channels : flash_math_threads<Rows>;

template <int Rows> constexpr bool flash_paired_fragments = Rows != flash_rows;

template <int Rows> struct FlashTile {
    static_assert(Rows * ordered_heads % flash_mma_rows == 0);
    alignas(16) std::uint16_t query[Rows * ordered_heads][flash_stride];
    alignas(16) std::uint16_t key[flash_keys][flash_stride];
    alignas(16) std::uint16_t value[flash_keys][flash_stride];
    int bad_query[Rows * ordered_heads];
    int bad_key;
};

using FlashPayload = PrefillPayload<flash_keys>;

struct FragmentA {
    Word words[4];
};

struct FragmentB {
    Word words[2];
};

struct FragmentPairB {
    FragmentB first;
    FragmentB second;
};

struct Accumulator {
    float values[4];
};

__device__ __forceinline__ FragmentA load_flash_a(const std::uint16_t* address) {
    FragmentA result{};
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(result.words[0]), "=r"(result.words[1]), "=r"(result.words[2]),
                   "=r"(result.words[3])
                 : "r"(static_cast<Word>(__cvta_generic_to_shared(address)))
                 : "memory");
    return result;
}

template <bool Transpose>
__device__ __forceinline__ FragmentB load_flash_b(const std::uint16_t* address) {
    FragmentB result{};
    const auto shared = static_cast<Word>(__cvta_generic_to_shared(address));
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(result.words[0]), "=r"(result.words[1])
                     : "r"(shared)
                     : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(result.words[0]), "=r"(result.words[1])
                     : "r"(shared)
                     : "memory");
    }
    return result;
}

template <bool Transpose>
__device__ __forceinline__ FragmentPairB load_flash_b_pair(const std::uint16_t* address) {
    FragmentPairB result{};
    const auto shared = static_cast<Word>(__cvta_generic_to_shared(address));
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(result.first.words[0]), "=r"(result.first.words[1]),
                       "=r"(result.second.words[0]), "=r"(result.second.words[1])
                     : "r"(shared)
                     : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(result.first.words[0]), "=r"(result.first.words[1]),
                       "=r"(result.second.words[0]), "=r"(result.second.words[1])
                     : "r"(shared)
                     : "memory");
    }
    return result;
}

__device__ __forceinline__ void flash_mma(Accumulator& sum, FragmentA lhs, FragmentB rhs) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum.values[0]), "+f"(sum.values[1]), "+f"(sum.values[2]), "+f"(sum.values[3])
        : "r"(lhs.words[0]), "r"(lhs.words[1]), "r"(lhs.words[2]), "r"(lhs.words[3]),
          "r"(rhs.words[0]), "r"(rhs.words[1]));
}

__device__ __forceinline__ void
flash_decode_vector(std::uint16_t* destination, const std::uint8_t* source, int scale, bool& bad) {
    const auto payload = *reinterpret_cast<const uint4*>(source);
    if (scale >= 15 && scale <= 148) {
        flash_store_vector<true>(destination, payload, scale, bad);
    } else {
        flash_store_vector<false>(destination, payload, scale, bad);
    }
}

struct FlashKeyRange {
    int first;
    int visible;
    int kv_head;
};

struct FlashQueryRange {
    int row;
    int head;
    int active_rows;
};

struct FlashLane {
    int query;
    int lane;
};

template <int Rows>
__device__ __forceinline__ void flash_prefetch(FlashPayload& raw, Attention request,
                                               FlashKeyRange range) {
    prefetch_payload<flash_keys, flash_threads<Rows>>(raw, request, {range.first, range.visible},
                                                      range.kv_head);
}

template <bool Async, int Rows>
__device__ void flash_stage_kv(FlashTile<Rows>& tile, const FlashPayload* raw, Attention request,
                               FlashKeyRange range) {
    const auto [first, visible, kv_head] = range;
    const int thread = static_cast<int>(threadIdx.x);
    const int channel = (thread % flash_token_lanes) * flash_vector_elements;
    const int group = channel / mxfp8_group_size;
    const int page = Async ? 0 : request.pages[first / mxfp8_page_size];
    const auto cache = request.cache;
    for (int index = thread / flash_token_lanes; index < flash_keys;
         index += flash_threads<Rows> / flash_token_lanes) {
        bool bad = false;
        if constexpr (Async) {
            flash_decode_vector(&tile.key[index][channel], &raw->key[index][channel],
                                raw->key_scale[index][group], bad);
            flash_decode_vector(&tile.value[index][channel], &raw->value[index][channel],
                                raw->value_scale[index][group], bad);
        } else if (index < visible) {
            const int token = (first + index) % mxfp8_page_size;
            const auto payload = payload_offset(cache.kv_heads, page, token, kv_head) + channel;
            const auto scale = scale_offset(
                cache.kv_heads,
                {.physical_page = page, .token = token, .head = kv_head, .group = group});
            flash_decode_vector(&tile.key[index][channel], cache.key_payload + payload,
                                cache.key_scales[scale], bad);
            flash_decode_vector(&tile.value[index][channel], cache.value_payload + payload,
                                cache.value_scales[scale], bad);
        } else {
            const auto zeros = make_uint4(0, 0, 0, 0);
            auto* key = reinterpret_cast<uint4*>(&tile.key[index][channel]);
            auto* value = reinterpret_cast<uint4*>(&tile.value[index][channel]);
            key[0] = key[1] = value[0] = value[1] = zeros;
        }
        const auto invalid = __ballot_sync(warp_mask, int{bad});
        if (channel == 0 && ((invalid >> (threadIdx.x & 16U)) & 0xffffU) != 0U) {
            atomicMin(&tile.bad_key, first + index);
        }
    }
}

template <bool Partial, int Rows>
__device__ void flash_stage_query(FlashTile<Rows>& tile, Attention request, FlashQueryRange range) {
    const auto [row, head, active_rows] = range;
    const int thread = static_cast<int>(threadIdx.x);
    const int warp = thread / 32;
    const int lane = thread % 32;
    if (threadIdx.x == 0) {
        tile.bad_key = INT_MAX;
    }
    for (int member = warp; member < Rows * ordered_heads; member += flash_threads<Rows> / 32) {
        const bool active = !Partial || member / ordered_heads < active_rows;
        const auto offset =
            row_offset(gqa_query_heads(request.cache.kv_heads), row + (member / ordered_heads),
                       head + (member % ordered_heads));
        bool bad = false;
#pragma unroll
        for (int channel = lane; channel < channels; channel += 32) {
            const unsigned int bits =
                active ? __bfloat16_as_ushort(request.queries[offset + channel]) : 0U;
            const unsigned magnitude = bits & 0x7fffU;
            const bool invalid = magnitude > 0x4e80U || (magnitude != 0U && magnitude < 0x80U);
            tile.query[member][channel] = invalid ? 0 : static_cast<std::uint16_t>(bits);
            bad |= invalid;
        }
        const auto invalid = __any_sync(warp_mask, bad);
        if (lane == 0) {
            tile.bad_query[member] = invalid;
        }
    }
}

constexpr int flash_score_fragments = flash_keys / 8;
constexpr int flash_value_fragments = flash_keys / 16;

template <int Rows>
__device__ __forceinline__ void flash_scores(const FlashTile<Rows>& tile, FlashLane fragment,
                                             Accumulator (&scores)[flash_score_fragments]) {
    const auto [query, lane] = fragment;
#pragma unroll 4
    for (int dim = 0; dim < channels; dim += 16) {
        const auto q = load_flash_a(&tile.query[query + (lane % 16)][dim + ((lane / 16) * 8)]);
        if constexpr (flash_paired_fragments<Rows>) {
            const auto* keys = &tile.key[(lane % 8) + ((lane / 16) * 8)]
                                        [dim + (static_cast<unsigned int>(lane) & 8U)];
#pragma unroll
            for (int group = 0; group < flash_score_fragments; group += 2) {
                const auto pair = load_flash_b_pair<false>(keys + group * 8 * flash_stride);
                flash_mma(scores[group], q, pair.first);
                flash_mma(scores[group + 1], q, pair.second);
            }
        } else {
            const auto* keys = &tile.key[lane % 8][dim + (static_cast<unsigned int>(lane) & 8U)];
#pragma unroll
            for (int group = 0; group < flash_score_fragments; ++group) {
                flash_mma(scores[group], q, load_flash_b<false>(keys + group * 8 * flash_stride));
            }
        }
    }
}

struct FlashScoreRange {
    int column;
    int count;
    bool full;
};

struct FlashHistory {
    float top;
    float bottom;
};

template <int Half, bool FastPrefix>
__device__ __forceinline__ float
flash_softmax(FlashScoreRange range, Accumulator (&scores)[flash_score_fragments],
              FragmentA (&probabilities)[flash_value_fragments], FlashSoftmax& state) {
    const auto [column, count, full] = range;
    float maximum = state.maximum;
    if (FastPrefix && full) {
#pragma unroll
        for (auto& accumulator : scores) {
#pragma unroll
            for (int item = 0; item < 2; ++item) {
                auto& score = accumulator.values[(Half * 2) + item];
                score *= softmax_scale;
                maximum = fmaxf(maximum, score);
            }
        }
    } else {
#pragma unroll
        for (int group = 0; group < flash_score_fragments; ++group) {
#pragma unroll
            for (int item = 0; item < 2; ++item) {
                const int token = (group * 8) + column + item;
                auto& score = scores[group].values[(Half * 2) + item];
                score = token < count ? score * softmax_scale : -CUDART_INF_F;
                maximum = fmaxf(maximum, score);
            }
        }
    }
    maximum = fmaxf(maximum, __shfl_xor_sync(warp_mask, maximum, 2, 4));
    maximum = fmaxf(maximum, __shfl_xor_sync(warp_mask, maximum, 1, 4));
    const float history = state.maximum == maximum ? 1.0F : __expf(state.maximum - maximum);
    float mass = 0.0F;
#pragma unroll
    for (int group = 0; group < flash_score_fragments; ++group) {
        float pair[2];
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const float score = scores[group].values[(Half * 2) + item];
            pair[item] = maximum == -CUDART_INF_F ? 0.0F : __expf(score - maximum);
            mass += pair[item];
        }
        auto& word = probabilities[group / 2].words[((group % 2) * 2) + Half];
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(word) : "f"(pair[0]), "f"(pair[1]));
    }
    mass += __shfl_xor_sync(warp_mask, mass, 2, 4);
    mass += __shfl_xor_sync(warp_mask, mass, 1, 4);
    state.mass = fmaf(state.mass, history, mass);
    state.maximum = maximum;
    return history;
}

template <int Rows>
__device__ __forceinline__ void
flash_values(const FlashTile<Rows>& tile, int lane, FlashHistory history,
             const FragmentA (&probabilities)[flash_value_fragments],
             Accumulator (&numerator)[channels / 8]) {
    const auto [top, bottom] = history;
    if (!flash_paired_fragments<Rows> ||
        __any_sync(warp_mask, int{top != 1.0F || bottom != 1.0F}) != 0) {
#pragma unroll
        for (auto& accumulator : numerator) {
            accumulator.values[0] *= top;
            accumulator.values[1] *= top;
            accumulator.values[2] *= bottom;
            accumulator.values[3] *= bottom;
        }
    }
#pragma unroll
    for (int fragment = 0; fragment < flash_value_fragments; ++fragment) {
        const int key = fragment * 16;
        if constexpr (flash_paired_fragments<Rows>) {
            const auto* values = &tile.value[key + (lane % 16)][(lane / 16) * 8];
#pragma unroll
            for (int column = 0; column < channels; column += 16) {
                const auto pair = load_flash_b_pair<true>(values + column);
                flash_mma(numerator[column / 8], probabilities[fragment], pair.first);
                flash_mma(numerator[(column / 8) + 1], probabilities[fragment], pair.second);
            }
        } else {
#pragma unroll
            for (int column = 0; column < channels; column += 8) {
                const auto v = load_flash_b<true>(&tile.value[key + (lane % 16)][column]);
                flash_mma(numerator[column / 8], probabilities[fragment], v);
            }
        }
    }
}

template <bool Partial>
__device__ void flash_store(Attention request, FlashQueryRange range, FlashLane fragment,
                            const FlashSoftmax (&state)[2],
                            const Accumulator (&numerator)[channels / 8]) {
    const auto [row, head, active_rows] = range;
    const auto [query, lane] = fragment;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int member = query + (lane / 4) + (half * 8);
        if constexpr (Partial) {
            if (member / ordered_heads >= active_rows) {
                continue;
            }
        }
        const auto output =
            row_offset(gqa_query_heads(request.cache.kv_heads), row + (member / ordered_heads),
                       head + (member % ordered_heads));
        const float inverse_mass = __frcp_rn(state[half].mass);
#pragma unroll
        for (int column = 0; column < channels; column += 8) {
            const int channel = column + ((lane % 4) * 2);
            const auto& sum = numerator[column / 8];
            const float left = sum.values[static_cast<std::ptrdiff_t>(half * 2)] * inverse_mass;
            const float right = sum.values[(half * 2) + 1] * inverse_mass;
            request.output[output + channel] = __float2bfloat16_rn(left);
            request.output[output + channel + 1] = __float2bfloat16_rn(right);
        }
    }
}

struct FlashVisibility {
    int position;
    int first;
    int active_rows;
};

template <bool Partial, int Rows>
__device__ __forceinline__ void
flash_attention_step(const FlashTile<Rows>& tile, FlashLane fragment, FlashVisibility visibility,
                     FlashSoftmax (&state)[2], Accumulator (&numerator)[channels / 8]) {
    const auto [query, lane] = fragment;
    const auto [position, first, active_rows] = visibility;
    const int member = query + (lane / 4);
    const int column = (lane % 4) * 2;
    const int visible = position + (member / ordered_heads) - first + 1;
    const int top_visible = !Partial || member / ordered_heads < active_rows ? visible : 0;
    const int bottom_visible =
        !Partial || (member + 8) / ordered_heads < active_rows ? visible + (8 / ordered_heads) : 0;
    const bool full = first + flash_keys <= position + (query / ordered_heads) + 1 &&
                      (!Partial || query + flash_mma_rows <= active_rows * ordered_heads);
    Accumulator scores[flash_score_fragments]{};
    flash_scores(tile, fragment, scores);
    FragmentA probabilities[flash_value_fragments];
    constexpr bool fast = flash_paired_fragments<Rows>;
    const auto top = flash_softmax<0, fast>({.column = column, .count = top_visible, .full = full},
                                            scores, probabilities, state[0]);
    const auto bottom = flash_softmax<1, fast>(
        {.column = column, .count = bottom_visible, .full = full}, scores, probabilities, state[1]);
    flash_values(tile, lane, {.top = top, .bottom = bottom}, probabilities, numerator);
}

template <int Rows>
__device__ __forceinline__ void flash_protect_rows(const FlashTile<Rows>& tile,
                                                   OrderedScratch& fallback, Attention request,
                                                   FlashQueryRange range) {
    const auto [row, head, active_rows] = range;
    const int position = request.position + row;
    for (int offset = 0; offset < active_rows; ++offset) {
        if (position + offset >= tile.bad_key || tile.bad_query[offset * ordered_heads] != 0 ||
            tile.bad_query[(offset * ordered_heads) + 1] != 0) {
            protected_attention(fallback, request, row + offset, head);
        }
    }
}

template <int Rows, bool Partial, bool Async>
__device__ __forceinline__ void flash_attention_tile(Attention request, int rows, int row, int head,
                                                     FlashTile<Rows>& tile,
                                                     OrderedScratch& fallback) {
    auto* raw = Async ? reinterpret_cast<FlashPayload*>(&tile + 1) : nullptr;
    const int position = request.position + row;
    const int thread = static_cast<int>(threadIdx.x);
    const FlashLane fragment{.query = (thread / 32) * flash_mma_rows, .lane = thread % 32};
    const int active_rows = Partial ? min(Rows, rows - row) : Rows;
    const FlashQueryRange query_range{.row = row, .head = head, .active_rows = active_rows};
    const int last = position + active_rows;
    const int kv_head = head / ratio;
    Accumulator numerator[channels / 8]{};
    FlashSoftmax state[2]{{-CUDART_INF_F, 0.0F}, {-CUDART_INF_F, 0.0F}};
    if constexpr (Async) {
        flash_prefetch<Rows>(*raw, request,
                             {.first = 0, .visible = min(flash_keys, last), .kv_head = kv_head});
    }
    flash_stage_query<Partial>(tile, request, query_range);
    if constexpr (Async) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    for (int first = 0; first < last; first += flash_keys) {
        flash_stage_kv<Async>(
            tile, raw, request,
            {.first = first, .visible = min(flash_keys, last - first), .kv_head = kv_head});
        __syncthreads();
        const int next = first + flash_keys;
        if constexpr (Async) {
            if (next < last) {
                flash_prefetch<Rows>(
                    *raw, request,
                    {.first = next, .visible = min(flash_keys, last - next), .kv_head = kv_head});
            }
        }
        if (threadIdx.x < flash_math_threads<Rows>) {
            flash_attention_step<Partial>(
                tile, fragment, {.position = position, .first = first, .active_rows = active_rows},
                state, numerator);
        }
        if constexpr (Async) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
    }
    if (threadIdx.x < flash_math_threads<Rows>) {
        flash_store<Partial>(request, query_range, fragment, state, numerator);
    }
    const bool bad_query = thread < Rows * ordered_heads && tile.bad_query[thread] != 0;
    if (__syncthreads_or(static_cast<int>(bad_query)) != 0 || tile.bad_key < last) {
        flash_protect_rows(tile, fallback, request, query_range);
    }
}

template <int Rows, bool Partial, bool Async>
__launch_bounds__(flash_threads<Rows>, 1)
    __global__ void flash_prefill_attention(Attention request, int rows) {
    alignas(16) extern __shared__ unsigned char shared[];
    __shared__ OrderedScratch fallback;
    flash_attention_tile<Rows, Partial, Async>(
        request, rows, blockIdx.x * Rows, blockIdx.y * ordered_heads,
        *reinterpret_cast<FlashTile<Rows>*>(shared), fallback);
}

constexpr int min_long_prefix = 4096;

template <int Rows, bool Partial>
__launch_bounds__(flash_threads<Rows>, 1)
    __global__ void batched_paged_attention(const __grid_constant__ PagedAttentionBatch batch) {
    alignas(16) extern __shared__ unsigned char batch_shared[];
    __shared__ OrderedScratch fallback;
    const int tile = static_cast<int>(blockIdx.x);
    const int index = batch.locate(tile);
    flash_attention_tile<Rows, Partial, true>(
        batch.requests[index], batch.rows[index], batch.row(tile, index, Rows),
        blockIdx.y * ordered_heads, *reinterpret_cast<FlashTile<Rows>*>(batch_shared), fallback);
}

template <int Rows, bool Partial>
std::optional<cudaError_t> launch_paged_batch(PagedAttentionBatch& batch, int shared_limit,
                                              cudaStream_t stream) {
    const auto kernel = batched_paged_attention<Rows, Partial>;
    constexpr auto bytes = sizeof(FlashTile<Rows>) + sizeof(FlashPayload);
    cudaFuncAttributes attributes{};
    auto status = cudaFuncGetAttributes(&attributes, kernel);
    if (status != cudaSuccess) {
        return status;
    }
    if (static_cast<std::size_t>(shared_limit) < bytes + attributes.sharedSizeBytes) {
        return std::nullopt;
    }
    status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (status != cudaSuccess) {
        return status;
    }
    int tiles = 0;
    for (int index = 0; index < batch.count; ++index) {
        tiles += (batch.rows[index] + Rows - 1) / Rows;
        batch.tile_end[index] = tiles;
    }
    void* args[] = {&batch};
    return cudaLaunchKernel(kernel, dim3(tiles, gqa_head_pairs(batch.requests[0].cache)),
                            flash_threads<Rows>, args, bytes, stream);
}

template <bool Async> auto regular_flash_kernel(bool partial) {
    return partial ? flash_prefill_attention<flash_rows, true, Async>
                   : flash_prefill_attention<flash_rows, false, Async>;
}

struct FlashLaunchShape {
    int rows;
    int threads;
    std::size_t bytes;
};

template <int Rows, bool Async> constexpr FlashLaunchShape flash_launch_shape() {
    return {
        .rows = Rows,
        .threads = flash_threads<Rows>,
        .bytes = sizeof(FlashTile<Rows>) + (Async ? sizeof(FlashPayload) : 0),
    };
}

template <typename Launch>
std::optional<cudaError_t> launch_long_flash(int tile_rows, const Launch& launch) {
    switch (tile_rows) {
    case flash_short_rows:
        return launch(flash_prefill_attention<flash_short_rows, true, true>,
                      flash_launch_shape<flash_short_rows, true>());
    case flash_medium_rows:
        return launch(flash_prefill_attention<flash_medium_rows, true, true>,
                      flash_launch_shape<flash_medium_rows, true>());
    case flash_wide_rows:
        return launch(flash_prefill_attention<flash_wide_rows, true, true>,
                      flash_launch_shape<flash_wide_rows, true>());
    default:
        return std::nullopt;
    }
}

struct PagedBatchShape {
    int rows;
    bool partial;
};

std::optional<PagedBatchShape> prepare_paged_batch(PagedAttentionBatch& batch,
                                                   const decoder::PagedPrefillSequence* sequences,
                                                   int multiprocessors, bool ragged) {
    const auto& first = sequences[0];
    PagedBatchShape shape{};
    for (int index = 0; index < batch.count; ++index) {
        const auto& sequence = sequences[index];
        const auto& cache = sequence.cache;
        const bool lane_ragged = default_ragged_prefill(cache, sequence.position, sequence.rows);
        if (lane_ragged != ragged || (ragged && sequence.rows > 384)) {
            return std::nullopt;
        }
        if (ragged) {
            continue;
        }
        const int rows =
            sequence.position >= min_long_prefix
                ? long_flash_tile_rows(sequence.rows, multiprocessors / gqa_head_pairs(first.cache))
                : flash_rows;
        const bool partial = rows != flash_rows || sequence.rows % flash_rows != 0;
        if ((rows != flash_rows && rows != flash_short_rows) ||
            (index != 0 && (shape.rows != rows || shape.partial != partial))) {
            return std::nullopt;
        }
        shape = {.rows = rows, .partial = partial};
        batch.requests[index] = {
            cache,           sequence.pages.device_pages, sequence.position, sequence.queries,
            sequence.output,
        };
        batch.rows[index] = sequence.rows;
    }
    return shape;
}

}

namespace gqa_prefill {

std::optional<cudaError_t> launch_flash_prefill(Attention request, int rows, cudaStream_t stream) {
    int device = 0;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) {
        return status;
    }
    int shared_limit = 0;
    status = cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (status != cudaSuccess) {
        return status;
    }
    void* args[] = {&request, &rows};
    const bool partial = rows % flash_rows != 0;
    const bool aligned_scales = (reinterpret_cast<std::uintptr_t>(request.cache.key_scales) |
                                 reinterpret_cast<std::uintptr_t>(request.cache.value_scales)) %
                                    8 ==
                                0;
    const auto launch = [&](auto kernel, FlashLaunchShape shape) -> std::optional<cudaError_t> {
        const auto [tile_rows, threads, bytes] = shape;
        cudaFuncAttributes attributes{};
        status = cudaFuncGetAttributes(&attributes, kernel);
        if (status != cudaSuccess) {
            return status;
        }
        if (static_cast<std::size_t>(shared_limit) < bytes + attributes.sharedSizeBytes) {
            return std::nullopt;
        }
        status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (status != cudaSuccess) {
            return status;
        }
        const dim3 blocks((rows + tile_rows - 1) / tile_rows, gqa_head_pairs(request.cache));
        return cudaLaunchKernel(kernel, blocks, threads, args, bytes, stream);
    };
    if (aligned_scales && rows == flash_chunk && request.position >= flash_chunk) {
        if (const auto wide = launch(flash_prefill_attention<flash_wide_rows, true, true>,
                                     flash_launch_shape<flash_wide_rows, true>())) {
            return wide;
        }
    }
    if (aligned_scales && rows < flash_chunk && request.position >= min_long_prefix) {
        int multiprocessors = 0;
        status = cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
        if (status != cudaSuccess) {
            return status;
        }
        const int tile_rows =
            long_flash_tile_rows(rows, multiprocessors / gqa_head_pairs(request.cache));
        if (const auto long_tile = launch_long_flash(tile_rows, launch)) {
            return long_tile;
        }
    }
    if (aligned_scales) {
        if (const auto regular = launch(regular_flash_kernel<true>(partial),
                                        flash_launch_shape<flash_rows, true>())) {
            return regular;
        }
    }
    return launch(regular_flash_kernel<false>(partial), flash_launch_shape<flash_rows, false>());
}

}

using namespace gqa_prefill;

std::optional<cudaError_t> decoder::try_batched_paged_prefill(const PagedPrefillSequence* sequences,
                                                              int count, cudaStream_t stream) {
    if (sequences == nullptr || count < 2 || count > paged_batch_sequences) {
        return std::nullopt;
    }
    int device = 0;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) {
        return status;
    }
    int multiprocessors = 0;
    status = cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
    if (status != cudaSuccess) {
        return status;
    }
    PagedAttentionBatch batch{};
    batch.count = count;
    const auto& first = sequences[0];
    const bool ragged = default_ragged_prefill(first.cache, first.position, first.rows);
    constexpr int early_grouped_min_position = 4096;
    bool early_ragged = count <= 3 && multiprocessors == 148;
    bool below_ragged_floor = false;
    for (int index = 0; index < count; ++index) {
        const auto& sequence = sequences[index];
        if (sequence.cache.kv_heads != first.cache.kv_heads ||
            !valid_paged_prefill_sequence(sequence, min_flash_rows, max_multirow_visible_tokens)) {
            return std::nullopt;
        }
        early_ragged =
            early_ragged && sequence.rows == 256 && sequence.position >= early_grouped_min_position;
        below_ragged_floor |= sequence.position < default_ragged_min_position;
    }
    if (early_ragged && below_ragged_floor) {
        if (const auto result = launch_batched_ragged_tmem(sequences, count, stream)) {
            return result;
        }
    }
    const auto shape = prepare_paged_batch(batch, sequences, multiprocessors, ragged);
    if (!shape) {
        return std::nullopt;
    }
    if (ragged) {
        return launch_batched_ragged_tmem(sequences, count, stream);
    }
    int shared_limit = 0;
    status = cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (status != cudaSuccess) {
        return status;
    }
    if (shape->rows == flash_short_rows) {
        return launch_paged_batch<flash_short_rows, true>(batch, shared_limit, stream);
    }
    return shape->partial ? launch_paged_batch<flash_rows, true>(batch, shared_limit, stream)
                          : launch_paged_batch<flash_rows, false>(batch, shared_limit, stream);
}

std::optional<cudaError_t>
decoder::try_batched_partial_paged_prefill(const PagedPrefillSequence* sequences, int count,
                                           cudaStream_t stream) {
    if (sequences == nullptr || count != staged_prefill_batch_size)
        return std::nullopt;
    const int rows = sequences[0].rows;
    if (rows != 256 && rows != 512)
        return std::nullopt;
    for (int index = 0; index < count; ++index) {
        const auto& sequence = sequences[index];
        if (sequence.rows != rows ||
            !default_ragged_prefill(sequence.cache, sequence.position, sequence.rows) ||
            !valid_paged_prefill_sequence(sequence, min_flash_rows, max_multirow_visible_tokens)) {
            return std::nullopt;
        }
    }
    const auto submitted = launch_batched_ragged_tmem(sequences, count, stream);
    if (!submitted)
        return std::nullopt;
    const auto recorded = cudaGetLastError();
    return *submitted == cudaSuccess ? recorded : *submitted;
}

}
