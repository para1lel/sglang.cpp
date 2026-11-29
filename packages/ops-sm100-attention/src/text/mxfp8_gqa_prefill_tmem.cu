#include "sglang/text/gqa/tmem_ops.cuh"
#include "sglang/ops/cuda_status.h"
#include <algorithm>
#include <climits>
#include <cudaTypedefs.h>

namespace sglang {

using namespace gqa_prefill;
using namespace gqa_prefill::tmem;

namespace {

struct FlashCoordinates {
    int channel;
    int row;
};

__device__ void flash_tma_copy(const CUtensorMap* map, void* destination, Word barrier,
                               FlashCoordinates at) {
    const auto shared = static_cast<Word>(__cvta_generic_to_shared(destination));
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"(shared),
                 "l"(map), "r"(at.channel), "r"(at.row), "r"(barrier)
                 : "memory");
}

template <int Issuer = 0>
__device__ void flash_tma_prefetch(FlashPayload& raw, Attention request, int first, int kv_head,
                                   const CUtensorMap* keys, const CUtensorMap* values,
                                   Word barrier) {
    if (threadIdx.x == Issuer) {
        const int logical_page = first / mxfp8_page_size;
        const int row = (request.pages[logical_page] * mxfp8_page_size) + (first % mxfp8_page_size);
        asm volatile(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(barrier),
            "r"(static_cast<Word>(sizeof(FlashPayload)))
            : "memory");
        flash_tma_copy(keys, raw.key, barrier, {kv_head * channels, row});
        flash_tma_copy(values, raw.value, barrier, {kv_head * channels, row});
    }
}

struct KvChunk {
    int first;
    int count;
};

template <bool Key, bool Partial = false, typename Decoded>
__device__ void tmem_stage_kv(Decoded& decoded, int& bad_key, const FlashPayload& payload,
                              Attention request, int kv_head, KvChunk chunk) {
    constexpr int vector_elements = 16;
    constexpr int token_lanes = channels / vector_elements;
    const int producer = static_cast<int>(threadIdx.x) - flash_queries;
    const int vector = producer % token_lanes;
    const int channel = vector * vector_elements;
    const int page = request.pages[chunk.first / mxfp8_page_size];
    const auto* scales = Key ? request.cache.key_scales : request.cache.value_scales;
    const auto* bytes = Key ? request.cache.key_payload : request.cache.value_payload;
    const auto& raw = Key ? payload.key : payload.value;
    for (int index = producer / token_lanes; index < flash_keys;
         index += tmem_producers / token_lanes) {
        const int sub = channel / tmem_swizzle;
        const int column = channel % tmem_swizzle;
        const int low = tmem_swizzled(index, column);
        const int high = tmem_swizzled(index, column + 8);
        const int token = (chunk.first + index) % mxfp8_page_size;
        const auto scale = scale_offset(request.cache.kv_heads,
                                        {page, token, kv_head, channel / mxfp8_group_size});
        bool bad = false;
        uint4 packed[2]{};
        if (!Partial || index < chunk.count) {
            const auto data =
                Partial ? *reinterpret_cast<const uint4*>(
                              bytes + payload_offset(request.cache.kv_heads, page, token, kv_head) +
                              channel)
                        : raw[index][vector];
            tmem_decode(reinterpret_cast<std::uint16_t*>(packed), data, scales[scale], bad);
        }
        *reinterpret_cast<uint4*>(&decoded[sub][index][low]) = packed[0];
        *reinterpret_cast<uint4*>(&decoded[sub][index][high]) = packed[1];
        const auto invalid = __ballot_sync(warp_mask, bad);
        if (channel == 0 && ((invalid >> (static_cast<Word>(producer) & 16U)) & 0xffffU) != 0) {
            atomicMin(&bad_key, chunk.first + index);
        }
    }
}

__device__ __forceinline__ void tmem_softmax_tile(TmemFlashTile& tile, TmemSoftmaxChunk chunk,
                                                  Word mma, FlashSoftmax& state) {
    tmem_mma_wait({mma, 0});
    const float history = tmem_softmax_chunk<true>(tile.probability, chunk, state);
    if (chunk.first != 0) {
        tmem_correct_output({chunk.row_address, history});
    }
    asm volatile("tcgen05.fence::before_thread_sync;\n"
                 "fence.proxy.async.shared::cta;" ::
                     : "memory");
}

template <bool Key, bool Ragged>
__device__ __forceinline__ void tmem_stage_tile(TmemFlashTile& tile, Attention request, int first,
                                                int end, int kv_head, int buffer, Word copy) {
    auto& decoded = Key ? tile.key : tile.value;
    if constexpr (Ragged) {
        if (end - first < flash_keys) {
            tmem_stage_kv<Key, true>(decoded, tile.bad_key, tile.raw[buffer], request, kv_head,
                                     {first, end - first});
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            return;
        }
    }
    if constexpr (Key) {
        tmem_copy_wait({copy, static_cast<Word>(buffer)});
    }
    tmem_stage_kv<Key>(decoded, tile.bad_key, tile.raw[buffer], request, kv_head,
                       {first, flash_keys});
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

template <int Barrier, int Count, int Leader>
__device__ __forceinline__ void pipeline_publish(unsigned long long& ready) {
    asm volatile("fence.proxy.async.shared::cta;\n"
                 "bar.sync %0, %1;" ::"n"(Barrier),
                 "n"(Count)
                 : "memory");
    if (threadIdx.x == Leader) {
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(tmem_smem(&ready))
                     : "memory");
    }
}

__device__ void pipeline_issue(TmemPipelineTile& tile, int chunks) {
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const auto index = static_cast<Word>(chunk);
        const Word stage = index & 1U;
        const Word phase = (index >> 1U) & 1U;
        if (chunk + 1 < chunks) {
            tmem_copy_wait({tmem_smem(&tile.key_ready), stage ^ 1U});
            tmem_query_key<false, false, pipeline_members>(
                tile, {
                          tmem_smem(&tile.scores_ready[1U - stage]),
                          tmem_scores + ((1U - stage) * flash_keys),
                      });
        }
        tmem_copy_wait({tmem_smem(&tile.operands_ready[stage]), phase});
        tmem_probability_value<false, pipeline_members>(
            tile.tmem, tile.probability[stage], tile.value[stage],
            tmem_smem(&tile.output_ready[stage]), chunk != 0);
    }
}

struct PipelineChunk {
    int index;
    int end;
};

template <bool Key>
__device__ void pipeline_decode(TmemPipelineTile& tile, Attention request, int kv_head,
                                PipelineChunk chunk, Word copy) {
    const int first = chunk.index * flash_keys;
    const Word stage = static_cast<Word>(chunk.index) & 1U;
    auto& decoded = Key ? tile.key : tile.value[stage];
    if (chunk.end - first < flash_keys) {
        tmem_stage_kv<Key, true>(decoded, tile.bad_key, tile.raw[stage], request, kv_head,
                                 {first, chunk.end - first});
        return;
    }
    if constexpr (Key) {
        tmem_copy_wait({copy, stage});
    }
    tmem_stage_kv<Key>(decoded, tile.bad_key, tile.raw[stage], request, kv_head,
                       {first, flash_keys});
}

__device__ void pipeline_produce(TmemPipelineTile& tile, Attention request, int kv_head, int end,
                                 const CUtensorMap* keys, const CUtensorMap* values) {
    const Word copy = tmem_smem(&tile.copy_ready);
    flash_tma_prefetch<flash_queries>(tile.raw[0], request, 0, kv_head, keys, values, copy);
    pipeline_decode<true>(tile, request, kv_head, {0, end}, copy);
    pipeline_publish<1, tmem_producers, flash_queries>(tile.key_ready);
    if (2 * flash_keys <= end) {
        flash_tma_prefetch<flash_queries>(tile.raw[1], request, flash_keys, kv_head, keys, values,
                                          copy);
    }
    for (int first = 0, chunk = 0; first < end; first += flash_keys, ++chunk) {
        const auto index = static_cast<Word>(chunk);
        const Word stage = index & 1U;
        const Word phase = (index >> 1U) & 1U;
        if (chunk >= 2) {
            tmem_mma_wait({tmem_smem(&tile.output_ready[stage]), phase ^ 1});
        }
        pipeline_decode<false>(tile, request, kv_head, {chunk, end}, copy);
        pipeline_publish<1, tmem_producers, flash_queries>(tile.operands_ready[stage]);
        if (first + flash_keys < end) {
            tmem_mma_wait({tmem_smem(&tile.scores_ready[stage]), phase});
            pipeline_decode<true>(tile, request, kv_head, {chunk + 1, end}, copy);
            pipeline_publish<1, tmem_producers, flash_queries>(tile.key_ready);
            if (first + (3 * flash_keys) <= end) {
                flash_tma_prefetch<flash_queries>(tile.raw[stage], request,
                                                  first + (2 * flash_keys), kv_head, keys, values,
                                                  copy);
            }
        }
    }
}

__device__ void pipeline_softmax(TmemPipelineTile& tile, Attention request, TmemRows rows,
                                 int warp) {
    const int position = request.position + rows.row;
    const int end = position + rows.count;
    const Word address = tile.tmem + ((static_cast<Word>(warp) * 32U) << 16U);
    const int lane = static_cast<int>(threadIdx.x % 32U);
    const int member = lane < 16 ? (warp * 16) + lane : -1;
    FlashSoftmax state{-CUDART_INF_F, 0.0F};
    for (int first = 0, chunk = 0; first < end; first += flash_keys, ++chunk) {
        const auto index = static_cast<Word>(chunk);
        const Word stage = index & 1U;
        const Word phase = (index >> 1U) & 1U;
        tmem_mma_wait({tmem_smem(&tile.scores_ready[stage]), phase});
        if (chunk >= 2) {
            tmem_mma_wait({tmem_smem(&tile.output_ready[stage]), phase ^ 1});
        }
        const float history = tmem_softmax_chunk<true>(
            tile.probability[stage],
            {address, position, first, tmem_scores + (stage * flash_keys), member}, state);
        if (chunk != 0) {
            tmem_mma_wait({tmem_smem(&tile.output_ready[1U - stage]), ((index - 1U) >> 1U) & 1U});
            tmem_correct_output({address, history});
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        pipeline_publish<2, flash_queries, 0>(tile.operands_ready[stage]);
    }
    const auto last = static_cast<Word>((end - 1) / flash_keys);
    tmem_mma_wait({tmem_smem(&tile.output_ready[last & 1U]), (last >> 1U) & 1U});
    tmem_store_output(address, state, request, rows, member);
}

__launch_bounds__(pipeline_threads, 1)
    __global__ void tmem_pipeline_attention(Attention request,
                                            const __grid_constant__ CUtensorMap key_map,
                                            const __grid_constant__ CUtensorMap value_map,
                                            int rows) {
    extern __shared__ TmemPipelineTile shared_pipeline[];
    auto& tile = shared_pipeline[0];
    const int row = static_cast<int>(blockIdx.x) * pipeline_rows;
    const int head = static_cast<int>(blockIdx.y) * ordered_heads;
    const int position = request.position + row;
    const int active = min(pipeline_rows, rows - row);
    const int end = position + active;
    const int warp = static_cast<int>(threadIdx.x / 32U);
    tmem_initialize(tile, warp, {tmem_smem(&tile.copy_ready), tmem_smem(&tile.scores_ready[0])});
    if (threadIdx.x == 0) {
        pipeline_init(tile.key_ready, 1);
        pipeline_init(tile.scores_ready[1], 1);
        for (int stage = 0; stage < 2; ++stage) {
            pipeline_init(tile.output_ready[stage], 1);
            pipeline_init(tile.operands_ready[stage], 2);
        }
    }
    if (threadIdx.x < tmem_threads) {
        tmem_stage_query<pipeline_members>(tile, request, {row, head, active});
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x < flash_queries) {
        pipeline_softmax(tile, request, {row, head, active}, warp);
    } else if (threadIdx.x < tmem_threads) {
        pipeline_produce(tile, request, head / ratio, end, &key_map, &value_map);
    } else if (threadIdx.x == tmem_threads) {
        tmem_copy_wait({tmem_smem(&tile.key_ready), 0});
        tmem_query_key<false, false, pipeline_members>(tile, {tmem_smem(&tile.scores_ready[0])});
        pipeline_issue(tile, (end + flash_keys - 1) / flash_keys);
    }
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tile.tmem),
                     "r"(tmem_cols)
                     : "memory");
    }
    tmem_repair_ordered(tile, request, {row, head, active});
}

cudaError_t launch_pipeline(Attention& request, CUtensorMap& keys, CUtensorMap& values, int rows,
                            cudaStream_t stream) {
    void* args[] = {&request, &keys, &values, &rows};
    const dim3 blocks((rows + pipeline_rows - 1) / pipeline_rows, gqa_head_pairs(request.cache));
    return cudaLaunchKernel(tmem_pipeline_attention, blocks, pipeline_threads, args,
                            sizeof(TmemPipelineTile), stream);
}

template <bool Ragged>
__device__ __forceinline__ void tmem_flash_tile(TmemFlashTile& tile, Attention request,
                                                const CUtensorMap& key_map,
                                                const CUtensorMap& value_map, int rows, int row) {
    const int active_rows = Ragged ? min(flash_rows, rows - row) : flash_rows;
    const int head = static_cast<int>(blockIdx.y) * ordered_heads;
    const int position = request.position + row;
    const int end = position + active_rows;
    const int kv_head = head / ratio;
    const int warp = static_cast<int>(threadIdx.x / 32U);
    const bool softmax = warp < flash_queries / 32;
    const Word copy = tmem_smem(&tile.copy_ready);
    const Word mma = tmem_smem(&tile.mma_ready);
    tmem_initialize(tile, warp, {copy, mma});
    tmem_stage_query(tile, request, {row, head, active_rows});
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const Word row_address = tile.tmem + ((static_cast<Word>(warp) * 32U) << 16U);
    FlashSoftmax state{-CUDART_INF_F, 0.0F};
    if (!Ragged || end >= flash_keys) {
        flash_tma_prefetch(tile.raw[0], request, 0, kv_head, &key_map, &value_map, copy);
    }
    if (!softmax) {
        tmem_stage_tile<true, Ragged>(tile, request, 0, end, kv_head, 0, copy);
    }
    __syncthreads();
    for (int first = 0; first < end; first += flash_keys) {
        const int next = first + flash_keys;
        const int buffer = (first / flash_keys) % 2;
        if (next < end && (!Ragged || end - next >= flash_keys)) {
            flash_tma_prefetch(tile.raw[1 - buffer], request, next, kv_head, &key_map, &value_map,
                               copy);
        }
        if (threadIdx.x == 0) {
            tmem_query_key(tile, {mma});
        }
        if (softmax) {
            tmem_softmax_tile(tile, {row_address, position, first}, mma, state);
        } else {
            tmem_stage_tile<false, Ragged>(tile, request, first, end, kv_head, buffer, copy);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            tmem_probability_value(tile.tmem, tile.probability, tile.value, mma, first != 0);
        }
        if (!softmax && next < end) {
            tmem_stage_tile<true, Ragged>(tile, request, next, end, kv_head, 1 - buffer, copy);
        }
        tmem_mma_wait({mma, 1});
        __syncthreads();
    }
    if (softmax) {
        tmem_store_output(row_address, state, request, {row, head, active_rows});
    }
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tile.tmem),
                     "r"(tmem_cols)
                     : "memory");
    }
    tmem_repair_ordered(tile, request, {row, head, active_rows});
}

template <bool Ordered, bool Ragged>
__launch_bounds__(tmem_threads, 1)
    __global__ void tmem_flash_attention(Attention request,
                                         const __grid_constant__ CUtensorMap key_map,
                                         const __grid_constant__ CUtensorMap value_map, int rows) {
    static_assert(Ordered);
    alignas(1024) extern __shared__ unsigned char flash_shared[];
    tmem_flash_tile<Ragged>(*reinterpret_cast<TmemFlashTile*>(flash_shared), request, key_map,
                            value_map, rows, static_cast<int>(blockIdx.x) * flash_rows);
}

struct RawPrefillPair {
    Attention lanes[2];
    CUtensorMap keys[2]{};
    CUtensorMap values[2]{};
    int rows[2]{};
};

__global__ __launch_bounds__(tmem_threads, 1) void tmem_flash_attention_pair(
    const __grid_constant__ RawPrefillPair requests) {
    alignas(1024) extern __shared__ unsigned char flash_pair_shared[];
    const int lane = static_cast<int>(blockIdx.z);
    const int row = static_cast<int>(blockIdx.x) * flash_rows;
    if (row >= requests.rows[lane])
        return;
    tmem_flash_tile<true>(*reinterpret_cast<TmemFlashTile*>(flash_pair_shared),
                          requests.lanes[lane], requests.keys[lane], requests.values[lane],
                          requests.rows[lane], row);
}

struct PairCoordinates {
    int channel;
    int token;
    int page;
};

__device__ void pair_copy_payload(const CUtensorMap* map, void* destination, Word barrier,
                                  PairCoordinates at) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];" ::"r"(tmem_smem(destination)),
                 "l"(map), "r"(at.channel), "r"(at.token), "r"(at.page * pair_page_halves),
                 "r"(barrier)
                 : "memory");
}

struct PairHead {
    int kv_head;
    int rank;
};

template <int Issuer = 0>
__device__ void pair_prefetch(PairPayload& raw, Attention request, const PairMaps& maps, int first,
                              PairHead group, Word barrier) {
    if (threadIdx.x == Issuer) {
        const int page = request.pages[first / mxfp8_page_size];
        const int head = group.kv_head * channels;
        const int scales = (page * request.cache.kv_heads) + group.kv_head;
        asm volatile(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(barrier),
            "r"(static_cast<Word>(sizeof(PairPayload)))
            : "memory");
        pair_copy_payload(&maps.keys, raw.key, barrier, {head, group.rank * pair_key_rows, page});
        pair_copy_payload(&maps.values, raw.value, barrier,
                          {head + (group.rank * pair_value_channels), 0, page});
        flash_tma_copy(&maps.key_scales, raw.key_scales, barrier, {0, scales});
        flash_tma_copy(&maps.value_scales, raw.value_scales, barrier, {0, scales});
    }
}

struct PairChunk {
    int first;
    int full_end;
    int end;
};

struct PairVector {
    int half;
    int row;
    int vector;
    int scale_channel;
    int token;
};

template <bool Key>
__device__ __forceinline__ void
pair_decode_payload(std::uint16_t* output, const PairPayload& payload, PairVector at, bool& bad) {
    constexpr int value_swizzle_rows = pair_value_swizzle / sizeof(uint4);
    const auto* scales = Key ? payload.key_scales : payload.value_scales;
    const int scale = ((at.token % mxfp8_group_size) * (pair_scale_bytes / mxfp8_group_size)) +
                      ((at.token / mxfp8_group_size) * mxfp8_groups) +
                      (at.scale_channel / mxfp8_group_size);
    const Word value_column =
        static_cast<Word>(at.vector) ^ static_cast<Word>(at.row % value_swizzle_rows);
    const uint4 data = Key ? payload.key[at.half][at.row][at.vector]
                           : payload.value[at.half][at.row][value_column];
    tmem_decode(output, data, scales[scale], bad);
}

struct PairInputLane {
    int row;
    int vector;
};

template <bool Key, int TokenLanes>
__device__ __forceinline__ PairInputLane pair_input_lane(int producer) {
    constexpr int vectors_per_subtile = tmem_swizzle / 16;
    const auto row = static_cast<Word>(producer / TokenLanes);
    const int vector = producer % TokenLanes;
    if constexpr (Key) {
        return {static_cast<int>(row), vector};
    }
    constexpr Word paired_row_bits = static_cast<Word>(vectors_per_subtile) | 1U;
    const Word row_swizzle = static_cast<Word>(vector / vectors_per_subtile) * paired_row_bits;
    return {
        static_cast<int>(row ^ row_swizzle),
        (vector % vectors_per_subtile) + (static_cast<int>(row & 1U) * vectors_per_subtile),
    };
}

template <bool Key, bool PartialPage>
__device__ void pair_stage_kv(PairTile& tile, const PairPayload& payload, const Attention& request,
                              PairHead group, PairChunk chunk, Word stage = 0) {
    constexpr int vector_elements = 16;
    constexpr int width = Key ? channels : pair_value_channels;
    constexpr int row_count = Key ? pair_key_rows : flash_keys;
    constexpr int token_lanes = width / vector_elements;
    constexpr Word lane_mask = static_cast<Word>(token_lanes) - 1U;
    const int producer = static_cast<int>(threadIdx.x) - flash_queries;
    const auto [first_row, vector] = pair_input_lane<Key, token_lanes>(producer);
    const int channel = vector * vector_elements;
    const int scale_channel = channel + (Key ? 0 : group.rank * pair_value_channels);
    const int half = (chunk.first / flash_keys) % pair_page_halves;
    const bool tail = PartialPage && chunk.first >= chunk.full_end;
    const int page = tail ? request.pages[chunk.first / mxfp8_page_size] : 0;
    for (int index = first_row; index < row_count; index += tmem_producers / token_lanes) {
        const int sub = channel / tmem_swizzle;
        const int column = channel % tmem_swizzle;
        const int low = tmem_swizzled(index, column);
        const int high = tmem_swizzled(index, column + 8);
        const int logical = chunk.first + index + (Key ? group.rank * pair_key_rows : 0);
        const int token = logical % mxfp8_page_size;
        bool bad = false;
        uint4 packed[2];
        auto* decoded = reinterpret_cast<std::uint16_t*>(packed);
        if (tail) {
            if (logical < chunk.end) {
                pair_decode_tail<Key>(decoded, request.cache, page, token, group.kv_head,
                                      scale_channel, bad);
            } else {
                packed[0] = {};
                packed[1] = {};
            }
        } else {
            pair_decode_payload<Key>(decoded, payload, {half, index, vector, scale_channel, token},
                                     bad);
        }
        if constexpr (Key) {
            *reinterpret_cast<uint4*>(&tile.key[sub][index][low]) = packed[0];
            *reinterpret_cast<uint4*>(&tile.key[sub][index][high]) = packed[1];
            const Word active = __ballot_sync(warp_mask, bad);
            const Word lane_base = (static_cast<Word>(producer) % 32U) & ~lane_mask;
            if (vector == 0 &&
                ((active >> lane_base) & ((1U << static_cast<Word>(token_lanes)) - 1U)) != 0) {
                atomicMin(&tile.bad_key, logical);
            }
        } else {
            *reinterpret_cast<uint4*>(&tile.value[stage][sub][index][low]) = packed[0];
            *reinterpret_cast<uint4*>(&tile.value[stage][sub][index][high]) = packed[1];
            if (bad) {
                atomicMin(&tile.bad_key, logical);
            }
        }
    }
}

__device__ __forceinline__ void pair_softmax(PairTile& tile, Attention request, TmemRows rows,
                                             int end) {
    const Word warp = threadIdx.x / 32U;
    const int position = request.position + rows.row;
    const Word row_address = tile.tmem + ((warp * 32U) << 16U);
    FlashSoftmax state{-CUDART_INF_F, 0.0F};
    for (int first = 0, chunk = 0; first < end; first += flash_keys, ++chunk) {
        const auto index = static_cast<Word>(chunk);
        const Word stage = index & 1U;
        const Word phase = (index >> 1U) & 1U;
        tmem_mma_wait({tmem_smem(&tile.scores_ready[stage]), phase});
        if (chunk >= 2) {
            tmem_mma_wait({tmem_smem(&tile.output_ready[stage]), phase ^ 1});
        }
        const float history = tmem_softmax_chunk<true>(
            tile.probability[stage],
            {row_address, position, first, tmem_scores + (stage * flash_keys)}, state);
        if (chunk != 0) {
            tmem_mma_wait({tmem_smem(&tile.output_ready[1U - stage]), ((index - 1U) >> 1U) & 1U});
            tmem_correct_output({row_address, history});
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        pair_publish<2, flash_queries, 0>(tmem_smem(&tile.operands_ready[stage]));
    }
    const auto final_chunk = static_cast<Word>((end - 1) / flash_keys);
    tmem_mma_wait({tmem_smem(&tile.output_ready[final_chunk & 1U]), (final_chunk >> 1U) & 1U});
    tmem_store_output(row_address, state, request, rows);
}

template <bool PartialPage>
__device__ __forceinline__ void pair_produce(PairTile& tile, const Attention& request,
                                             const PairMaps& maps, PairHead group, PairChunk chunk,
                                             TmemBarriers barriers) {
    for (int first = chunk.first, index = 0; first < chunk.end; first += flash_keys, ++index) {
        const auto sequence = static_cast<Word>(index);
        const Word stage = sequence & 1U;
        const Word phase = (sequence >> 1U) & 1U;
        const Word buffer = static_cast<Word>(first / mxfp8_page_size) & 1U;
        if (index >= 2) {
            tmem_mma_wait({tmem_smem(&tile.output_ready[stage]), phase ^ 1U});
        }
        pair_stage_kv<false, PartialPage>(tile, tile.raw[buffer], request, group,
                                          {first, chunk.full_end, chunk.end}, stage);
        pair_publish<1, tmem_producers, flash_queries>(tmem_smem(&tile.operands_ready[stage]));
        const int next = first + flash_keys;
        if (next >= chunk.end) {
            break;
        }
        const bool next_page = next % mxfp8_page_size == 0;
        if (next_page && next < chunk.full_end) {
            tmem_copy_wait({barriers.copy, 1U - buffer});
        }
        tmem_mma_wait({tmem_smem(&tile.scores_ready[stage]), phase});
        pair_stage_kv<true, PartialPage>(tile, tile.raw[buffer ^ static_cast<Word>(next_page)],
                                         request, group, {next, chunk.full_end, chunk.end});
        pair_publish<1, tmem_producers, flash_queries>(barriers.mma);
        if (next_page && next + mxfp8_page_size < chunk.full_end) {
            pair_prefetch<flash_queries>(tile.raw[buffer], request, maps, next + mxfp8_page_size,
                                         group, barriers.copy);
        }
    }
}

template <bool PartialPage>
__launch_bounds__(pair_threads, 1) __attribute__((cluster_dims(2, 1, 1)))
__global__ void tmem_pair_attention(Attention request, const __grid_constant__ PairMaps maps) {
    extern __shared__ PairTile shared_pair[];
    auto& tile = shared_pair[0];
    using Cluster = cooperative_groups::cluster_group;
    const int rank = static_cast<int>(Cluster::block_rank());
    const int row = static_cast<int>(blockIdx.x) * flash_rows;
    const int head = static_cast<int>(blockIdx.y) * ordered_heads;
    const PairHead group{head / ratio, rank};
    const int position = request.position + row;
    const int end = position + ((2 - rank) * flash_rows);
    const int full_end = PartialPage ? end - (end % mxfp8_page_size) : end;
    const int warp = static_cast<int>(threadIdx.x / 32U);
    const bool softmax = warp < flash_queries / 32;
    const bool producer = threadIdx.x >= flash_queries && threadIdx.x < tmem_threads;
    const bool issuer = rank == 0 && threadIdx.x == tmem_threads;
    const Word copy = tmem_smem(&tile.copy_ready);
    const Word key = tmem_smem(&tile.key_ready);
    tmem_initialize<true>(tile, warp, {copy, tmem_smem(&tile.scores_ready[0])});
    if (threadIdx.x < tmem_threads) {
        tmem_stage_query(tile, request, {row, head});
    }
    __syncthreads();
    pair_prefetch(tile.raw[0], request, maps, 0, group, copy);
    if (producer) {
        tmem_copy_wait({copy, 0});
        pair_stage_kv<true, PartialPage>(tile, tile.raw[0], request, group, {0, full_end, end});
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    Cluster::sync();
    if (mxfp8_page_size < full_end) {
        pair_prefetch(tile.raw[1], request, maps, mxfp8_page_size, group, copy);
    }
    if (issuer) {
        pair_issue_mmas(tile, end);
    }
    if (softmax) {
        pair_softmax(tile, request, {row, head}, end);
    }
    if (producer) {
        pair_produce<PartialPage>(tile, request, maps, group, {0, full_end, end}, {copy, key});
    }
    Cluster::sync();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tile.tmem),
                     "r"(tmem_cols)
                     : "memory");
    }
    pair_repair(tile, request, row, head);
}

struct TmemAttentionBatch {
    PagedAttentionBatch tiles;
    CUtensorMap key_maps[paged_batch_sequences]{};
    CUtensorMap value_maps[paged_batch_sequences]{};
};

__launch_bounds__(tmem_threads, 1) __global__ void batched_ragged_tmem_attention(
    const __grid_constant__ TmemAttentionBatch batch) {
    alignas(1024) extern __shared__ unsigned char batched_flash_shared[];
    const int tile = static_cast<int>(blockIdx.x);
    const int index = batch.tiles.locate(tile);
    tmem_flash_tile<true>(*reinterpret_cast<TmemFlashTile*>(batched_flash_shared),
                          batch.tiles.requests[index], batch.key_maps[index],
                          batch.value_maps[index], batch.tiles.rows[index],
                          batch.tiles.row(tile, index, flash_rows));
}

constexpr int max_physical_pages = INT_MAX / mxfp8_page_size + 1;

std::optional<cudaError_t> ragged_device(cudaDeviceProp& properties) {
    int device = 0;
    if (const auto status = cudaGetDevice(&device); status != cudaSuccess) {
        return status;
    }
    if (const auto status = cudaGetDeviceProperties(&properties, device); status != cudaSuccess) {
        return status;
    }
    if (properties.major != 10 || properties.minor != 0 || properties.multiProcessorCount != 148) {
        return std::nullopt;
    }
    return cudaPeekAtLastError();
}
}

namespace gqa_prefill::tmem {

std::optional<cudaError_t> prepare_flash_kernel(const void* kernel, std::size_t dynamic_shared,
                                                const cudaDeviceProp& properties, bool automatic) {
    cudaFuncAttributes attributes{};
    auto status = cudaFuncGetAttributes(&attributes, kernel);
    if (status != cudaSuccess) {
        return flash_setup_error(status, automatic && paired_kernel_unavailable(status));
    }
    if (properties.sharedMemPerBlockOptin < dynamic_shared + attributes.sharedSizeBytes) {
        return std::nullopt;
    }
    status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(dynamic_shared));
    return status == cudaSuccess
               ? cudaSuccess
               : flash_setup_error(status, automatic && (status == cudaErrorInvalidValue ||
                                                         paired_kernel_unavailable(status)));
}

std::optional<cudaError_t> validate_paired_request(const Attention& request, Mxfp8PageTable pages,
                                                   int rows) {
    const auto& cache = request.cache;
    const int position = request.position;
    const int required_pages = (position + rows + mxfp8_page_size - 1) / mxfp8_page_size;
    if (pages.page_count < required_pages || cache.page_count < required_pages ||
        (pages.device_pages == nullptr) || (cache.key_payload == nullptr) ||
        (cache.value_payload == nullptr) || (cache.key_scales == nullptr) ||
        (cache.value_scales == nullptr) || (request.queries == nullptr) ||
        (request.output == nullptr)) {
        return cudaErrorInvalidValue;
    }
    constexpr auto tma_alignment = 16;
    if (cache.page_count > INT_MAX / mxfp8_page_size ||
        reinterpret_cast<std::uintptr_t>(cache.key_payload) % tma_alignment != 0 ||
        reinterpret_cast<std::uintptr_t>(cache.value_payload) % tma_alignment != 0 ||
        reinterpret_cast<std::uintptr_t>(cache.key_scales) % tma_alignment != 0 ||
        reinterpret_cast<std::uintptr_t>(cache.value_scales) % tma_alignment != 0) {
        return std::nullopt;
    }
    return cudaSuccess;
}

cudaLaunchConfig_t paired_config(std::size_t shared, int head_pairs, cudaStream_t stream) {
    return {
        dim3(flash_chunk / flash_rows, head_pairs), dim3(pair_threads), shared, stream, nullptr, 0,
    };
}

std::optional<cudaError_t> prepare_paired_kernel(const void* kernel,
                                                 const cudaLaunchConfig_t& config) {
    int device = 0;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) {
        return status;
    }
    cudaDeviceProp properties{};
    status = cudaGetDeviceProperties(&properties, device);
    if (status != cudaSuccess) {
        return status;
    }
    if (properties.major != 10 || properties.minor != 0 || (properties.clusterLaunch == 0)) {
        return std::nullopt;
    }
    cudaFuncAttributes attributes{};
    status = cudaFuncGetAttributes(&attributes, kernel);
    if (status != cudaSuccess) {
        return flash_setup_error(status, paired_kernel_unavailable(status));
    }
    if (properties.sharedMemPerBlockOptin < config.dynamicSmemBytes + attributes.sharedSizeBytes ||
        attributes.maxThreadsPerBlock < static_cast<int>(config.blockDim.x) ||
        attributes.requiredClusterWidth != 2 || attributes.requiredClusterHeight != 1 ||
        attributes.requiredClusterDepth != 1) {
        return std::nullopt;
    }
    status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(config.dynamicSmemBytes));
    if (status != cudaSuccess) {
        return flash_setup_error(status, paired_kernel_unavailable(status) ||
                                             status == cudaErrorInvalidValue);
    }
    int clusters = 0;
    status = cudaOccupancyMaxActiveClusters(&clusters, kernel, &config);
    if (status != cudaSuccess) {
        return flash_setup_error(
            status, paired_kernel_unavailable(status) || status == cudaErrorInvalidClusterSize ||
                        status == cudaErrorInvalidConfiguration || status == cudaErrorInvalidValue);
    }
    return clusters > 0 ? std::optional{cudaSuccess} : std::nullopt;
}

}

std::optional<cudaError_t> launch_tmem_prefill(Mxfp8KvCache cache, Mxfp8PageTable pages,
                                               int position, const Bf16* queries, Bf16* output,
                                               cudaStream_t stream, int rows) {
    constexpr auto dynamic_shared = sizeof(TmemFlashTile);
    if (position < 0 || rows < 1 || rows > flash_chunk || position > INT_MAX - rows) {
        return cudaErrorInvalidValue;
    }
    const int visible = position + rows;
    const int required_pages =
        (visible / mxfp8_page_size) + static_cast<int>(visible % mxfp8_page_size != 0);
    if (pages.page_count < required_pages || cache.page_count < required_pages ||
        (pages.device_pages == nullptr) || (cache.key_payload == nullptr) ||
        (cache.value_payload == nullptr) || (cache.key_scales == nullptr) ||
        (cache.value_scales == nullptr) || (queries == nullptr) || (output == nullptr)) {
        return cudaErrorInvalidValue;
    }
    if (cache.page_count > max_physical_pages ||
        ((reinterpret_cast<std::uintptr_t>(cache.key_payload) % alignof(uint4)) != 0U) ||
        ((reinterpret_cast<std::uintptr_t>(cache.value_payload) % alignof(uint4)) != 0U)) {
        return std::nullopt;
    }
    cudaDeviceProp properties{};
    if (const auto status = ragged_device(properties); !status || *status != cudaSuccess) {
        return status;
    }
    const bool tune_pipeline = visible <= max_multirow_visible_tokens;
    const bool before_flash = tune_pipeline && raw_pipeline_before_flash(cache, rows, visible);
    const bool one_wave = (rows + pipeline_rows - 1) / pipeline_rows * gqa_head_pairs(cache) <=
                          properties.multiProcessorCount;
    bool pipeline =
        tune_pipeline &&
        (before_flash || rows == pipeline_query_rows ||
         (rows > pipeline_query_rows && one_wave && default_ragged_prefill(cache, position, rows)));
    const void* const stock_kernel =
        reinterpret_cast<const void*>(tmem_flash_attention<true, true>);
    const auto* const pipeline_kernel = reinterpret_cast<const void*>(tmem_pipeline_attention);
    const void* kernel = pipeline ? pipeline_kernel : stock_kernel;
    auto ready = prepare_flash_kernel(kernel, dynamic_shared, properties, true);
    if (pipeline && !ready) {
        if (before_flash)
            return std::nullopt;
        pipeline = false;
        kernel = stock_kernel;
        ready = prepare_flash_kernel(kernel, dynamic_shared, properties, true);
    }
    if (!ready || *ready != cudaSuccess) {
        return ready;
    }
    CUtensorMap key_map{};
    CUtensorMap value_map{};
    const auto encoded = encode_flash_maps(cache, key_map, value_map, true);
    if (!encoded || *encoded != cudaSuccess) {
        return encoded;
    }
    Attention request{cache, pages.device_pages, position, queries, output};
    if (pipeline) {
        return consume_prefill_submission(
            launch_pipeline(request, key_map, value_map, rows, stream));
    }
    int active = rows;
    void* args[] = {&request, &key_map, &value_map, &active};
    const dim3 blocks((rows + flash_rows - 1) / flash_rows, gqa_head_pairs(cache));
    return cudaLaunchKernel(kernel, blocks, tmem_threads, args, dynamic_shared, stream);
}

std::optional<cudaError_t>
decoder::try_pair_raw_paged_prefill(const PagedPrefillSequence* sequences, cudaStream_t stream) {
    const int heads = gqa_rank_geometry.kv_heads;
    constexpr int min_rows = 4 * flash_rows;
    if (sequences[0].pages.device_pages == sequences[1].pages.device_pages)
        return std::nullopt;
    for (int lane = 0; lane < 2; ++lane) {
        const auto& sequence = sequences[lane];
        if (sequence.cache.kv_heads != heads || sequence.position < max_multirow_visible_tokens ||
            sequence.cache.page_count > max_physical_pages ||
            !valid_paged_prefill_sequence(sequence, min_rows, decoder::staged_serial_max_tokens)) {
            return std::nullopt;
        }
    }
    const int max_rows = std::max(sequences[0].rows, sequences[1].rows);
    const int q_tiles = (max_rows + flash_rows - 1) / flash_rows;
    const int head_pairs = gqa_head_pairs(sequences[0].cache);
    cudaDeviceProp properties{};
    if (const auto status = ragged_device(properties); !status || *status != cudaSuccess) {
        return status;
    }
    if (2 * q_tiles * head_pairs > properties.multiProcessorCount)
        return std::nullopt;
    const auto* kernel = reinterpret_cast<const void*>(tmem_flash_attention_pair);
    constexpr auto shared = sizeof(TmemFlashTile);
    if (const auto status = prepare_flash_kernel(kernel, shared, properties, true);
        !status || *status != cudaSuccess)
        return status;
    RawPrefillPair requests{};
    for (int lane = 0; lane < 2; ++lane) {
        const auto& sequence = sequences[lane];
        requests.lanes[lane] = {
            sequence.cache,  sequence.pages.device_pages, sequence.position, sequence.queries,
            sequence.output,
        };
        requests.rows[lane] = sequence.rows;
        const auto status =
            encode_flash_maps(sequence.cache, requests.keys[lane], requests.values[lane], true);
        if (!status || *status != cudaSuccess)
            return status;
    }
    void* args[] = {&requests};
    return cudaLaunchKernel(kernel, dim3(q_tiles, head_pairs, 2), tmem_threads, args, shared,
                            stream);
}

std::optional<cudaError_t> launch_paired_tmem_prefill(Mxfp8KvCache cache, Mxfp8PageTable pages,
                                                      int position, const Bf16* queries,
                                                      Bf16* output, cudaStream_t stream) {
    if (position < 0 || position > INT_MAX - flash_chunk - mxfp8_page_size) {
        return std::nullopt;
    }
    Attention request{cache, pages.device_pages, position, queries, output};
    if (const auto status = validate_paired_request(request, pages);
        !status || *status != cudaSuccess) {
        return status;
    }
    const auto kernel = ((position % mxfp8_page_size) != 0) ? tmem_pair_attention<true>
                                                            : tmem_pair_attention<false>;
    const auto config = paired_config(sizeof(PairTile), gqa_head_pairs(cache), stream);
    if (const auto status = prepare_paired_kernel(reinterpret_cast<const void*>(kernel), config);
        !status || *status != cudaSuccess) {
        return status;
    }
    PairMaps maps{};
    const auto encoded = encode_pair_maps(cache, maps);
    if (!encoded || *encoded != cudaSuccess) {
        return encoded;
    }
    void* args[] = {&request, &maps};
    return cudaLaunchKernel(kernel, config.gridDim, config.blockDim, args, config.dynamicSmemBytes,
                            stream);
}

std::optional<cudaError_t>
decoder::launch_batched_ragged_tmem(const PagedPrefillSequence* sequences, int count,
                                    cudaStream_t stream) {
    cudaDeviceProp properties{};
    if (const auto status = ragged_device(properties); !status || *status != cudaSuccess) {
        return status;
    }
    constexpr auto dynamic_shared = sizeof(TmemFlashTile);
    const auto* const kernel = reinterpret_cast<const void*>(batched_ragged_tmem_attention);
    const auto prepared = prepare_flash_kernel(kernel, dynamic_shared, properties, true);
    if (!prepared || *prepared != cudaSuccess) {
        return prepared;
    }
    TmemAttentionBatch batch{};
    batch.tiles.count = count;
    const auto& first_cache = sequences[0].cache;
    int tiles = 0;
    for (int index = 0; index < count; ++index) {
        const auto& sequence = sequences[index];
        if (sequence.cache.kv_heads != first_cache.kv_heads ||
            sequence.cache.page_count > max_physical_pages) {
            return std::nullopt;
        }
        const auto encoded =
            encode_flash_maps(sequence.cache, batch.key_maps[index], batch.value_maps[index], true);
        if (!encoded || *encoded != cudaSuccess) {
            return encoded;
        }
        batch.tiles.requests[index] = {
            sequence.cache,  sequence.pages.device_pages, sequence.position, sequence.queries,
            sequence.output,
        };
        batch.tiles.rows[index] = sequence.rows;
        tiles += (sequence.rows + flash_rows - 1) / flash_rows;
        batch.tiles.tile_end[index] = tiles;
    }
    void* args[] = {&batch};
    return cudaLaunchKernel(kernel, dim3(tiles, gqa_head_pairs(first_cache)), tmem_threads, args,
                            dynamic_shared, stream);
}

}
