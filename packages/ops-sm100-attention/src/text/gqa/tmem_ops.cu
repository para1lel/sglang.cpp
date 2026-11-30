#include "sglang/text/gqa/tmem_ops.cuh"

#include <climits>

namespace sglang::gqa_prefill::tmem {

__device__ __inline_hint__ Word tmem_smem(const void* pointer) {
    return static_cast<Word>(__cvta_generic_to_shared(pointer));
}

__device__ __inline_hint__ int tmem_swizzled(int row, int channel) {
    return static_cast<int>(static_cast<Word>(channel) ^ ((static_cast<Word>(row) & 7) * 8));
}

namespace {

struct TmemGain {
    Word bits;
};

template <bool Scaled> __device__ __forceinline__ Word tmem_fp8_pair(Word packed, TmemGain scale) {
    Word result = 0;
    if constexpr (Scaled) {
        asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;"
            : "=r"(result)
            : "h"(static_cast<unsigned short>(packed)),
              "h"(static_cast<unsigned short>(scale.bits)));
    } else {
        asm("{ .reg .b32 pair;\n"
            "cvt.rn.bf16x2.e4m3x2 pair, %1;\n"
            "mul.rn.bf16x2 %0, pair, %2; }"
            : "=r"(result)
            : "h"(static_cast<short>(packed)), "r"(scale.bits));
    }
    return result;
}

__device__ __forceinline__ Word tmem_fp8_nan(Word packed) {
    return ((packed & 0x7f7f7f7fU) + 0x01010101U) & 0x80808080U;
}

template <bool Scaled>
__device__ __forceinline__ void tmem_decode_vector(std::uint16_t* destination, uint4 payload,
                                                   int scale, bool& bad) {
    const Word nan = tmem_fp8_nan(payload.x) | tmem_fp8_nan(payload.y) | tmem_fp8_nan(payload.z) |
                     tmem_fp8_nan(payload.w);
    if (scale < 15 || scale > 148 || nan) {
        flash_store_vector<false>(destination, payload, scale, bad);
        return;
    }
    const TmemGain gain{static_cast<Word>(scale) * (Scaled ? 0x0101U : 0x00800080U)};
    auto* output = reinterpret_cast<uint4*>(destination);
    output[0] = make_uint4(
        tmem_fp8_pair<Scaled>(payload.x, gain), tmem_fp8_pair<Scaled>(payload.x >> 16, gain),
        tmem_fp8_pair<Scaled>(payload.y, gain), tmem_fp8_pair<Scaled>(payload.y >> 16, gain));
    output[1] = make_uint4(
        tmem_fp8_pair<Scaled>(payload.z, gain), tmem_fp8_pair<Scaled>(payload.z >> 16, gain),
        tmem_fp8_pair<Scaled>(payload.w, gain), tmem_fp8_pair<Scaled>(payload.w >> 16, gain));
}

}

__device__ __inline_hint__ void tmem_decode(std::uint16_t* destination, uint4 payload, int scale,
                                            bool& bad) {
    tmem_decode_vector<false>(destination, payload, scale, bad);
}

__device__ __inline_hint__ void tmem_decode_scaled(std::uint16_t* destination, uint4 payload,
                                                   int scale, bool& bad) {
    tmem_decode_vector<true>(destination, payload, scale, bad);
}

template <bool Key>
__device__ __inline_hint__ void pair_decode_tail(std::uint16_t* output, const Mxfp8KvCache& cache,
                                                 int page, int token, int kv_head, int channel,
                                                 bool& bad) {
    const auto* payload = Key ? cache.key_payload : cache.value_payload;
    const auto* scales = Key ? cache.key_scales : cache.value_scales;
    const auto offset = payload_offset(cache.kv_heads, page, token, kv_head) + channel;
    const auto scale =
        scale_offset(cache.kv_heads, {page, token, kv_head, channel / mxfp8_group_size});
    tmem_decode(output, *reinterpret_cast<const uint4*>(payload + offset), scales[scale], bad);
}

template <int Members, int LoadWarps, typename Tile>
__device__ __inline_hint__ void tmem_stage_query(Tile& tile, Attention request, TmemRows rows) {
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % 32;
    for (int member = thread / 32; member < Members; member += LoadWarps) {
        const auto offset =
            row_offset(gqa_query_heads(request.cache.kv_heads), rows.row + (member / ordered_heads),
                       rows.head + (member % ordered_heads));
        const bool valid = member / ordered_heads < rows.count;
        bool bad = false;
#pragma unroll
        for (int channel = lane; channel < channels; channel += 32) {
            const auto bits = valid ? __bfloat16_as_ushort(request.queries[offset + channel]) : 0;
            const Word magnitude = static_cast<Word>(bits) & 0x7fffU;
            const bool invalid = magnitude > 0x4e80U || (magnitude && magnitude < 0x80U);
            tile.query[channel / tmem_swizzle][member]
                      [tmem_swizzled(member, channel % tmem_swizzle)] = invalid ? 0 : bits;
            bad |= invalid;
        }
        const auto invalid = __any_sync(warp_mask, bad);
        if (lane == 0) {
            tile.bad_query[member] = invalid;
        }
    }
}

template <bool MnMajor>
__device__ __inline_hint__ std::uint64_t tmem_descriptor(const void* pointer) {
    constexpr auto swizzle = std::uint64_t{2} << 61;
    constexpr auto version = std::uint64_t{1} << 46;
    constexpr auto stride = std::uint64_t{64} << 32;
    constexpr auto leading = std::uint64_t{MnMajor ? 512 : 1} << 16;
    return swizzle | version | stride | leading | (tmem_smem(pointer) >> 4);
}

template <int Columns, bool MnMajor = false, bool Paired = false, int Members = flash_queries>
static __device__ __forceinline__ void tmem_mma(Word destination, std::uint64_t lhs,
                                                std::uint64_t rhs, bool accumulate) {
    constexpr Word format = (1U << 4) | (1U << 7) | (1U << 10);
    constexpr Word instruction = (Word{Members * (Paired ? 2 : 1) / 16} << 24) |
                                 (Word{Columns / 8} << 17) | (Word{MnMajor} << 16) | format;
    if constexpr (Paired) {
        asm volatile("{ .reg .pred accum;\n"
                     "setp.ne.u32 accum, %4, 0;\n"
                     "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, "
                     "{%5,%5,%5,%5,%5,%5,%5,%5}, accum; }" ::"r"(destination),
                     "l"(lhs), "l"(rhs), "r"(instruction), "r"(static_cast<int>(accumulate)), "r"(0)
                     : "memory");
    } else {
        asm volatile("{ .reg .pred accum;\n"
                     "setp.ne.u32 accum, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, "
                     "{%5,%5,%5,%5}, accum; }" ::"r"(destination),
                     "l"(lhs), "l"(rhs), "r"(instruction), "r"(static_cast<int>(accumulate)), "r"(0)
                     : "memory");
    }
}

template <bool Paired> __device__ __inline_hint__ void tmem_commit(Word barrier) {
    if constexpr (Paired) {
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster."
                     "multicast::cluster.b64 [%0], %1;" ::"r"(barrier),
                     "h"(static_cast<unsigned short>(3))
                     : "memory");
    } else {
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(barrier)
                     : "memory");
    }
}

__device__ __inline_hint__ void tmem_mma_wait(TmemWait wait) {
    asm volatile("{ .reg .pred ready;\n"
                 "MMA_WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 ready,"
                 " [%0], %1;\n"
                 "@!ready bra.uni MMA_WAIT; }\n"
                 "tcgen05.fence::after_thread_sync;" ::"r"(wait.barrier),
                 "r"(wait.phase)
                 : "memory");
}

__device__ __inline_hint__ void tmem_copy_wait(TmemWait wait) {
    asm volatile("{ .reg .pred ready;\n"
                 "COPY_WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 ready,"
                 " [%0], %1;\n"
                 "@!ready bra.uni COPY_WAIT; }\n" ::"r"(wait.barrier),
                 "r"(wait.phase)
                 : "memory");
}

__device__ __inline_hint__ void pipeline_init(unsigned long long& barrier, Word arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(tmem_smem(&barrier)), "r"(arrivals)
                 : "memory");
}

__device__ __inline_hint__ void tmem_load(Word pointer, float (&values)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,"
                 "%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
                 "%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                 "tcgen05.wait::ld.sync.aligned;"
                 : "=f"(values[0]), "=f"(values[1]), "=f"(values[2]), "=f"(values[3]),
                   "=f"(values[4]), "=f"(values[5]), "=f"(values[6]), "=f"(values[7]),
                   "=f"(values[8]), "=f"(values[9]), "=f"(values[10]), "=f"(values[11]),
                   "=f"(values[12]), "=f"(values[13]), "=f"(values[14]), "=f"(values[15]),
                   "=f"(values[16]), "=f"(values[17]), "=f"(values[18]), "=f"(values[19]),
                   "=f"(values[20]), "=f"(values[21]), "=f"(values[22]), "=f"(values[23]),
                   "=f"(values[24]), "=f"(values[25]), "=f"(values[26]), "=f"(values[27]),
                   "=f"(values[28]), "=f"(values[29]), "=f"(values[30]), "=f"(values[31])
                 : "r"(pointer)
                 : "memory");
}

static __device__ __forceinline__ void tmem_store(Word pointer, const float (&values)[32]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,"
                 "%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,"
                 "%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(pointer),
                 "f"(values[0]), "f"(values[1]), "f"(values[2]), "f"(values[3]), "f"(values[4]),
                 "f"(values[5]), "f"(values[6]), "f"(values[7]), "f"(values[8]), "f"(values[9]),
                 "f"(values[10]), "f"(values[11]), "f"(values[12]), "f"(values[13]),
                 "f"(values[14]), "f"(values[15]), "f"(values[16]), "f"(values[17]),
                 "f"(values[18]), "f"(values[19]), "f"(values[20]), "f"(values[21]),
                 "f"(values[22]), "f"(values[23]), "f"(values[24]), "f"(values[25]),
                 "f"(values[26]), "f"(values[27]), "f"(values[28]), "f"(values[29]),
                 "f"(values[30]), "f"(values[31])
                 : "memory");
}

static __device__ __forceinline__ Word tmem_pack(float2 values) {
    Word packed = 0;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(values.x), "f"(values.y));
    return packed;
}

static __device__ __forceinline__ void tmem_store_probability(Word destination,
                                                              const Word (&bits)[16]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,"
                 "%9,%10,%11,%12,%13,%14,%15,%16};\n"
                 "tcgen05.wait::st.sync.aligned;" ::"r"(destination),
                 "r"(bits[0]), "r"(bits[1]), "r"(bits[2]), "r"(bits[3]), "r"(bits[4]), "r"(bits[5]),
                 "r"(bits[6]), "r"(bits[7]), "r"(bits[8]), "r"(bits[9]), "r"(bits[10]),
                 "r"(bits[11]), "r"(bits[12]), "r"(bits[13]), "r"(bits[14]), "r"(bits[15])
                 : "memory");
}

template <bool Ordered>
static __device__ __forceinline__ uint4 tmem_probability_bits(const float* scores, float maximum,
                                                              float (&mass)[4]) {
    float probability[8];
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        probability[item] = __expf(scores[item] - maximum);
        mass[Ordered ? item / 2 : item % 4] += probability[item];
    }
    return make_uint4(
        tmem_pack({probability[0], probability[1]}), tmem_pack({probability[2], probability[3]}),
        tmem_pack({probability[4], probability[5]}), tmem_pack({probability[6], probability[7]}));
}

template <char Op> static __device__ __forceinline__ float2 tmem_pair_math(float2 a, float2 b) {
    float2 result;
    if constexpr (Op == '*') {
        asm("{ .reg .b64 x,y,z; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5}; "
            "mul.f32x2 z,x,y; mov.b64 {%0,%1},z; }"
            : "=f"(result.x), "=f"(result.y)
            : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
    } else if constexpr (Op == '-') {
        asm("{ .reg .b64 x,y,z; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5}; "
            "sub.f32x2 z,x,y; mov.b64 {%0,%1},z; }"
            : "=f"(result.x), "=f"(result.y)
            : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
    } else {
        asm("{ .reg .b64 x,y,z; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5}; "
            "add.f32x2 z,x,y; mov.b64 {%0,%1},z; }"
            : "=f"(result.x), "=f"(result.y)
            : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
    }
    return result;
}

static __device__ __forceinline__ uint4 packed_historical_probability(const float* scores,
                                                                      float maximum,
                                                                      float (&mass)[4]) {
    float2 weight[4];
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const auto first = 2 * static_cast<std::size_t>(pair);
        const auto delta =
            tmem_pair_math<'-'>({scores[first], scores[first + 1]}, {maximum, maximum});
        weight[pair] = {__expf(delta.x), __expf(delta.y)};
    }
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const auto first = 2 * static_cast<std::size_t>(pair);
        const auto left = weight[first];
        const auto right = weight[first + 1];
        auto sum = tmem_pair_math<'+'>({mass[first], mass[first + 1]}, {left.x, right.x});
        sum = tmem_pair_math<'+'>(sum, {left.y, right.y});
        mass[first] = sum.x;
        mass[first + 1] = sum.y;
    }
    return make_uint4(tmem_pack(weight[0]), tmem_pack(weight[1]), tmem_pack(weight[2]),
                      tmem_pack(weight[3]));
}

static __device__ __forceinline__ float packed_historical_maximum(float (&scores)[2][32],
                                                                  float previous) {
    float maxima[4]{previous, previous, previous, previous};
#pragma unroll
    for (auto& half : scores) {
#pragma unroll
        for (int column = 0; column < 32; column += 2) {
            const auto scaled = tmem_pair_math<'*'>({half[column], half[column + 1]},
                                                    {softmax_scale, softmax_scale});
            half[column] = scaled.x;
            half[column + 1] = scaled.y;
            const int chain = column % 4;
            maxima[chain] = fmaxf(maxima[chain], scaled.x);
            maxima[chain + 1] = fmaxf(maxima[chain + 1], scaled.y);
        }
    }
    return fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
}

template <bool Historical, bool Ordered, bool TmemProbability, typename Probability>
__device__ __inline_hint__ float tmem_probabilities(Probability& probability_tile, TmemScore input,
                                                    FlashSoftmax& state) {
    float scores[2][32];
    tmem_load(input.row_address + input.score_column, scores[0]);
    tmem_load(input.row_address + input.score_column + 32, scores[1]);
    if (input.member < 0) {
        return 1.0F;
    }
    float maximum = state.maximum;
    if constexpr (Historical && Ordered && TmemProbability) {
        maximum = packed_historical_maximum(scores, maximum);
    } else {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int column = 0; column < 32; ++column) {
                auto& score = scores[half][column];
                score = Historical || (half * 32) + column < input.visible ? score * softmax_scale
                                                                           : -CUDART_INF_F;
                maximum = fmaxf(maximum, score);
            }
        }
    }
    const float history = state.maximum == maximum ? 1.0F : __expf(state.maximum - maximum);
    float mass[4]{};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        Word packed[16];
#pragma unroll
        for (int vector = 0; vector < 32; vector += 8) {
            const auto bits = [&] {
                if constexpr (Historical && Ordered && TmemProbability)
                    return packed_historical_probability(&scores[half][vector], maximum, mass);
                else
                    return tmem_probability_bits<Ordered>(&scores[half][vector], maximum, mass);
            }();
            if constexpr (TmemProbability) {
                packed[vector / 2] = bits.x;
                packed[(vector / 2) + 1] = bits.y;
                packed[(vector / 2) + 2] = bits.z;
                packed[(vector / 2) + 3] = bits.w;
            } else {
                const int column = tmem_swizzled(input.member, (half * 32) + vector);
                *reinterpret_cast<uint4*>(&probability_tile[input.member][column]) = bits;
            }
        }
        if constexpr (TmemProbability) {
            tmem_store_probability(input.row_address + input.probability_column + (16 * half),
                                   packed);
        }
    }
    const float tile_mass = Ordered ? (mass[0] + mass[2]) + (mass[1] + mass[3])
                                    : (mass[0] + mass[1]) + (mass[2] + mass[3]);
    state.mass = fmaf(state.mass, history, tile_mass);
    state.maximum = maximum;
    return history;
}

template <bool Paired, bool Staged, int Members, typename Tile>
__device__ __inline_hint__ void tmem_query_key(Tile& tile, TmemKey key) {
    const auto& keys = [&] -> auto& {
        if constexpr (Staged) {
            return tile.key[key.key_slot < 0 ? (key.score_column - tmem_scores) / flash_keys
                                             : key.key_slot];
        } else {
            return tile.key;
        }
    }();
#pragma unroll
    for (int dimension = 0; dimension < channels; dimension += 16) {
        const int sub = dimension / tmem_swizzle;
        const int offset = dimension % tmem_swizzle;
        tmem_mma<flash_keys, false, Paired, Members>(
            tile.tmem + key.score_column, tmem_descriptor(&tile.query[sub][0][offset]),
            tmem_descriptor(&keys[sub][0][offset]), dimension != 0);
    }
    tmem_commit<Paired>(key.mma);
}

template <bool Paired, int Members, typename Probability, typename Value>
__device__ __inline_hint__ void tmem_probability_value(Word tmem, const Probability& probability,
                                                       const Value& value, Word mma, bool history) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
    for (int token = 0; token < flash_keys; token += 16) {
        tmem_mma<channels, true, Paired, Members>(tmem, tmem_descriptor(&probability[0][token]),
                                                  tmem_descriptor<true>(&value[0][token][0]),
                                                  history || token != 0);
    }
    tmem_commit<Paired>(mma);
}

template <bool Paired, bool Staged, typename Tile>
__device__ __inline_hint__ void tmem_initialize(Tile& tile, int warp, TmemBarriers barriers) {
    if (threadIdx.x == 0) {
        tile.bad_key = INT_MAX;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                     "mbarrier.init.shared::cta.b64 [%1], 1;\n"
                     "fence.proxy.async.shared::cta;" ::"r"(barriers.copy),
                     "r"(barriers.mma)
                     : "memory");
        if constexpr (Paired) {
            if constexpr (Staged) {
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                             "mbarrier.init.shared::cta.b64 [%1], 2;" ::"r"(
                                 tmem_smem(&tile.value_copy_ready)),
                             "r"(tmem_smem(&tile.key_ready[1]))
                             : "memory");
            }
            const Word key_ready = [&] {
                if constexpr (Staged) {
                    return tmem_smem(&tile.key_ready[0]);
                } else {
                    return tmem_smem(&tile.key_ready);
                }
            }();
            asm volatile(
                "mbarrier.init.shared::cta.b64 [%0], 1;\n"
                "mbarrier.init.shared::cta.b64 [%1], 1;\n"
                "mbarrier.init.shared::cta.b64 [%2], 1;\n"
                "mbarrier.init.shared::cta.b64 [%3], 4;\n"
                "mbarrier.init.shared::cta.b64 [%4], 4;\n"
                "mbarrier.init.shared::cta.b64 [%5], 2;\n"
                "fence.proxy.async.shared::cta;\n"
                "fence.mbarrier_init.release.cluster;" ::"r"(tmem_smem(&tile.scores_ready[1])),
                "r"(tmem_smem(&tile.output_ready[0])), "r"(tmem_smem(&tile.output_ready[1])),
                "r"(tmem_smem(&tile.operands_ready[0])), "r"(tmem_smem(&tile.operands_ready[1])),
                "r"(key_ready)
                : "memory");
        }
    }
    if constexpr (Paired) {
        cooperative_groups::cluster_group::sync();
        if (warp == 0) {
            asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n"
                         "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::"r"(
                             tmem_smem(&tile.tmem)),
                         "r"(tmem_cols)
                         : "memory");
        }
    } else if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(
                         tmem_smem(&tile.tmem)),
                     "r"(tmem_cols)
                     : "memory");
    }
}

__device__ __inline_hint__ void tmem_correct_output(TmemCorrection correction) {
    if (__any_sync(warp_mask, static_cast<int>(correction.history != 1.0F)) != 0) {
#pragma unroll 1
        for (int column = 0; column < channels; column += 32) {
            float accumulator[32];
            tmem_load(correction.row_address + column, accumulator);
#pragma unroll
            for (auto& value : accumulator) {
                value *= correction.history;
            }
            tmem_store(correction.row_address + column, accumulator);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
}

template <bool Ordered, typename Probability>
__device__ __inline_hint__ float tmem_softmax_chunk(Probability& probability,
                                                    TmemSoftmaxChunk chunk, FlashSoftmax& state) {
    const int visible = chunk.position + (max(0, chunk.member) / ordered_heads) - chunk.first + 1;
    const TmemScore input{chunk.row_address, chunk.member, visible, chunk.score_column};
    return chunk.first + flash_keys <= chunk.position + 1
               ? tmem_probabilities<true, Ordered>(probability, input, state)
               : tmem_probabilities<false, Ordered>(probability, input, state);
}

template <bool Packed>
__device__ __inline_hint__ void tmem_store_output(Word row_address, FlashSoftmax state,
                                                  Attention request, TmemRows rows, int member) {
    const auto output = row_offset(gqa_query_heads(request.cache.kv_heads),
                                   rows.row + (max(0, member) / ordered_heads),
                                   rows.head + (max(0, member) % ordered_heads));
    const float inverse = __frcp_rn(state.mass);
#pragma unroll 1
    for (int column = 0; column < channels; column += 32) {
        float accumulator[32];
        tmem_load(row_address + column, accumulator);
        if (member >= 0 && member / ordered_heads < rows.count) {
            if constexpr (Packed) {
#pragma unroll
                for (int index = 0; index < 32; index += 8) {
                    const uint4 packed = make_uint4(
                        tmem_pack({accumulator[index] * inverse, accumulator[index + 1] * inverse}),
                        tmem_pack(
                            {accumulator[index + 2] * inverse, accumulator[index + 3] * inverse}),
                        tmem_pack(
                            {accumulator[index + 4] * inverse, accumulator[index + 5] * inverse}),
                        tmem_pack(
                            {accumulator[index + 6] * inverse, accumulator[index + 7] * inverse}));
                    *reinterpret_cast<uint4*>(request.output + output + column + index) = packed;
                }
            } else {
#pragma unroll
                for (int index = 0; index < 32; ++index) {
                    request.output[output + column + index] =
                        __float2bfloat16_rn(accumulator[index] * inverse);
                }
            }
        }
    }
}

__device__ __inline_hint__ void pair_arrive(Word ready) {
    asm volatile("{ .reg .u32 leader;\n"
                 "mapa.shared::cluster.u32 leader, %0, 0;\n"
                 "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [leader]; }" ::"r"(ready)
                 : "memory");
}

template <typename Tile>
__device__ __inline_hint__ void pair_repair(Tile& tile, Attention request, int row, int head) {
    __shared__ OrderedScratch fallback;
    using Cluster = cooperative_groups::cluster_group;
    const int peer_key =
        *Cluster::map_shared_rank(&tile.bad_key, 1 - static_cast<int>(Cluster::block_rank()));
    const int bad_key = min(tile.bad_key, peer_key);
    Cluster::sync();
    const int position = request.position + row;
    if (!__syncthreads_or(threadIdx.x < flash_queries && tile.bad_query[threadIdx.x]) &&
        bad_key >= position + flash_rows) {
        return;
    }
    for (int offset = 0; offset < flash_rows; ++offset) {
        if (position + offset >= bad_key || tile.bad_query[offset * ordered_heads] ||
            tile.bad_query[(offset * ordered_heads) + 1]) {
            protected_attention(fallback, request, row + offset, head);
        }
    }
}

template <int Barrier, int Count, int Leader>
__device__ __inline_hint__ void pair_publish(Word ready) {
    asm volatile("fence.proxy.async.shared::cta;\n"
                 "bar.sync %0, %1;" ::"n"(Barrier),
                 "n"(Count)
                 : "memory");
    if (threadIdx.x == Leader) {
        pair_arrive(ready);
    }
}

static __device__ __forceinline__ void pair_wait(TmemWait wait) {
    asm volatile("{ .reg .pred ready;\n"
                 "PAIR_WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 ready,"
                 " [%0], %1;\n"
                 "@!ready bra.uni PAIR_WAIT; }" ::"r"(wait.barrier),
                 "r"(wait.phase)
                 : "memory");
}

template <bool Staged, typename Tile>
__device__ __inline_hint__ void pair_issue_mmas(Tile& tile, int end) {
    tmem_query_key<true, Staged>(tile, {tmem_smem(&tile.scores_ready[0])});
    for (int chunk = 0; chunk * flash_keys < end; ++chunk) {
        const auto index = static_cast<Word>(chunk);
        const Word stage = index & 1;
        const Word phase = (index >> 1) & 1;
        if ((chunk + 1) * flash_keys < end) {
            if constexpr (Staged) {
                pair_wait({tmem_smem(&tile.key_ready[1 - stage]), phase});
            } else {
                pair_wait({tmem_smem(&tile.key_ready), stage});
            }
            tmem_query_key<true, Staged>(tile, {
                                                   tmem_smem(&tile.scores_ready[1 - stage]),
                                                   tmem_scores + ((1 - stage) * flash_keys),
                                               });
        }
        pair_wait({tmem_smem(&tile.operands_ready[stage]), phase});
        tmem_probability_value<true>(tile.tmem, tile.probability[stage], tile.value[stage],
                                     tmem_smem(&tile.output_ready[stage]), chunk != 0);
    }
}

template <typename Tile>
__device__ __inline_hint__ void tmem_repair_ordered(const Tile& tile, Attention request,
                                                    TmemRows rows) {
    __shared__ OrderedScratch fallback;
    constexpr int members = sizeof(tile.bad_query) / sizeof(int);
    const int position = request.position + rows.row;
    if (!__syncthreads_or(threadIdx.x < members && tile.bad_query[threadIdx.x]) &&
        tile.bad_key >= position + rows.count) {
        return;
    }
    for (int offset = 0; offset < rows.count; ++offset) {
        if (position + offset >= tile.bad_key || tile.bad_query[offset * ordered_heads] ||
            tile.bad_query[(offset * ordered_heads) + 1]) {
            protected_attention(fallback, request, rows.row + offset, rows.head);
        }
    }
}

template __device__ void tmem_stage_query<128, 12>(TmemFlashTile&, Attention, TmemRows);
template __device__ void tmem_stage_query<64, 12>(TmemPipelineTile&, Attention, TmemRows);
template __device__ void tmem_stage_query<128, 12>(PairTile&, Attention, TmemRows);
template __device__ void tmem_stage_query<128, 12>(StagedPairTile&, Attention, TmemRows);
template __device__ void tmem_stage_query<128, 8>(StagedPairTile&, Attention, TmemRows);
template __device__ void tmem_stage_query<128, 8>(StagedSingleTile&, Attention, TmemRows);
template __device__ void tmem_stage_query<128, 8>(StagedPageTile&, Attention, TmemRows);
template __device__ void tmem_query_key<false, false, 128>(TmemFlashTile&, TmemKey);
template __device__ void tmem_query_key<false, false, 64>(TmemPipelineTile&, TmemKey);
template __device__ void tmem_query_key<true, false, 128>(PairTile&, TmemKey);
template __device__ void tmem_query_key<true, true, 128>(StagedPairTile&, TmemKey);
template __device__ void tmem_query_key<false, true, 128>(StagedSingleTile&, TmemKey);
using FlashProbability = std::uint16_t[flash_queries][flash_keys];
using PipelineProbability = std::uint16_t[pipeline_members][flash_keys];
using FullValue = std::uint16_t[channels / tmem_swizzle][flash_keys][tmem_swizzle];
using PairValue = std::uint16_t[pair_value_channels / tmem_swizzle][flash_keys][tmem_swizzle];
template __device__ void tmem_probability_value<false, flash_queries>(Word, const FlashProbability&,
                                                                      const FullValue&, Word, bool);
template __device__ void tmem_probability_value<false, pipeline_members>(Word,
                                                                         const PipelineProbability&,
                                                                         const FullValue&, Word,
                                                                         bool);
template __device__ void tmem_probability_value<true, flash_queries>(Word, const FlashProbability&,
                                                                     const PairValue&, Word, bool);
template __device__ void tmem_initialize<false, false>(TmemFlashTile&, int, TmemBarriers);
template __device__ void tmem_initialize<false, false>(TmemPipelineTile&, int, TmemBarriers);
template __device__ void tmem_initialize<true, false>(PairTile&, int, TmemBarriers);
template __device__ void tmem_initialize<true, true>(StagedPairTile&, int, TmemBarriers);
template __device__ float tmem_probabilities<true, true, true>(Word&, TmemScore, FlashSoftmax&);
template __device__ float tmem_probabilities<false, true, true>(Word&, TmemScore, FlashSoftmax&);
template __device__ float tmem_softmax_chunk<true>(FlashProbability&, TmemSoftmaxChunk,
                                                   FlashSoftmax&);
template __device__ float tmem_softmax_chunk<true>(PipelineProbability&, TmemSoftmaxChunk,
                                                   FlashSoftmax&);
template __device__ void tmem_store_output<true>(Word, FlashSoftmax, Attention, TmemRows, int);
template __device__ void tmem_store_output<false>(Word, FlashSoftmax, Attention, TmemRows, int);
template __device__ void pair_publish<2, flash_queries, 0>(Word);
template __device__ void pair_publish<1, tmem_producers, flash_queries>(Word);
template __device__ void pair_publish<1, staged_producers, flash_queries>(Word);
template __device__ void pair_publish<3, staged_producers, staged_value_leader>(Word);
template __device__ void pair_issue_mmas<false>(PairTile&, int);
template __device__ void pair_issue_mmas<true>(StagedPairTile&, int);
template __device__ void pair_repair(PairTile&, Attention, int, int);
template __device__ void pair_repair(StagedPairTile&, Attention, int, int);
template __device__ void tmem_repair_ordered(const TmemFlashTile&, Attention, TmemRows);
template __device__ void tmem_repair_ordered(const TmemPipelineTile&, Attention, TmemRows);
template __device__ void tmem_repair_ordered(const StagedSingleTile&, Attention, TmemRows);
template __device__ void tmem_repair_ordered(const StagedPageTile&, Attention, TmemRows);
template __device__ void pair_decode_tail<true>(std::uint16_t*, const Mxfp8KvCache&, int, int, int,
                                                int, bool&);
template __device__ void pair_decode_tail<false>(std::uint16_t*, const Mxfp8KvCache&, int, int, int,
                                                 int, bool&);
template __device__ std::uint64_t tmem_descriptor<true>(const void*);
template __device__ std::uint64_t tmem_descriptor<false>(const void*);
template __device__ void tmem_commit<false>(Word);

}
