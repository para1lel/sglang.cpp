#include "sglang/text/gqa/gqa_decode_long.cuh"
#include "sglang/ops/cuda_status.h"
#include "sglang/text/gqa/tmem_ops.cuh"

#include <bit>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <type_traits>

namespace sglang::gqa_decode {
namespace {

using gqa_prefill::tmem::tmem_decode_scaled;
using gqa_prefill::tmem::tmem_swizzle;
using gqa_prefill::tmem::tmem_swizzled;

using Bits = std::uint32_t;
constexpr int members = 32;
constexpr int tensor_columns = 128;
static_assert(sizeof(SglangOpsSm100LongGqaTensorMapV1) == sizeof(CUtensorMap));
static_assert(alignof(SglangOpsSm100LongGqaTensorMapV1) == alignof(CUtensorMap));

__device__ __forceinline__ Bits shared_address(const void* pointer) {
    return static_cast<Bits>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void init(std::uint64_t* barrier, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared_address(barrier)),
                 "r"(count)
                 : "memory");
}

__device__ __forceinline__ void barrier_arrive(Bits barrier) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(barrier) : "memory");
}

__device__ __forceinline__ void tensor_alloc(Bits* destination) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                 "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(
                     shared_address(destination)),
                 "r"(tensor_columns)
                 : "memory");
}

__device__ __forceinline__ void tensor_dealloc(Bits address) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(address),
                 "r"(tensor_columns)
                 : "memory");
}

__device__ __forceinline__ std::uint64_t smem_descriptor(const void* pointer, Bits leading) {
    constexpr auto swizzle = std::uint64_t{2} << 61;
    constexpr auto version = std::uint64_t{1} << 46;
    constexpr auto stride = std::uint64_t{1024 >> 4} << 32;
    return swizzle | version | stride | (std::uint64_t{leading} << 16) |
           (shared_address(pointer) >> 4);
}

template <int Columns, bool ValueMajor, int Rows = 128>
__host__ __device__ constexpr Bits mma_instruction() {
    constexpr Bits format = (1U << 4) | (1U << 7) | (1U << 10);
    return (Bits{Rows / 16} << 24) | (Bits{Columns / 8} << 17) | (Bits{ValueMajor} << 16) | format;
}

__device__ __forceinline__ void mma_shared(Bits destination, std::uint64_t lhs, std::uint64_t rhs,
                                           Bits instruction, bool accumulate) {
    asm volatile("{ .reg .pred accum;\n"
                 "setp.ne.u32 accum, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, accum; }" ::"r"(destination),
                 "l"(lhs), "l"(rhs), "r"(instruction), "r"(static_cast<Bits>(accumulate))
                 : "memory");
}

__device__ __forceinline__ void mma_commit(Bits barrier) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(barrier)
        : "memory");
}

__device__ __forceinline__ void tensor_load(Bits address, float (&values)[members]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,"
                 "%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
                 "%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                 : "=f"(values[0]), "=f"(values[1]), "=f"(values[2]), "=f"(values[3]),
                   "=f"(values[4]), "=f"(values[5]), "=f"(values[6]), "=f"(values[7]),
                   "=f"(values[8]), "=f"(values[9]), "=f"(values[10]), "=f"(values[11]),
                   "=f"(values[12]), "=f"(values[13]), "=f"(values[14]), "=f"(values[15]),
                   "=f"(values[16]), "=f"(values[17]), "=f"(values[18]), "=f"(values[19]),
                   "=f"(values[20]), "=f"(values[21]), "=f"(values[22]), "=f"(values[23]),
                   "=f"(values[24]), "=f"(values[25]), "=f"(values[26]), "=f"(values[27]),
                   "=f"(values[28]), "=f"(values[29]), "=f"(values[30]), "=f"(values[31])
                 : "r"(address)
                 : "memory");
}

__device__ __forceinline__ void tensor_load_wait() {
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tensor_store(Bits address, const Bits* bits) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,"
                 "%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,"
                 "%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(address),
                 "r"(bits[0]), "r"(bits[1]), "r"(bits[2]), "r"(bits[3]), "r"(bits[4]), "r"(bits[5]),
                 "r"(bits[6]), "r"(bits[7]), "r"(bits[8]), "r"(bits[9]), "r"(bits[10]),
                 "r"(bits[11]), "r"(bits[12]), "r"(bits[13]), "r"(bits[14]), "r"(bits[15]),
                 "r"(bits[16]), "r"(bits[17]), "r"(bits[18]), "r"(bits[19]), "r"(bits[20]),
                 "r"(bits[21]), "r"(bits[22]), "r"(bits[23]), "r"(bits[24]), "r"(bits[25]),
                 "r"(bits[26]), "r"(bits[27]), "r"(bits[28]), "r"(bits[29]), "r"(bits[30]),
                 "r"(bits[31])
                 : "memory");
}

__device__ __forceinline__ void tensor_store_release() {
    asm volatile("tcgen05.wait::st.sync.aligned;\n"
                 "tcgen05.fence::before_thread_sync;" ::
                     : "memory");
}

__device__ __forceinline__ void arrive(std::uint64_t* barrier) {
    barrier_arrive(shared_address(barrier));
}

__device__ __forceinline__ void wait(std::uint64_t* barrier, unsigned phase) {
    const auto address = shared_address(barrier);
    constexpr unsigned ticks = 10000000;
    asm volatile("{ .reg .pred ready;\n"
                 "WAIT: mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1, %2;\n"
                 "@!ready bra WAIT; }" ::"r"(address),
                 "r"(phase), "r"(ticks)
                 : "memory");
}

__device__ __forceinline__ bool elect_warp_lane() {
    unsigned elected = 0;
    asm("{ .reg .pred leader; elect.sync _|leader, 0xffffffff;"
        " selp.u32 %0, 1, 0, leader; }"
        : "=r"(elected));
    return elected != 0U;
}

__device__ __forceinline__ void commit(std::uint64_t* barrier) {
    if (elect_warp_lane())
        mma_commit(shared_address(barrier));
}

__device__ __forceinline__ void mma(unsigned output, std::uint64_t lhs, std::uint64_t rhs,
                                    unsigned instruction, bool accumulate) {
    if (elect_warp_lane())
        mma_shared(output, lhs, rhs, instruction, accumulate);
}

constexpr int key_rows_per_warp = 16;
constexpr int stripe = 128;
constexpr int group_heads = mxfp8_query_heads / mxfp8_kv_heads;
constexpr int keys = split_chunk_tokens;
constexpr int stages = 2;
constexpr int key_stripes = 2;
constexpr int value_slots = stages;
constexpr int raw_tokens = keys;
constexpr int raw_stages = 2;
constexpr int columns = mxfp8_head_dim;
constexpr int copy_warps = 4;
constexpr int key_warp = 4;
constexpr int value_warp = key_warp + copy_warps;
constexpr int mma_warp = value_warp + copy_warps;
constexpr int raw_warp = mma_warp + 1;
constexpr int threads = 32 * (raw_warp + 2);
constexpr int score_columns = 2 * members;
constexpr float log2_scale = 1.44269504088896341F / 16.0F;
constexpr unsigned full = 0xffffffffU;

template <int Stages> __device__ __forceinline__ unsigned stage_epoch(int chunk) {
    return static_cast<unsigned>(chunk / Stages) & 1U;
}

constexpr int raw_scale_width = raw_tokens / mxfp8_group_size * mxfp8_groups;

struct alignas(128) RawTile {
    uint4 payload[2][raw_tokens][columns / 16];
    std::uint8_t scale[2][mxfp8_group_size][raw_scale_width];
};

struct BatchMaps {
    LongTensorMaps requests[long_requests];
};

struct alignas(1024) Shared {
    std::uint16_t query[columns / tmem_swizzle][members][tmem_swizzle];
    std::uint16_t key[columns / tmem_swizzle][keys][tmem_swizzle];
    std::uint16_t value[value_slots][columns / tmem_swizzle][keys][tmem_swizzle];
    alignas(128) std::uint16_t probability[stages][members][keys];
    alignas(128) std::uint16_t residual[stages][members][keys];
    alignas(16) float transposed[stages][keys][members];
    RawTile raw[raw_stages];
    std::uint64_t raw_ready[2][raw_stages], raw_released[2][raw_stages];
    std::uint64_t key_ready[key_stripes], key_released[key_stripes];
    std::uint64_t value_ready[stages], scores[stages], probabilities[stages];
    std::uint64_t score_read[stages], corrected[stages], outputs[stages];
    unsigned tensor;
    int pages[1 + (text_attention_max_tokens / max_splits / mxfp8_page_size)];
    int bad_key;
    int bad_query[members];
    float history[stages][members];
};
static_assert(long_rows * group_heads <= members);
static_assert(score_columns + (stages * members) == tensor_columns);
static_assert(sizeof(LongBatch) + sizeof(BatchMaps) + alignof(BatchMaps) <= 32764);
static_assert(sizeof(RawTile) ==
              static_cast<std::size_t>(2) * raw_tokens * (columns + mxfp8_groups));

struct Online {
    float maximum;
    float mass;
    bool bad;
};

struct SoftmaxTile {
    int slot;
    int visible;
    int member;
    int phase;
};

struct Correction {
    int chunk;
    unsigned tensor_row;
};

struct SplitWork {
    int begin;
    int chunks;
    int warp;
    int split;
    int kv_head;
};

__device__ void initialize(Shared& shared) {
    if (threadIdx.x == 0) {
        shared.bad_key = text_attention_max_tokens;
        for (int operand = 0; operand < 2; ++operand) {
            for (int slot = 0; slot < raw_stages; ++slot) {
                init(&shared.raw_ready[operand][slot], 1);
                init(&shared.raw_released[operand][slot], copy_warps);
            }
        }
        for (int plane = 0; plane < key_stripes; ++plane) {
            init(&shared.key_ready[plane], copy_warps / key_stripes);
            init(&shared.key_released[plane], 1);
        }
        for (int slot = 0; slot < stages; ++slot) {
            init(&shared.value_ready[slot], copy_warps);
            init(&shared.scores[slot], 1);
            init(&shared.score_read[slot], 4);
            init(&shared.probabilities[slot], 4);
            init(&shared.corrected[slot], 4);
            init(&shared.outputs[slot], 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (threadIdx.x / 32 == mma_warp) {
        tensor_alloc(&shared.tensor);
    }
}

__device__ void load_queries(Shared& shared, const LongRequest& request, int kv_head) {
    static_assert(columns == 32 * 8);
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int channel = lane * 8;
    for (int member = static_cast<int>(threadIdx.x / 32); member < members;
         member += threads / 32) {
        uint4 bits{};
        bool bad = false;
        if (member < request.count * group_heads) {
            const auto* query = request.rows[member / group_heads].queries +
                                static_cast<std::ptrdiff_t>(
                                    ((kv_head * group_heads) + (member % group_heads)) * columns);
            bits = *reinterpret_cast<const uint4*>(query + channel);
            const unsigned words[] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
            for (const unsigned word : words) {
                const unsigned low = word & 0x7fffU;
                const unsigned high = (word >> 16) & 0x7fffU;
                bad |= low >= 0x4e80U || high >= 0x4e80U;
                bad |= ((low != 0U) && low < 0x0d80U) || ((high != 0U) && high < 0x0d80U);
            }
        }
        const int bad_query = __any_sync(full, static_cast<int>(bad));
        if (lane == 0)
            shared.bad_query[member] = bad_query;
        auto* target = shared.query[channel / tmem_swizzle][member];
        *reinterpret_cast<uint4*>(target + tmem_swizzled(member, channel % tmem_swizzle)) = bits;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ Bits reserved_bytes(Bits packed) {
    return ((packed & 0x7f7f7f7fU) + 0x01010101U) & 0x80808080U;
}

struct ScalePair {
    unsigned short bits;
};

__device__ __forceinline__ Bits scaled_pair(Bits packed, ScalePair scale_pair) {
    Bits result = 0;
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;"
        : "=r"(result)
        : "h"(static_cast<unsigned short>(packed)), "h"(scale_pair.bits));
    return result;
}

__device__ __noinline__ bool expand_exceptional(uint4* first, uint4* second, uint4 payload,
                                                int scale) {
    alignas(16) uint4 decoded[2];
    bool bad = false;
    tmem_decode_scaled(reinterpret_cast<std::uint16_t*>(decoded), payload, scale, bad);
    *first = decoded[0];
    *second = decoded[1];
    return bad;
}

template <bool Tail>
__device__ __forceinline__ bool expand(std::uint16_t* target, int swizzled, uint4 payload,
                                       unsigned scale, bool live) {
    auto* first = reinterpret_cast<uint4*>(target + swizzled);
    auto* second = reinterpret_cast<uint4*>(target + (static_cast<unsigned>(swizzled) ^ 8U));
    if (Tail && !live) {
        *first = *second = uint4{};
        return false;
    }
    const auto reserved = reserved_bytes(payload.x) | reserved_bytes(payload.y) |
                          reserved_bytes(payload.z) | reserved_bytes(payload.w);
    if (scale < 15U || scale > 148U || reserved != 0U)
        return expand_exceptional(first, second, payload, static_cast<int>(scale));
    const ScalePair gain{static_cast<unsigned short>(scale * 0x0101U)};
    *first = make_uint4(scaled_pair(payload.x, gain), scaled_pair(payload.x >> 16, gain),
                        scaled_pair(payload.y, gain), scaled_pair(payload.y >> 16, gain));
    *second = make_uint4(scaled_pair(payload.z, gain), scaled_pair(payload.z >> 16, gain),
                         scaled_pair(payload.w, gain), scaled_pair(payload.w >> 16, gain));
    return false;
}

template <int Operand>
__device__ void issue_raw(Shared& shared, const LongTensorMaps& maps, int kv_head, int kv_heads,
                          int begin, int chunks) {
    constexpr int tiles_per_page = mxfp8_page_size / raw_tokens;
    for (int tile = 0; tile < chunks; ++tile) {
        const int slot = tile % raw_stages;
        const unsigned epoch = stage_epoch<raw_stages>(tile);
        if (tile >= raw_stages)
            wait(&shared.raw_released[Operand][slot], epoch ^ 1U);
        const int logical = begin + tile;
        const int page = shared.pages[(logical / tiles_per_page) - (begin / tiles_per_page)];
        const int page_tile = logical % tiles_per_page;
        const auto barrier = shared_address(&shared.raw_ready[Operand][slot]);
        asm volatile(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(barrier),
            "r"(static_cast<unsigned>(sizeof(RawTile) / 2))
            : "memory");
        auto& raw = shared.raw[slot];
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global."
                     "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
                         shared_address(raw.payload[Operand])),
                     "l"(&maps.payload[Operand]), "r"(kv_head * columns),
                     "r"((page * mxfp8_page_size) + (page_tile * raw_tokens)), "r"(barrier)
                     : "memory");
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global."
                     "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
                         shared_address(raw.scale[Operand])),
                     "l"(&maps.scale[Operand]), "r"(page_tile * raw_scale_width), "r"(0),
                     "r"((page * kv_heads) + kv_head), "r"(barrier)
                     : "memory");
    }
}

template <int Operand, bool Tail, typename Decoded>
__device__ __forceinline__ void decode_operand(Shared& shared, Decoded& decoded, int slot,
                                               int first, int end, int producer) {
    constexpr int vector_width = 16;
    constexpr int partitions = Operand == 0 ? key_stripes : 1;
    constexpr int vectors = columns / (partitions * vector_width);
    constexpr int producer_threads = copy_warps * 32 / partitions;
    const int partition = producer / producer_threads;
    const int local = producer % producer_threads;
    const int vector = (partition * vectors) + (local % vectors);
    const int channel = vector * vector_width;
    const int group = channel / tmem_swizzle;
    const int column = channel % tmem_swizzle;
    const auto& raw = shared.raw[slot];
    int first_invalid = text_attention_max_tokens;
    const auto row = static_cast<unsigned>(local / vectors);
    const int first_row = static_cast<int>(row ^ (static_cast<unsigned>(group) & 1U));
#pragma unroll 2
    for (int index = first_row; index < keys; index += producer_threads / vectors) {
        const int raw_index = index;
        const int scale_row = raw_index % mxfp8_group_size;
        const int scale_column =
            (raw_index / mxfp8_group_size * mxfp8_groups) + (channel / mxfp8_group_size);
        const int swizzled = tmem_swizzled(index, column);
        const auto scale = raw.scale[Operand][scale_row][scale_column];
        const bool visible = !Tail || first + index < end;
        const bool invalid = expand<Tail>(decoded[group][index], swizzled,
                                          raw.payload[Operand][raw_index][vector], scale, visible);
        if (invalid || (Operand == 1 && visible && scale > 129)) {
            first_invalid = min(first_invalid, first + index);
        }
    }
    if (__any_sync(full, first_invalid < text_attention_max_tokens)) {
        for (int offset = 16; offset > 0; offset /= 2) {
            first_invalid = min(first_invalid, __shfl_xor_sync(full, first_invalid, offset));
        }
        if (!(producer % 32))
            atomicMin(&shared.bad_key, first_invalid);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
}

template <int Operand>
__device__ void load_operands(Shared& shared, const LongRequest& request, int begin, int chunks) {
    constexpr int producer_warp = Operand == 0 ? key_warp : value_warp;
    const int producer = static_cast<int>(threadIdx.x) - (producer_warp * 32);
    const int plane = producer / (copy_warps * 32 / key_stripes);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % stages;
        const int raw_slot = chunk % raw_stages;
        const unsigned raw_epoch = stage_epoch<raw_stages>(chunk);
        const int first = (begin + chunk) * keys;
        const int end = request.first + request.count;
        wait(&shared.raw_ready[Operand][raw_slot], raw_epoch);
        if constexpr (Operand == 0) {
            if (chunk != 0)
                wait(&shared.key_released[plane], stage_epoch<1>(chunk - 1));
        } else if (chunk >= value_slots) {
            wait(&shared.outputs[slot], stage_epoch<stages>(chunk - value_slots));
        }
        auto& decoded = [&] -> auto& {
            if constexpr (Operand == 0)
                return shared.key;
            else
                return shared.value[slot];
        }();
        if (first + keys <= end)
            decode_operand<Operand, false>(shared, decoded, raw_slot, first, end, producer);
        else
            decode_operand<Operand, true>(shared, decoded, raw_slot, first, end, producer);
        if (!(producer % 32)) {
            arrive(Operand == 0 ? &shared.key_ready[plane] : &shared.value_ready[slot]);
            arrive(&shared.raw_released[Operand][raw_slot]);
        }
    }
}

template <bool MnMajor = false>
__device__ __forceinline__ std::uint64_t descriptor(const void* pointer) {
    return smem_descriptor(pointer, MnMajor ? 512 : 1);
}

__device__ __forceinline__ void issue_scores(Shared& shared, int chunk) {
    const int slot = chunk % stages;
    const auto score = shared.tensor + score_columns + (slot * members);
#pragma unroll
    for (int plane = 0; plane < key_stripes; ++plane) {
        wait(&shared.key_ready[plane], stage_epoch<1>(chunk));
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
        for (int dim = plane * stripe; dim < (plane + 1) * stripe; dim += 16) {
            const int group = dim / tmem_swizzle;
            const int column = dim % tmem_swizzle;
            mma(score, descriptor(&shared.key[group][0][column]),
                descriptor(&shared.query[group][0][column]),
                mma_instruction<members, false, keys>(), dim != 0);
        }
        commit(&shared.key_released[plane]);
    }
    commit(&shared.scores[slot]);
}

__device__ void issue_mmas(Shared& shared, int chunks) {
    issue_scores(shared, 0);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % stages;
        const unsigned epoch = stage_epoch<stages>(chunk);
        if (chunk + 1 < chunks)
            issue_scores(shared, chunk + 1);
        wait(&shared.probabilities[slot], epoch);
        wait(&shared.corrected[slot], epoch);
        wait(&shared.value_ready[slot], epoch);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
        for (int token = 0; token < keys; token += 16) {
            const auto probability = descriptor(&shared.probability[slot][0][token]);
            const auto residual = descriptor(&shared.residual[slot][0][token]);
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const auto value = descriptor<true>(
                    &shared.value[chunk % value_slots][part * stripe / tmem_swizzle][token][0]);
                const unsigned output = shared.tensor + (part * members);
                constexpr unsigned a_mn_major = 1U << 15;
                constexpr auto op = mma_instruction<members, false, stripe>() | a_mn_major;
                mma(output, value, probability, op, (chunk != 0) || (token != 0));
                mma(output, value, residual, op, true);
            }
        }
        commit(&shared.outputs[slot]);
    }
}

__device__ __forceinline__ void store_tensor(unsigned address, const float* values) {
    unsigned bits[members];
#pragma unroll
    for (int member = 0; member < members; ++member)
        bits[member] = __float_as_uint(values[member]);
    tensor_store(address, bits);
}

__device__ __forceinline__ unsigned transpose_bank_mask(int token) {
    const auto row = static_cast<unsigned>(token);
    return ((row & 3U) << 3U) | (row & 4U);
}

template <bool Tail>
__device__ __forceinline__ void soften_chunk(Shared& shared, SoftmaxTile tile, Online& state) {
    const auto [slot, visible, member, phase] = tile;
    float values[keys / 4];
    float maximum = state.maximum;
#pragma unroll
    for (int index = 0; index < keys / 4; ++index) {
        const int token = (index * 4) + phase;
        const auto column = static_cast<unsigned>(member) ^ transpose_bank_mask(token);
        const float value = shared.transposed[slot][token][column] * log2_scale;
        const bool live = !Tail || token < visible;
        state.bad |= live && !isfinite(value);
        values[index] = live ? value : -CUDART_INF_F;
        maximum = fmaxf(maximum, values[index]);
    }
    maximum = fmaxf(maximum, __shfl_xor_sync(full, maximum, 8));
    maximum = fmaxf(maximum, __shfl_xor_sync(full, maximum, 16));
    const float delta = state.maximum == maximum ? 0.0F : state.maximum - maximum;
    const float history = exp2f(delta);
    state.bad |= isfinite(state.maximum) && delta < -126.0F;
    if (phase == 0)
        shared.history[slot][member] = history;
    float sum = 0.0F;
    const float base = isfinite(maximum) ? maximum : 0.0F;
#pragma unroll
    for (int index = 0; index < keys / 4; ++index) {
        const int token = (index * 4) + phase;
        const float relative = values[index] - base;
        const float weight = exp2f(relative);
        state.bad |= (!Tail || token < visible) && relative < -126.0F;
        sum += weight;
        const auto high = __float2bfloat16_rn(weight);
        const auto low = __float2bfloat16_rn(weight - __bfloat162float(high));
        const int col = tmem_swizzled(member, token);
        shared.probability[slot][member][col] = __bfloat16_as_ushort(high);
        shared.residual[slot][member][col] = __bfloat16_as_ushort(low);
    }
    const float paired = sum + __shfl_xor_sync(full, sum, 16);
    const float combined = paired + __shfl_xor_sync(full, paired, 8);
    state.mass = fmaf(state.mass, history, combined);
    state.maximum = maximum;
}

__device__ void correct(Shared& shared, Correction correction) {
    const auto [chunk, tensor_row] = correction;
    const int slot = chunk % stages;
    const int previous = chunk - 1;
    wait(&shared.probabilities[slot], stage_epoch<stages>(chunk));
    wait(&shared.outputs[previous % stages], stage_epoch<stages>(previous));
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const bool changed =
        __any_sync(full, static_cast<int>(shared.history[slot][threadIdx.x % 32] != 1.0F)) != 0;
    if (!changed)
        return;
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
        float values[members];
        tensor_load(tensor_row + (part * members), values);
        tensor_load_wait();
#pragma unroll
        for (int member = 0; member < members; ++member) {
            values[member] *= shared.history[slot][member];
        }
        store_tensor(tensor_row + (part * members), values);
    }
    tensor_store_release();
}

__device__ __forceinline__ void transpose_scores(float (&row)[members],
                                                 float (&transposed)[keys][members], int token) {
#pragma unroll
    for (int query = 0; query < members; query += 4) {
        const auto column = static_cast<unsigned>(query) ^ transpose_bank_mask(token);
        auto* output = transposed[token] + column;
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(shared_address(output)),
                     "f"(row[query]), "f"(row[query + 1]), "f"(row[query + 2]), "f"(row[query + 3])
                     : "memory");
    }
}

template <int Splits>
__device__ void softmax(Shared& shared, const LongRequest& request, SplitWork work) {
    const auto [begin, chunks, warp, split, kv_head] = work;
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int member = (warp * 8) + (lane % 8);
    const int position =
        member < request.count * group_heads ? request.first + (member / group_heads) : -1;
    const unsigned tensor_row = shared.tensor + (static_cast<unsigned>(warp * 32) << 16U);
    Online state{-CUDART_INF_F, 0.0F, false};
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % stages;
        const unsigned epoch = stage_epoch<stages>(chunk);
        wait(&shared.scores[slot], epoch);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        float row[members];
        tensor_load(tensor_row + score_columns + (slot * members), row);
        tensor_load_wait();
        if (lane < key_rows_per_warp) {
            const int token = (warp * key_rows_per_warp) + lane;
            transpose_scores(row, shared.transposed[slot], token);
        }
        __syncwarp();
        if (!lane)
            arrive(&shared.score_read[slot]);
        wait(&shared.score_read[slot], epoch);
        const int first_token = (begin + chunk) * keys;
        if (first_token + keys <= request.first + 1)
            soften_chunk<false>(shared, {slot, keys, member, lane / 8}, state);
        else
            soften_chunk<true>(shared, {slot, position + 1 - first_token, member, lane / 8}, state);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (!lane)
            arrive(&shared.probabilities[slot]);
        if (chunk)
            correct(shared, {chunk, tensor_row});
        __syncwarp();
        if (!lane)
            arrive(&shared.corrected[slot]);
    }
    const int final = chunks - 1;
    wait(&shared.outputs[final % stages], stage_epoch<stages>(final));
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    auto bad = static_cast<unsigned>(state.bad);
    bad |= __shfl_xor_sync(full, bad, 8);
    bad |= __shfl_xor_sync(full, bad, 16);
    if (lane < 8 && position >= 0) {
        auto& out = partials<Splits>(request.rows[member / group_heads].scratch,
                                     (kv_head * group_heads) + (member % group_heads))[split];
        out.mass = state.mass;
        const unsigned repair = (bad != 0U ? 1U : 0U) | (shared.bad_query[member] ? 2U : 0U) |
                                (shared.bad_key <= position ? 4U : 0U);
        out.maximum = repair != 0U ? __uint_as_float(0x7fc00000U | repair) : state.maximum;
    }
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
        float values[members];
        tensor_load(tensor_row + (part * members), values);
        tensor_load_wait();
        const int channel = (part * stripe) + (warp * 32) + lane;
#pragma unroll
        for (int query = 0; query < long_rows * group_heads; ++query) {
            if (query >= request.count * group_heads)
                break;
            auto& out = partials<Splits>(request.rows[query / group_heads].scratch,
                                         (kv_head * group_heads) + (query % group_heads))[split];
            out.value[channel] = values[query];
        }
    }
}

template <int Splits>
__device__ __forceinline__ void decode_long_body(Shared& shared, const LongRequest& request,
                                                 const LongTensorMaps& maps) {
    const int last_position = request.first + request.count - 1;
    const int split = static_cast<int>(blockIdx.x);
    const int splits = Splits == max_splits ? split_count(last_position) : Splits;
    if (split >= splits)
        return;
    const int total = (request.first / keys) + 1;
    const int first = split * total / splits;
    const int last =
        split + 1 == splits ? (last_position / keys) + 1 : (split + 1) * total / splits;
    const int first_page = first * keys / mxfp8_page_size;
    const int last_page = (last - 1) * keys / mxfp8_page_size;
    for (int page = first_page + threadIdx.x; page <= last_page; page += threads) {
        shared.pages[page - first_page] = request.pages.device_pages[page];
    }
    const int warp = static_cast<int>(threadIdx.x / 32);
    const int kv_head = static_cast<int>(blockIdx.y);
    initialize(shared);
    load_queries(shared, request, kv_head);
    __syncthreads();
    if (warp < 4) {
        softmax<Splits>(shared, request, {first, last - first, warp, split, kv_head});
    } else if (warp == mma_warp) {
        issue_mmas(shared, last - first);
    } else if (warp >= raw_warp) {
        if (threadIdx.x % 32 == 0) {
            if (warp == raw_warp) {
                issue_raw<0>(shared, maps, kv_head, request.cache.kv_heads, first, last - first);
            } else {
                issue_raw<1>(shared, maps, kv_head, request.cache.kv_heads, first, last - first);
            }
        }
    } else if (warp < value_warp) {
        load_operands<0>(shared, request, first, last - first);
    } else {
        load_operands<1>(shared, request, first, last - first);
    }
    __syncthreads();
    if (warp == mma_warp)
        tensor_dealloc(shared.tensor);
}

__device__ __forceinline__ Shared& long_decode_shared() {
    alignas(1024) extern __shared__ unsigned char storage[];
    return *reinterpret_cast<Shared*>(storage);
}

template <int Splits>
__global__ __launch_bounds__(threads, 1) void decode_long(const __grid_constant__ LongBatch batch,
                                                          const __grid_constant__ BatchMaps maps) {
    decode_long_body<Splits>(long_decode_shared(), batch.requests[blockIdx.z],
                             maps.requests[blockIdx.z]);
}

template <int Splits>
__global__
__launch_bounds__(threads, 1) void decode_bound_long(const __grid_constant__ BoundLongBatch batch) {
    const auto& binding = *batch.requests[blockIdx.z];
    const int warp = static_cast<int>(threadIdx.x) / 32;
    if ((warp == raw_warp || warp == raw_warp + 1) && threadIdx.x % 32 == 0) {
        const int operand = warp - raw_warp;
        asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(
                         &binding.maps.payload[operand])
                     : "memory");
        asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(
                         &binding.maps.scale[operand])
                     : "memory");
    }
    decode_long_body<Splits>(long_decode_shared(), binding.request, binding.maps);
}

std::optional<cudaError_t> encode_maps(const LongRequest* batch, int requests,
                                       LongTensorMaps* maps) {
    void* symbol = nullptr;
    cudaDriverEntryPointQueryResult query{};
    const auto status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &symbol, 12000,
                                                         cudaEnableDefault, &query);
    if (status != cudaSuccess) {
        const auto failure = long_decode_status(status);
        if (failure == cudaErrorNotSupported || failure == cudaErrorSymbolNotFound) {
            return std::nullopt;
        }
        return failure;
    }
    if ((symbol == nullptr) || query != cudaDriverEntryPointSuccess)
        return std::nullopt;
    const auto encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(symbol);
    constexpr auto scale_width =
        (static_cast<cuuint64_t>(mxfp8_page_size) / mxfp8_group_size) * mxfp8_groups;
    constexpr cuuint64_t scale_strides[]{scale_width, scale_width * mxfp8_group_size};
    constexpr cuuint32_t payload_box[]{columns, raw_tokens};
    constexpr cuuint32_t scale_box[]{raw_scale_width, mxfp8_group_size, 1};
    constexpr cuuint32_t elements[]{1, 1, 1};
    const auto encode_operand = [&]<std::size_t Rank>(SglangOpsSm100LongGqaTensorMapV1& map,
                                                      void* data, const cuuint64_t(&shape)[Rank],
                                                      const cuuint64_t(&strides)[Rank - 1],
                                                      const cuuint32_t(&box)[Rank]) {
        CUtensorMap native{};
        const auto result =
            encode(&native, CU_TENSOR_MAP_DATA_TYPE_UINT8, Rank, data, shape, strides, box,
                   elements, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                   CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (result == CUDA_SUCCESS) {
            map = std::bit_cast<SglangOpsSm100LongGqaTensorMapV1>(native);
        }
        return result;
    };
    for (int request = 0; request < requests; ++request) {
        const auto& cache = batch[request].cache;
        const auto pages = static_cast<cuuint64_t>(cache.page_count);
        const cuuint64_t payload_width = static_cast<cuuint64_t>(cache.kv_heads) * columns;
        const cuuint64_t payload_strides[]{payload_width};
        const cuuint64_t payload_shape[]{payload_width, pages * mxfp8_page_size};
        const cuuint64_t scale_shape[]{scale_width, mxfp8_group_size, pages * cache.kv_heads};
        void* payload[]{cache.key_payload, cache.value_payload};
        void* scale[]{cache.key_scales, cache.value_scales};
        auto& map = maps[request];
        for (int operand = 0; operand < 2; ++operand) {
            auto result = encode_operand(map.payload[operand], payload[operand], payload_shape,
                                         payload_strides, payload_box);
            if (result == CUDA_SUCCESS) {
                result = encode_operand(map.scale[operand], scale[operand], scale_shape,
                                        scale_strides, scale_box);
            }
            if (result == CUDA_ERROR_INVALID_VALUE || result == CUDA_ERROR_NOT_SUPPORTED) {
                return std::nullopt;
            }
            if (result != CUDA_SUCCESS) {
                const auto status = ops_sm100::cuda_driver_status(result);
                return long_decode_status(
                    ops_sm100::terminal_cuda_error(status) ? status : cudaErrorUnknown);
            }
        }
    }
    return cudaSuccess;
}

}

cudaError_t long_decode_status(cudaError_t status) {
    const auto pending = cudaGetLastError();
    if (status == cudaSuccess)
        return pending;
    return !ops_sm100::terminal_cuda_error(status) && ops_sm100::terminal_cuda_error(pending)
               ? pending
               : status;
}

LongDecodeShape long_decode_shape(const LongBatch& batch, int requests) {
    bool rank_wide = requests == long_rank_wide_requests;
    for (int index = 0; index < requests; ++index) {
        const auto& request = batch.requests[index];
        if (request.count < 1 || request.count > long_rows)
            return {};
        rank_wide &= request.count == long_rows &&
                     request.cache.kv_heads == gqa_rank_geometry.kv_heads &&
                     request.first >= long_min_position && request.first < long_rank_wide_end;
    }
    if (rank_wide)
        return {long_rank_wide_splits};
    if (requests == 1 && batch.requests[0].cache.kv_heads == gqa_rank_geometry.kv_heads &&
        batch.requests[0].first >= long_min_position)
        return {long_single_rank_splits};
    return {max_splits};
}

namespace {
std::optional<cudaError_t> long_decode_supported() {
    if (const auto pending = cudaPeekAtLastError(); pending != cudaSuccess)
        return pending;
    int device = 0;
    auto status = long_decode_status(cudaGetDevice(&device));
    if (status != cudaSuccess)
        return status;
    cudaDeviceProp prop{};
    status = long_decode_status(cudaGetDeviceProperties(&prop, device));
    if (status != cudaSuccess)
        return status;
    if (prop.major != 10 || prop.minor != 0 || prop.sharedMemPerBlockOptin < sizeof(Shared)) {
        return std::nullopt;
    }
    return cudaSuccess;
}

template <auto Regular, auto Rank, auto Wide, typename Batch>
cudaError_t submit_long_decode(const Batch& batch, int requests, int kv_heads,
                               LongDecodeShape shape, void** arguments, cudaStream_t stream) {
    auto kernel = Regular;
    if (shape.splits == long_rank_wide_splits) {
        kernel = Wide;
    } else if (shape.splits == long_single_rank_splits) {
        kernel = Rank;
    }
    auto status = long_decode_status(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Shared)));
    if (status != cudaSuccess)
        return status;
    status = long_decode_status(cudaLaunchKernel(kernel, dim3(shape.splits, kv_heads, requests),
                                                 threads, arguments, sizeof(Shared), stream));
    if (status != cudaSuccess)
        return status;
    if constexpr (std::is_same_v<Batch, LongBatch>) {
        return long_decode_status(combine_long_decode(batch, requests, shape.splits, stream));
    } else {
        return long_decode_status(
            combine_long_decode(batch, requests, kv_heads, shape.splits, stream));
    }
}
}

std::optional<cudaError_t> prepare_long_decode_binding(LongGraphBinding& binding) {
    const auto supported = long_decode_supported();
    if (!supported || *supported != cudaSuccess)
        return supported;
    return encode_maps(&binding.request, 1, &binding.maps);
}

std::optional<cudaError_t> launch_long_decode(LongBatch& batch, int requests, cudaStream_t stream) {
    if (requests < 1 || requests > long_requests)
        return std::nullopt;
    const auto shape = long_decode_shape(batch, requests);
    if (shape.splits == 0)
        return std::nullopt;
    const auto supported = long_decode_supported();
    if (!supported || *supported != cudaSuccess)
        return supported;
    BatchMaps maps{};
    const auto encoded = encode_maps(batch.requests, requests, maps.requests);
    if (const auto pending = cudaPeekAtLastError(); pending != cudaSuccess)
        return pending;
    if (!encoded || *encoded != cudaSuccess)
        return encoded;
    void* arguments[] = {&batch, &maps};
    return submit_long_decode<decode_long<max_splits>, decode_long<long_single_rank_splits>,
                              decode_long<long_rank_wide_splits>>(
        batch, requests, batch.requests[0].cache.kv_heads, shape, arguments, stream);
}

std::optional<cudaError_t> launch_long_decode(BoundLongBatch& batch, int requests, int kv_heads,
                                              LongDecodeShape shape, cudaStream_t stream) {
    if (requests < 1 || requests > long_requests || shape.splits == 0)
        return std::nullopt;
    void* arguments[] = {&batch};
    return submit_long_decode<decode_bound_long<max_splits>,
                              decode_bound_long<long_single_rank_splits>,
                              decode_bound_long<long_rank_wide_splits>>(batch, requests, kv_heads,
                                                                        shape, arguments, stream);
}
}
