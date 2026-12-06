#include "sglang/ops/deepseek_v41.h"
#include "sglang/ops/detail/mega_prefill.h"
#include "sglang/ops/detail/sparse_prefill.h"

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cute/arch/copy_sm100_tma.hpp>
#include <cutlass/arch/barrier.h>
#include <math_constants.h>

#include <algorithm>
#include <bit>
#include <cuda.h>

namespace sglang::deepseek_v41 {
namespace {
constexpr int heads = 64;
constexpr int channels = 512;
constexpr int keys = 64;
constexpr int output_width = 256;
constexpr int ropes = 64;
constexpr int threads = 128;
constexpr unsigned full = 0xffffffffU;
constexpr float log2e = 1.4426950408889634F;
constexpr float initial_origin = -1.0e6F;
using Bits = uint16_t;
using Word = uint32_t;

enum class RecordFormat : uintptr_t { mxfp8, nvfp4 };

struct Inputs {
    const __nv_bfloat16* query;
    const float* sink;
    const QuerySpan* spans;
    const int32_t* selected;
    const float* rope;
    int32_t physical_pages;
};

struct alignas(1024) Tile {
    Bits q[channels / keys][heads][keys];
    Bits k[channels / keys][keys][keys];
    Bits probability[heads][keys];
    uintptr_t records[keys];
    uint32_t rescale[4];
    uint32_t tmem;
    uint64_t barrier;
    cutlass::arch::ClusterTransactionBarrier gather;
    alignas(16) int32_t bank_indices[keys];
};

__device__ Word smem(const void* ptr) {
    return static_cast<Word>(__cvta_generic_to_shared(ptr));
}

struct TileCoordinate {
    int row;
    int column;
};

__device__ int swizzle(TileCoordinate coordinate) {
    const int row = coordinate.row;
    const int col = coordinate.column;
    const auto row_bits = static_cast<Word>(row);
    const auto column_bits = static_cast<Word>(col);
    return static_cast<int>(column_bits ^ ((row_bits & 7U) * 8U));
}

template <bool mn_major = false> __device__ uint64_t descriptor(const void* ptr) {
    constexpr uint64_t leading = mn_major ? 512 : 1;
    return (2ULL << 61) | (1ULL << 46) | (64ULL << 32) | (leading << 16) | (smem(ptr) >> 4);
}

struct MmaOperands {
    const void* left;
    const void* right;
};

template <int N, bool mn_major = false>
__device__ void mma(Word destination, MmaOperands operands, bool accumulate) {
    constexpr Word format = (1U << 4) | (1U << 7) | (1U << 10);
    constexpr Word instruction =
        (Word{heads / 16} << 24) | (Word{N / 8} << 17) | (Word{mn_major} << 16) | format;
    asm volatile("{ .reg .pred use_d; setp.ne.u32 use_d, %4, 0; "
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, use_d; }" ::"r"(destination),
                 "l"(descriptor(operands.left)), "l"(descriptor<mn_major>(operands.right)),
                 "r"(instruction), "r"(static_cast<Word>(accumulate))
                 : "memory");
}

__device__ void commit(Word barrier) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(barrier)
                 : "memory");
}

enum class MmaPhase : Word { score, value };

__device__ void wait(Word barrier, MmaPhase phase) {
    asm volatile("{ .reg .pred done; L_WAIT: "
                 "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%0], %1; "
                 "@!done bra.uni L_WAIT; } tcgen05.fence::after_thread_sync;" ::"r"(barrier),
                 "r"(static_cast<Word>(phase))
                 : "memory");
}

__device__ void read_fragment(Word ptr, float (&v)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,"
                 "%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
                 "%24,%25,%26,%27,%28,%29,%30,%31}, [%32]; tcgen05.wait::ld.sync.aligned;"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]),
                   "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
                   "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]),
                   "=f"(v[18]), "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]),
                   "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]),
                   "=f"(v[30]), "=f"(v[31])
                 : "r"(ptr)
                 : "memory");
}

__device__ void store_fragment(Word ptr, const float (&v)[32]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,"
                 "%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,"
                 "%25,%26,%27,%28,%29,%30,%31,%32}; tcgen05.wait::st.sync.aligned;" ::"r"(ptr),
                 "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]),
                 "f"(v[7]), "f"(v[8]), "f"(v[9]), "f"(v[10]), "f"(v[11]), "f"(v[12]), "f"(v[13]),
                 "f"(v[14]), "f"(v[15]), "f"(v[16]), "f"(v[17]), "f"(v[18]), "f"(v[19]), "f"(v[20]),
                 "f"(v[21]), "f"(v[22]), "f"(v[23]), "f"(v[24]), "f"(v[25]), "f"(v[26]), "f"(v[27]),
                 "f"(v[28]), "f"(v[29]), "f"(v[30]), "f"(v[31])
                 : "memory");
}

__device__ void stage_q(Tile& tile, const __nv_bfloat16* query, const float* trig) {
    for (int i = static_cast<int>(threadIdx.x); i < heads * channels / 8; i += threads) {
        const int col = (i % (channels / 8)) * 8;
        const int head = i / (channels / 8);
        auto* dest = &tile.q[col / keys][head][swizzle({head, col % keys})];
        if (col < channels - ropes) {
            *reinterpret_cast<uint4*>(dest) = reinterpret_cast<const uint4*>(query)[i];
        } else {
            const int basis = (col - channels + ropes) / 2;
            for (int j = 0; j < 8; j += 2) {
                const float a = __bfloat162float(query[(i * 8) + j]);
                const float b = __bfloat162float(query[(i * 8) + j + 1]);
                const float cosine = trig[basis + (j / 2)];
                const float sine = trig[(ropes / 2) + basis + (j / 2)];
                dest[j] = __bfloat16_as_ushort(__float2bfloat16(fmaf(a, cosine, -b * sine)));
                dest[j + 1] = __bfloat16_as_ushort(__float2bfloat16(fmaf(a, sine, b * cosine)));
            }
        }
    }
}

__device__ uintptr_t record_pointer(const void* pointer, RecordFormat format) {
    return reinterpret_cast<uintptr_t>(pointer) | static_cast<uintptr_t>(format);
}

__device__ uintptr_t resolve_swa(CacheView cache, QuerySpan span, int offset) {
    const int pos = span.swa_first + offset;
    if (pos >= span.swa_end)
        return 0;
    const bool chunk = pos >= span.swa_chunk_first;
    if (!chunk && span.swa_ring_rows <= 0)
        return 0;
    const int64_t physical = chunk ? span.swa_chunk_base + pos - span.swa_chunk_first
                                   : span.swa_ring_base + (pos % span.swa_ring_rows);
    if (physical < 0)
        return 0;
    const auto* source = chunk ? cache.swa_chunk : cache.swa_ring;
    return source != nullptr
               ? record_pointer(source + (physical * swa_row_bytes), RecordFormat::mxfp8)
               : 0;
}

__device__ uintptr_t resolve_global(CacheView cache, int physical_pages, QuerySpan span,
                                    int logical) {
    if (logical < 0 || logical >= span.global_visible)
        return 0;
    const int page = cache.pages[span.page_offset + (logical / cache.page_rows)];
    if (page < 0 || page >= physical_pages)
        return 0;
    const int row = logical % cache.page_rows;
    const int64_t physical = (static_cast<int64_t>(page) * cache.page_rows) + row;
    return record_pointer(cache.global + (physical * global_row_bytes), RecordFormat::nvfp4);
}

struct Nvfp4Scale {
    Word bits;
};
struct Mxfp8Scale {
    uint16_t bits;
};

__device__ Word unpack_fp4(unsigned char data, Nvfp4Scale scale) {
    const auto bits = __nv_cvt_fp4x2_to_bf162raw(data, __NV_E2M1);
    const Word values = static_cast<Word>(bits.x) | (static_cast<Word>(bits.y) << 16);
    Word result{};
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(values), "r"(scale.bits));
    return result;
}

__device__ Word unpack_fp8(uint16_t data, Mxfp8Scale scale) {
    Word result{};
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;"
        : "=r"(result)
        : "h"(data), "h"(scale.bits));
    return result;
}

struct RecordAddress {
    uintptr_t bits;
};

__device__ uint4 load_record(RecordAddress address, int group) {
    const auto encoded = address.bits;
    const auto* record = reinterpret_cast<const uint8_t*>(encoded & ~uintptr_t{1});
    if (record == nullptr)
        return {};
    const auto format = static_cast<RecordFormat>(encoded & 1);
    if (format == RecordFormat::nvfp4) {
        const auto bits = reinterpret_cast<const uint32_t*>(record)[group];
        const auto raw_scale = record[(channels / 2) + (group / 2)];
        const uint16_t scale_pair = static_cast<uint16_t>(raw_scale) * 257;
        Nvfp4Scale scale{};
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(scale.bits) : "h"(scale_pair));
        return {
            unpack_fp4(static_cast<uint8_t>(bits), scale),
            unpack_fp4(static_cast<uint8_t>(bits >> 8), scale),
            unpack_fp4(static_cast<uint8_t>(bits >> 16), scale),
            unpack_fp4(static_cast<uint8_t>(bits >> 24), scale),
        };
    }
    const auto bits = reinterpret_cast<const uint2*>(record)[group];
    const Mxfp8Scale scale{static_cast<uint16_t>(record[channels + (group / 4)] * 257U)};
    return {
        unpack_fp8(static_cast<uint16_t>(bits.x), scale),
        unpack_fp8(static_cast<uint16_t>(bits.x >> 16), scale),
        unpack_fp8(static_cast<uint16_t>(bits.y), scale),
        unpack_fp8(static_cast<uint16_t>(bits.y >> 16), scale),
    };
}

__device__ void stage_kv(Tile& tile) {
    for (int i = static_cast<int>(threadIdx.x); i < keys * channels / 8; i += threads) {
        const int col = (i % (channels / 8)) * 8;
        const int key = i / (channels / 8);
        const auto data = load_record({tile.records[key]}, col / 8);
        auto* dest = &tile.k[col / keys][key][swizzle({key, col % keys})];
        *reinterpret_cast<uint4*>(dest) = data;
    }
}

__device__ void issue_scores(Tile& tile) {
    for (int plane = 0; plane < channels / keys; ++plane) {
#pragma unroll
        for (int k = 0; k < keys; k += 16) {
            const Word dest = tile.tmem + output_width + ((plane % 2) * keys);
            mma<keys>(dest, {&tile.q[plane][0][k], &tile.k[plane][0][k]}, plane >= 2 || k > 0);
        }
    }
    commit(smem(&tile.barrier));
}

struct Mass {
    float origin = initial_origin;
    float halves[2]{};
};

struct HeadSlice {
    Word address;
    Word warp;
    int lane;
};

__device__ float probabilities(Tile& tile, Mass& mass, HeadSlice slice, float gain) {
    const auto warp = slice.warp;
    const auto lane = slice.lane;
    float score[2][32];
    float maximum = -CUDART_INF_F;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float rail[32];
        const auto offset = slice.address + output_width + (half * 32);
        read_fragment(offset, score[half]);
        read_fragment(offset + keys, rail);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float value = score[half][j] + rail[j];
            score[half][j] = tile.records[(half * 32) + j] != 0 ? value : -CUDART_INF_F;
            maximum = fmaxf(maximum, score[half][j]);
        }
    }
    maximum *= gain;
    const auto warp_change =
        __any_sync(full, static_cast<int>(lane < 16 && maximum - mass.origin > 6.0F));
    if (lane == 0)
        tile.rescale[warp] = static_cast<Word>(warp_change);
    __syncthreads();
    if (lane >= 16)
        return 1.0F;
    const bool change = (tile.rescale[warp] | tile.rescale[warp ^ 1U]) != 0;
    const int head = (static_cast<int>(warp) * 16) + lane;
    const float next = change ? fmaxf(mass.origin, maximum) : mass.origin;
    const float retain = change ? exp2f(mass.origin - next) : 1.0F;
    mass.origin = next;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float sums[2]{};
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float p = exp2f(fmaf(score[half][j], gain, -next));
            const int token = (half * 32) + j;
            tile.probability[head][swizzle({head, token})] =
                __bfloat16_as_ushort(__float2bfloat16(p));
            sums[j % 2] += p;
        }
        mass.halves[half] = fmaf(mass.halves[half], retain, sums[0] + sums[1]);
    }
    return retain;
}

__device__ void scale_output(HeadSlice slice, float retain) {
    if (__any_sync(full, static_cast<int>(retain != 1.0F)) == 0)
        return;
    for (int col = 0; col < output_width; col += 32) {
        float values[32];
        read_fragment(slice.address + col, values);
#pragma unroll
        for (float& value : values)
            value *= retain;
        store_fragment(slice.address + col, values);
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ void issue_values(Tile& tile, bool accumulated) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int plane = half * (output_width / keys);
        const Word output = tile.tmem + (static_cast<Word>(half) << 20);
#pragma unroll
        for (int k = 0; k < keys; k += 16) {
            mma<output_width, true>(output, {&tile.probability[0][k], &tile.k[plane][k][0]},
                                    accumulated || k > 0);
        }
    }
    commit(smem(&tile.barrier));
}

__device__ void stage_output(Tile& tile, HeadSlice slice, const float* trig, float factor) {
    const int head = (static_cast<int>(slice.warp) * 16) + (slice.lane % 16);
    const int half = slice.lane / 16;
    auto* buffer = reinterpret_cast<Word*>(&tile.k[0][0][0]);
    auto* scales = reinterpret_cast<uint8_t*>(buffer + (heads * channels / 4));
    for (int col = 0; col < output_width; col += 32) {
        float value[32];
        read_fragment(slice.address + col, value);
        const int channel = (half * output_width) + col;
        if (channel >= channels - ropes) {
            const int basis = (channel - channels + ropes) / 2;
#pragma unroll
            for (int j = 0; j < 32; j += 2) {
                const float a = value[j];
                const float b = value[j + 1];
                const float cosine = trig[basis + (j / 2)];
                const float sine = trig[(ropes / 2) + basis + (j / 2)];
                value[j] = fmaf(a, cosine, b * sine);
                value[j + 1] = fmaf(-a, sine, b * cosine);
            }
        }
        float maximum = 0;
#pragma unroll
        for (float x : value)
            maximum = fmaxf(maximum, fabsf(x));
        const float scaled = fmaxf(maximum * factor, 1.0e-4F) / 448.0F;
        const Word exp = ((__float_as_uint(scaled) - 1) >> 23) + 1;
        const float inverse = factor * __uint_as_float((254U - exp) << 23);
        const auto group = (static_cast<int64_t>(head / 8) * 128) +
                           (static_cast<int64_t>(channel / 32) * 8) + (head % 8);
        scales[group] = static_cast<uint8_t>(exp);
        auto* dst = buffer + (group * 8);
#pragma unroll
        for (Word j = 0; j < 32; j += 4) {
            Word packed = 0;
#pragma unroll
            for (Word q = 0; q < 4; ++q) {
                const auto x =
                    __nv_cvt_float_to_fp8(value[j + q] * inverse, __NV_SATFINITE, __NV_E4M3);
                packed |= static_cast<Word>(x) << (q * 8);
            }
            dst[j / 4] = packed;
        }
    }
}

__device__ void store_output(Tile& tile, SparseAttentionOutput output, int row) {
    constexpr int groups = heads * channels / 32;
    const auto* buffer = reinterpret_cast<const uint4*>(&tile.k[0][0][0]);
    const auto* scales = reinterpret_cast<const uint8_t*>(buffer + (2LL * groups));
    const int thread = static_cast<int>(threadIdx.x);
    const int64_t base = static_cast<int64_t>(row) * groups;
    for (int i = thread; i < groups * 2; i += threads) {
        reinterpret_cast<uint4*>(output.values)[(base * 2) + i] = buffer[i];
        if (i < groups)
            output.scales[base + i] = scales[i];
    }
}

struct GatherBank {
    const CUtensorMap* map;
    int32_t global_rows;
    int32_t window_first;
    int32_t rows;
};

__device__ void stage_banked_kv(Tile& tile, const CUtensorMap& map, int first) {
    const auto thread = static_cast<int>(threadIdx.x);
    constexpr int rows_per_transaction = 4;
    constexpr int transactions = keys / rows_per_transaction;
    if (thread % 32 == 0) {
        for (int i = thread / 32; i < transactions; i += threads / 32) {
            const int row = i * rows_per_transaction;
            const auto indices = *reinterpret_cast<const int4*>(tile.bank_indices + row);
#pragma unroll
            for (int plane = 0; plane < channels / keys; ++plane) {
                constexpr auto hint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_LAST);
                auto* barrier = reinterpret_cast<uint64_t*>(&tile.gather);
                cute::SM100_TMA_LOAD_2D_GATHER4::copy(&map, barrier, hint, &tile.k[plane][row][0],
                                                      plane * keys, indices.x, indices.y, indices.z,
                                                      indices.w);
            }
        }
    }
    if (thread == 0)
        tile.gather.arrive_and_expect_tx(sizeof(tile.k));
    tile.gather.wait((first / keys) % 2);
}

struct KeyBatch {
    QuerySpan span;
    int row;
    int top;
    int first;
};

template <bool Banked>
__device__ void stage_records(Tile& tile, Inputs input, SparseAttentionPlan plan, GatherBank bank,
                              KeyBatch batch) {
    const auto thread = static_cast<int>(threadIdx.x);
    if (thread >= keys)
        return;
    const int slot = batch.first + thread;
    if (slot < batch.top) {
        const int64_t index = (static_cast<int64_t>(batch.row) * plan.top_k) + slot;
        const int logical = input.selected[index];
        const auto record = resolve_global(plan.cache, input.physical_pages, batch.span, logical);
        tile.records[thread] = record;
        if constexpr (Banked)
            tile.bank_indices[thread] = record != 0 && logical < bank.global_rows ? logical : -1;
        return;
    }
    const auto record = resolve_swa(plan.cache, batch.span, slot - batch.top);
    tile.records[thread] = record;
    if constexpr (Banked) {
        const int index =
            bank.global_rows + batch.span.swa_first - bank.window_first + slot - batch.top;
        tile.bank_indices[thread] =
            record != 0 && index >= bank.global_rows && index < bank.rows ? index : -1;
    }
}

template <bool Banked>
__device__ void attend_tile(Tile& tile, Inputs input, SparseAttentionPlan plan,
                            SparseAttentionOutput output, GatherBank bank) {
    const int thread = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const int lane = thread % 32;
    const auto warp = static_cast<Word>(thread / 32);
    const auto span = input.spans[row];
    const int top = max(0, min(plan.top_k, span.global_visible));
    const int count = top + max(0, span.swa_end - span.swa_first);
    const auto* trig = input.rope + (static_cast<int64_t>(row) * ropes);
    if (thread < 32) {
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512; "
            "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::"r"(smem(&tile.tmem))
            : "memory");
    }
    if (thread == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem(&tile.barrier))
                     : "memory");
        if constexpr (Banked) {
            tile.gather.init(1);
            cutlass::arch::fence_barrier_init();
        }
    }
    stage_q(tile, input.query + (static_cast<int64_t>(row) * heads * channels), trig);
    __syncthreads();
    const HeadSlice slice{tile.tmem + (warp << 21), warp, lane};
    const float gain = plan.scale * log2e;
    Mass mass{};
    for (int first = 0; first < max(count, 1); first += keys) {
        stage_records<Banked>(tile, input, plan, bank, {span, row, top, first});
        __syncthreads();
        if constexpr (Banked) {
            stage_banked_kv(tile, *bank.map, first);
        } else {
            stage_kv(tile);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
        }
        if (thread == 0)
            issue_scores(tile);
        wait(smem(&tile.barrier), MmaPhase::score);
        const float retain = probabilities(tile, mass, slice, gain);
        if (first > 0)
            scale_output(slice, __shfl_sync(full, retain, lane % 16));
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (thread == 0)
            issue_values(tile, first > 0);
        wait(smem(&tile.barrier), MmaPhase::value);
        __syncthreads();
    }
    const int head = (static_cast<int>(warp) * 16) + (lane % 16);
    const float sum = mass.halves[0] + mass.halves[1];
    const float factor =
        sum > 0.0F ? __fdividef(1.0F, sum + exp2f((input.sink[head] * log2e) - mass.origin)) : 0.0F;
    stage_output(tile, slice, trig, __shfl_sync(full, factor, lane % 16));
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    store_output(tile, output, row);
    if (thread < 32) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tile.tmem)
                     : "memory");
    }
}

__global__ __launch_bounds__(threads, 1) void attention(Inputs input, SparseAttentionPlan plan,
                                                        SparseAttentionOutput output) {
    alignas(1024) extern __shared__ unsigned char scratch[];
    attend_tile<false>(*reinterpret_cast<Tile*>(scratch), input, plan, output, {});
}

__global__ __launch_bounds__(threads,
                             1) void banked_attention(Inputs input, SparseAttentionPlan plan,
                                                      SparseAttentionOutput output,
                                                      __grid_constant__ const CUtensorMap map,
                                                      GatherBank bank) {
    alignas(1024) extern __shared__ unsigned char banked_scratch[];
    bank.map = &map;
    attend_tile<true>(*reinterpret_cast<Tile*>(banked_scratch), input, plan, output, bank);
}

constexpr int32_t prefill_window = 128;
constexpr int32_t prefill_top_k = max_index_topk + prefill_window;
constexpr int32_t prefill_scale_groups = heads * channels / 32;
constexpr int32_t prefill_scale_words = prefill_scale_groups / sizeof(uint32_t);
constexpr float fast_prefill_scale = 0.04419417382415922F;
static_assert(compact_sparse_prefill_tile_limit * prefill_top_k <=
              fused_sparse_prefill_kv_limit * 4 / 5);

struct FastPrefillScratch {
    __nv_bfloat16* query;
    int64_t* positions;
    int32_t* indices;
    int32_t* lengths;
    uint32_t* scales;
};

size_t padded_prefill_rows(int32_t rows) noexcept {
    constexpr size_t alignment = 4;
    return ((static_cast<size_t>(rows) + alignment - 1) / alignment) * alignment;
}

FastPrefillScratch fast_prefill_scratch(void* workspace, size_t rows) noexcept {
    auto* query = static_cast<__nv_bfloat16*>(workspace);
    auto* positions = reinterpret_cast<int64_t*>(query + (rows * heads * channels));
    auto* indices = reinterpret_cast<int32_t*>(positions + rows);
    auto* lengths = indices + (rows * prefill_top_k);
    auto* scales = reinterpret_cast<uint32_t*>(lengths + rows);
    return {query, positions, indices, lengths, scales};
}

__device__ void prepare_prefill_indices(SglangDeepSeekV41PrefillBatchV1 batch,
                                        FastPrefillScratch scratch, int32_t row) {
    const auto span = batch.spans[row];
    const auto window = span.swa_end - span.swa_first;
    const bool valid = span.global_visible >= 0 && span.global_visible <= batch.global_rows &&
                       span.swa_first >= batch.window_first && window >= 0 &&
                       window <= prefill_window &&
                       span.swa_end - batch.window_first <= batch.kv_rows - batch.global_rows;
    const auto top = valid ? min(batch.top_k, span.global_visible) : 0;
    const auto count = valid ? top + window : 0;
    auto* indices = scratch.indices + (static_cast<size_t>(row) * prefill_top_k);
    const auto* selected = batch.selected + (static_cast<size_t>(row) * batch.top_k);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    for (int32_t i = thread; i < top; i += threads) {
        const auto key = selected[i];
        indices[i] = resolve_global(batch.source, batch.physical_pages, span, key) != 0 ? key : -1;
    }
    for (int32_t i = thread; i < count - top; i += threads) {
        const auto logical = batch.global_rows + (span.swa_first - batch.window_first) + i;
        indices[top + i] = resolve_swa(batch.source, span, i) != 0 ? logical : -1;
    }
    if (thread == 0) {
        scratch.positions[row] = row;
        scratch.lengths[row] = count;
    }
}

__device__ void permute_prefill_query(const void* input, __nv_bfloat16* output, int32_t row) {
    constexpr int32_t chunks = channels / 16;
    constexpr int32_t groups = heads * chunks;
    constexpr int32_t vectors = 2;
    const auto thread = static_cast<int32_t>(threadIdx.x);
    const auto offset = static_cast<size_t>(row) * groups * vectors;
    const auto* query = static_cast<const uint4*>(input) + offset;
    auto* target = reinterpret_cast<uint4*>(output) + offset;
    for (int32_t i = thread; i < groups * vectors; i += threads) {
        const auto plane = i / (heads * vectors);
        const auto head = (i / vectors) % heads;
        const auto col = i % vectors;
        target[i] = query[(head * chunks * vectors) + (plane * vectors) + col];
    }
}

template <bool DirectQuery>
__global__ void prepare_prefill(SglangDeepSeekV41PrefillBatchV1 batch, FastPrefillScratch scratch) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    if constexpr (!DirectQuery)
        permute_prefill_query(batch.query, scratch.query, row);
    prepare_prefill_indices(batch, scratch, row);
}

__device__ uintptr_t compact_global(SglangDeepSeekV41PrefillCacheV1 cache, QuerySpan span,
                                    int32_t logical) {
    if (logical < 0 || logical >= span.global_visible || span.page_offset < 0 ||
        span.page_offset >= cache.page_table_rows ||
        logical / cache.source.page_rows >= cache.page_table_rows - span.page_offset)
        return 0;
    return resolve_global(cache.source, cache.physical_pages, span, logical);
}

__device__ uintptr_t compact_swa(SglangDeepSeekV41PrefillCacheV1 cache, QuerySpan span,
                                 int32_t offset) {
    const auto position = span.swa_first + offset;
    if (position >= span.swa_chunk_first) {
        const auto local = position - span.swa_chunk_first;
        if (span.swa_chunk_base < 0 ||
            span.swa_chunk_base >= static_cast<int64_t>(cache.chunk_rows) - local)
            return 0;
    } else if (span.swa_ring_rows <= 0 || span.swa_ring_base < 0 ||
               span.swa_ring_base > static_cast<int64_t>(cache.ring_rows) - span.swa_ring_rows) {
        return 0;
    }
    return resolve_swa(cache.source, span, offset);
}

__device__ int32_t compact_index(uintptr_t record, unsigned long long* addresses, unsigned mask) {
    if (record == 0)
        return -1;
    const auto key = static_cast<unsigned long long>(record);
    auto hash = static_cast<unsigned>((record >> 4) ^ (record >> 32) ^ (record & 1U));
    hash ^= hash >> 16;
    hash *= 0x7feb352dU;
    hash ^= hash >> 15;
    unsigned slot = hash & mask;
    while (true) {
        const auto previous = atomicCAS(addresses + slot, 0ULL, key);
        if (previous == 0 || previous == key)
            return static_cast<int32_t>(slot);
        slot = (slot + 1) & mask;
    }
}

__global__ void prepare_compact_prefill(SglangDeepSeekV41PrefillBatchV1 batch,
                                        SglangDeepSeekV41PrefillCacheV1 cache,
                                        FastPrefillScratch scratch, unsigned long long* addresses,
                                        unsigned mask) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    permute_prefill_query(batch.query, scratch.query, row);
    const auto span = batch.spans[row];
    const auto top = min(batch.top_k, max(0, span.global_visible));
    const auto window =
        span.swa_first >= 0 && span.swa_chunk_first >= 0 && span.swa_end >= span.swa_first
            ? min(span.swa_end - span.swa_first, prefill_window)
            : 0;
    const auto count = top + window;
    auto* indices = scratch.indices + (static_cast<size_t>(row) * prefill_top_k);
    const auto* selected = batch.selected + (static_cast<size_t>(row) * batch.top_k);
    for (auto i = thread; i < prefill_top_k; i += threads) {
        uintptr_t record = 0;
        if (i < top)
            record = compact_global(cache, span, selected[i]);
        else if (i < count)
            record = compact_swa(cache, span, i - top);
        indices[i] = compact_index(record, addresses, mask);
    }
    if (thread == 0) {
        scratch.positions[row] = row;
        scratch.lengths[row] = count;
    }
}

__global__ void gather_compact_prefill(const unsigned long long* addresses, uint4* kv, int slots) {
    constexpr int groups = channels / 8;
    constexpr int rows_per_block = threads / groups;
    const auto thread = static_cast<int>(threadIdx.x);
    const auto group = thread % groups;
    const auto first = (static_cast<int>(blockIdx.x) * rows_per_block) + (thread / groups);
    const auto stride = static_cast<int>(gridDim.x) * rows_per_block;
    for (auto row = first; row < slots; row += stride) {
        const auto record = static_cast<uintptr_t>(addresses[row]);
        if (record != 0)
            kv[(row * groups) + group] = load_record({record}, group);
    }
}

int32_t compact_slots(int32_t rows, int32_t top_k) noexcept {
    return static_cast<int32_t>(
        std::bit_ceil(static_cast<unsigned>(((rows * (top_k + prefill_window) * 5) + 3) / 4)));
}

__global__ void unpack_prefill_scales(const uint32_t* input, uint8_t* output, int32_t stride) {
    const auto row = static_cast<size_t>(blockIdx.x);
    auto* destination = reinterpret_cast<uint32_t*>(output) + (row * prefill_scale_words);
    for (auto word = static_cast<int32_t>(threadIdx.x); word < prefill_scale_words; word += threads)
        destination[word] = input[(static_cast<size_t>(word) * stride) + row];
}

cudaError_t launch_fast_prefill(SglangDeepSeekV41PrefillBatchV1 batch, FastPrefillScratch scratch,
                                int32_t stride, cudaStream_t stream, MegaPrefillLayout layout) {
    const bool direct = layout == MegaPrefillLayout::direct;
    const auto* query = direct ? batch.query : scratch.query;
    auto* scales = direct ? reinterpret_cast<uint32_t*>(batch.output.scales) : scratch.scales;
    const MegaPrefill launch{
        query,         batch.kv,          scratch.indices, scratch.lengths,
        batch.sink,    scratch.positions, batch.rotary,    batch.output.values,
        scales,        nullptr,           nullptr,         batch.rows,
        batch.kv_rows, prefill_top_k,     stride,          stream,
        layout,
    };
    const auto status = launch_mega_prefill(launch);
    if (status != cudaSuccess || direct)
        return status;
    unpack_prefill_scales<<<batch.rows, threads, 0, stream>>>(scratch.scales, batch.output.scales,
                                                              stride);
    return cudaGetLastError();
}

__global__ void gather_prefill(SglangDeepSeekV41PrefillCacheV1 cache, uint4* output, int32_t rows) {
    constexpr int groups = channels / 8;
    constexpr int rows_per_block = threads / groups;
    const auto thread = static_cast<int>(threadIdx.x);
    const int row = (static_cast<int>(blockIdx.x) * rows_per_block) + (thread / groups);
    if (row >= rows)
        return;
    auto window = cache.first;
    window.swa_end = cache.window_end;
    const auto record = row < cache.global_rows
                            ? resolve_global(cache.source, cache.physical_pages, window, row)
                            : resolve_swa(cache.source, window, row - cache.global_rows);
    const int group = thread % groups;
    output[(row * groups) + group] = load_record({record}, group);
}

bool valid_prefill_cache(SglangDeepSeekV41PrefillCacheV1 cache) noexcept {
    const auto& first = cache.first;
    if (first.swa_first < 0 || cache.window_end < first.swa_first || first.swa_chunk_first < 0 ||
        cache.global_rows < 0 || cache.global_rows > fused_sparse_prefill_shared_kv_limit())
        return false;
    if (cache.global_rows > 0 &&
        (cache.source.pages == nullptr || cache.source.global == nullptr ||
         cache.source.page_rows <= 0 || cache.physical_pages <= 0 || first.page_offset < 0 ||
         first.page_offset >= cache.page_table_rows ||
         (cache.global_rows - 1) / cache.source.page_rows >=
             cache.page_table_rows - first.page_offset))
        return false;
    const auto ring_end = std::min(first.swa_chunk_first, cache.window_end);
    if (ring_end > first.swa_first &&
        (cache.source.swa_ring == nullptr || first.swa_ring_rows <= 0 || first.swa_ring_base < 0 ||
         first.swa_ring_base > static_cast<int64_t>(cache.ring_rows) - first.swa_ring_rows))
        return false;
    return cache.window_end <= first.swa_chunk_first || cache.window_end == first.swa_first ||
           (cache.source.swa_chunk != nullptr && first.swa_chunk_base >= 0 &&
            first.swa_chunk_base <= static_cast<int64_t>(cache.chunk_rows) -
                                        (cache.window_end - first.swa_chunk_first));
}

bool valid_prefill_batch(SglangDeepSeekV41PrefillBatchV1 batch) noexcept {
    return batch.kv_rows > 0 && batch.kv_rows <= fused_sparse_prefill_shared_kv_limit() &&
           batch.top_k > 0 && batch.top_k <= max_index_topk && batch.global_rows >= 0 &&
           batch.global_rows <= batch.kv_rows && batch.window_first >= 0 &&
           batch.query != nullptr && batch.sink != nullptr && batch.spans != nullptr &&
           batch.selected != nullptr && batch.rotary != nullptr && batch.kv != nullptr &&
           batch.output.values != nullptr && batch.output.scales != nullptr &&
           batch.physical_pages > 0;
}
}

cudaError_t wide_sparse_prefill_initialize() {
    const auto status = cudaFuncSetAttribute(attention, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(sizeof(Tile)));
    if (status != cudaSuccess)
        return status;
    return cudaFuncSetAttribute(banked_attention, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(sizeof(Tile)));
}

cudaError_t wide_sparse_prefill(const void* query, const float* sink, const QuerySpan* spans,
                                const int32_t* selected, const float* rotary,
                                SparseAttentionOutput output, SparseAttentionPlan plan,
                                int32_t physical_pages, cudaStream_t stream) {
    if (plan.rows <= 0)
        return cudaSuccess;
    const Inputs input{
        static_cast<const __nv_bfloat16*>(query), sink, spans, selected, rotary, physical_pages,
    };
    attention<<<plan.rows, threads, sizeof(Tile), stream>>>(input, plan, output);
    return cudaGetLastError();
}

int32_t fused_sparse_prefill_shared_kv_limit() {
    return 1048576;
}

cudaError_t gather_sparse_prefill(SglangDeepSeekV41PrefillCacheV1 cache, void* kv,
                                  cudaStream_t stream) {
    if (kv == nullptr || !valid_prefill_cache(cache))
        return cudaErrorInvalidValue;
    const int window_rows = cache.window_end - cache.first.swa_first;
    if (window_rows > fused_sparse_prefill_shared_kv_limit() - cache.global_rows)
        return cudaErrorInvalidValue;
    const int rows = cache.global_rows + window_rows;
    if (rows == 0)
        return cudaErrorInvalidValue;
    cache.first.global_visible = cache.global_rows;
    constexpr int rows_per_block = threads / (channels / 8);
    gather_prefill<<<(rows + rows_per_block - 1) / rows_per_block, threads, 0, stream>>>(
        cache, static_cast<uint4*>(kv), rows);
    return cudaGetLastError();
}

cudaError_t fused_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch, cudaStream_t stream) {
    if (batch.rows <= 0 || batch.rows > fused_sparse_prefill_tile_limit ||
        !valid_prefill_batch(batch))
        return cudaErrorInvalidValue;
    const uint64_t extent[]{channels, static_cast<uint64_t>(batch.kv_rows)};
    const uint64_t stride[]{channels * sizeof(Bits)};
    const uint32_t tile[]{keys, 1};
    const uint32_t step[]{1, 1};
    CUtensorMap map{};
    const auto status = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, batch.kv, extent, stride, tile, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    const Inputs input{
        static_cast<const __nv_bfloat16*>(batch.query),
        batch.sink,
        batch.spans,
        batch.selected,
        batch.rotary,
        batch.physical_pages,
    };
    const SparseAttentionPlan plan{batch.source, batch.rows, batch.top_k, batch.scale};
    const GatherBank bank{nullptr, batch.global_rows, batch.window_first, batch.kv_rows};
    banked_attention<<<batch.rows, threads, sizeof(Tile), stream>>>(input, plan, batch.output, map,
                                                                    bank);
    return cudaGetLastError();
}

size_t fast_sparse_prefill_workspace(int32_t rows) {
    constexpr int32_t tile_limit = 1024;
    if (rows <= 0 || rows > tile_limit)
        return 0;
    constexpr auto row_bytes = (static_cast<size_t>(heads) * channels * sizeof(__nv_bfloat16)) +
                               sizeof(int64_t) + ((prefill_top_k + 1) * sizeof(int32_t)) +
                               prefill_scale_groups;
    return padded_prefill_rows(rows) * row_bytes;
}

cudaError_t fast_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch, void* workspace,
                                cudaStream_t stream) {
    if (fast_sparse_prefill_workspace(batch.rows) == 0 || !valid_prefill_batch(batch) ||
        batch.scale != fast_prefill_scale || batch.source.pages == nullptr ||
        batch.source.global == nullptr || batch.source.page_rows <= 0 || workspace == nullptr)
        return cudaErrorInvalidValue;
    const auto stride = static_cast<int32_t>(padded_prefill_rows(batch.rows));
    const auto scratch = fast_prefill_scratch(workspace, static_cast<size_t>(stride));
    constexpr uintptr_t direct_query_alignment = 32;
    const bool aligned = reinterpret_cast<uintptr_t>(batch.query) % direct_query_alignment == 0;
    if (aligned)
        prepare_prefill<true><<<batch.rows, threads, 0, stream>>>(batch, scratch);
    else
        prepare_prefill<false><<<batch.rows, threads, 0, stream>>>(batch, scratch);
    if (const auto status = cudaGetLastError(); status != cudaSuccess)
        return status;
    const auto layout = aligned ? MegaPrefillLayout::direct : MegaPrefillLayout::prepared;
    return launch_fast_prefill(batch, scratch, stride, stream, layout);
}

size_t compact_sparse_prefill_workspace(int32_t rows) {
    if (rows <= 0 || rows > compact_sparse_prefill_tile_limit)
        return 0;
    return fast_sparse_prefill_workspace(rows) +
           (static_cast<size_t>(compact_slots(rows, max_index_topk)) * sizeof(unsigned long long));
}

cudaError_t compact_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch,
                                   SglangDeepSeekV41PrefillCacheV1 cache, void* workspace,
                                   cudaStream_t stream) {
    if (batch.scale != fast_prefill_scale || batch.rows <= 0 ||
        batch.rows > compact_sparse_prefill_tile_limit || batch.top_k <= 0 ||
        batch.top_k > max_index_topk || batch.query == nullptr || batch.sink == nullptr ||
        batch.spans == nullptr || batch.selected == nullptr || batch.rotary == nullptr ||
        batch.kv == nullptr || batch.output.values == nullptr || batch.output.scales == nullptr ||
        workspace == nullptr || cache.physical_pages <= 0 || cache.page_table_rows <= 0 ||
        cache.source.page_rows <= 0 || cache.source.pages == nullptr ||
        cache.source.global == nullptr)
        return cudaErrorInvalidValue;
    const auto stride = static_cast<int32_t>(padded_prefill_rows(batch.rows));
    const auto scratch = fast_prefill_scratch(workspace, static_cast<size_t>(stride));
    const auto slots = compact_slots(batch.rows, batch.top_k);
    auto* addresses = reinterpret_cast<unsigned long long*>(
        static_cast<uint8_t*>(workspace) + fast_sparse_prefill_workspace(batch.rows));
    if (const auto status = cudaMemsetAsync(addresses, 0, slots * sizeof(*addresses), stream);
        status != cudaSuccess)
        return status;
    prepare_compact_prefill<<<batch.rows, threads, 0, stream>>>(batch, cache, scratch, addresses,
                                                                static_cast<unsigned>(slots - 1));
    if (const auto status = cudaGetLastError(); status != cudaSuccess)
        return status;
    const auto blocks = std::max(1, slots / 128);
    gather_compact_prefill<<<blocks, threads, 0, stream>>>(addresses, static_cast<uint4*>(batch.kv),
                                                           slots);
    if (const auto status = cudaGetLastError(); status != cudaSuccess)
        return status;
    batch.kv_rows = slots;
    return launch_fast_prefill(batch, scratch, stride, stream, MegaPrefillLayout::prepared);
}
}
