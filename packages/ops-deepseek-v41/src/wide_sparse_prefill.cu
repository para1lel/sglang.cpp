#include "sglang/ops/deepseek_v41.h"

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math_constants.h>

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

struct alignas(128) Tile {
    Bits q[channels / keys][heads][keys];
    Bits k[channels / keys][keys][keys];
    Bits probability[heads][keys];
    uintptr_t records[keys];
    uint32_t rescale[4];
    uint32_t tmem;
    uint64_t barrier;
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

__device__ uintptr_t resolve_global(Inputs input, CacheView cache, QuerySpan span, int logical) {
    if (logical < 0 || logical >= span.global_visible)
        return 0;
    const int page = cache.pages[span.page_offset + (logical / cache.page_rows)];
    if (page < 0 || page >= input.physical_pages)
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

__global__ __launch_bounds__(threads, 1) void attention(Inputs input, SparseAttentionPlan plan,
                                                        SparseAttentionOutput output) {
    alignas(128) extern __shared__ unsigned char scratch[];
    auto& tile = *reinterpret_cast<Tile*>(scratch);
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
    }
    stage_q(tile, input.query + (static_cast<int64_t>(row) * heads * channels), trig);
    __syncthreads();
    const HeadSlice slice{tile.tmem + (warp << 21), warp, lane};
    const float gain = plan.scale * log2e;
    Mass mass{};
    for (int first = 0; first < max(count, 1); first += keys) {
        if (thread < keys) {
            const int slot = first + thread;
            auto record = uintptr_t{0};
            if (slot < top) {
                const int64_t index = (static_cast<int64_t>(row) * plan.top_k) + slot;
                record = resolve_global(input, plan.cache, span, input.selected[index]);
            } else {
                record = resolve_swa(plan.cache, span, slot - top);
            }
            tile.records[thread] = record;
        }
        __syncthreads();
        stage_kv(tile);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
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
}

cudaError_t wide_sparse_prefill_initialize() {
    return cudaFuncSetAttribute(attention, cudaFuncAttributeMaxDynamicSharedMemorySize,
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
}
