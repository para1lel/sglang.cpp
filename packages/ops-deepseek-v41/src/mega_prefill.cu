#include "sglang/ops/detail/mega_prefill.h"
#include "sglang/ops/detail/mega_prefill_intrinsics.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <math_constants.h>

namespace cute {

namespace UMMA {
namespace {

template <typename Value, int Fold> struct MegaPrefillTmem : tmem_frg_base {
    template <typename Shape>
    __host__ __device__ __forceinline__ static constexpr auto make(const Shape& shape) {
        constexpr int capacity = TMEM::Sm100TmemCapacityRows * TMEM::Sm100TmemCapacityColumns * 32;
        CUTE_STATIC_ASSERT_V(size(shape) * Int<sizeof_bits_v<Value>>{} <= Int<capacity>{});
        CUTE_STATIC_ASSERT_V(rank<0>(shape) == _2{});
        constexpr int rank = decltype(cute::rank(shape))::value;
        constexpr int m = decltype(size<0, 0>(shape))::value;
        constexpr int n = decltype(size<0, 1>(shape))::value;
        static_assert(m == 64);
        const auto physical = Layout<cute::Shape<_128, _16384>, Stride<TMEM::DP<Value>, _1>>{};
        using AtomShape = cute::Shape<Int<m>, cute::Shape<Int<n / Fold>, Int<Fold>>>;
        using AtomStride = Stride<_1, Stride<_128, Int<128 / Fold>>>;
        const auto atom = Layout<AtomShape, AtomStride>{};
        const auto rest = take<1, rank>(shape);
        const auto columns = make_layout(rest, compact_col_major(rest, Int<2 / Fold>{}));
        const auto logical = tiled_product(atom, columns);
        return make_tensor(make_tmem_ptr<Value>(), composition(physical, logical));
    }
};

}
}

template <typename Value, int Fold> struct MakeTensor<UMMA::MegaPrefillTmem<Value, Fold>> {
    template <typename Shape>
    __host__ __device__ __forceinline__ constexpr auto operator()(const Shape& shape) {
        return UMMA::MegaPrefillTmem<Value, Fold>::make(cute::shape(shape));
    }
};

namespace {

template <typename Address> struct MmaOperands {
    Address a;
    uint64_t b;
    uint32_t c;
    uint32_t scale;
    uint32_t descriptor;
};

struct MegaPrefillQkAtom {
    using DRegisters = void;
    using ARegisters = uint64_t[1];
    using BRegisters = uint64_t[1];
    using CRegisters = uint32_t[1];

    __host__ __device__ __forceinline__ static void fma(const MmaOperands<uint32_t>& operands) {
        asm volatile("{\n\t"
                     ".reg .pred p;\n\t"
                     "setp.ne.b32 p, %4, 0;\n\t"
                     "tcgen05.mma.ws.cta_group::1.kind::f16 [%0], [%1], %2, %3, p, 0;\n\t"
                     "}"
                     :
                     : "r"(operands.c), "r"(operands.a), "l"(operands.b), "r"(operands.descriptor),
                       "r"(operands.scale));
    }
};

struct MegaPrefillSvAtom {
    using DRegisters = void;
    using ARegisters = uint64_t[1];
    using BRegisters = uint64_t[1];
    using CRegisters = uint32_t[1];

    __host__ __device__ __forceinline__ static void fma(const MmaOperands<uint64_t>& operands) {
        asm volatile("{\n\t"
                     ".reg .pred p;\n\t"
                     "setp.ne.b32 p, %4, 0;\n\t"
                     "tcgen05.mma.ws.cta_group::1.kind::f16 [%0], %1, %2, %3, p, 0;\n\t"
                     "}"
                     :
                     : "r"(operands.c), "l"(operands.a), "l"(operands.b), "r"(operands.descriptor),
                       "r"(operands.scale));
    }
};

template <typename Atom, int N, UMMA::Major MajorB> struct MegaPrefillMmaTraits {
    using ValTypeD = float;
    using ValTypeA = cutlass::bfloat16_t;
    using ValTypeB = cutlass::bfloat16_t;
    using ValTypeC = float;
    using FrgTypeB = UMMA::smem_desc<MajorB>;
    using FrgTypeC = UMMA::MegaPrefillTmem<float, 2>;
    using Shape_MNK = Shape<_64, Int<N>, _16>;
    using ThrID = Layout<_1>;
    using ALayout = Layout<Shape<_1, Shape<_64, _16>>, Stride<_0, Stride<_1, _64>>>;
    using BLayout = Layout<Shape<_1, Shape<Int<N>, _16>>, Stride<_0, Stride<_1, Int<N>>>>;
    using CLayout = Layout<Shape<_1, Shape<_64, Int<N>>>, Stride<_0, Stride<_1, _64>>>;

    UMMA::ScaleOut accumulate_ = UMMA::ScaleOut::One;
    UMMA::InstrDescriptor idesc_ =
        UMMA::make_instr_desc<ValTypeA, ValTypeB, ValTypeC, 64, N, UMMA::Major::K, MajorB>();

    template <typename TD, typename DL, typename TA, typename AL, typename TB, typename BL,
              typename TC, typename CL>
    friend __host__ __device__ __forceinline__ constexpr void
    mma_unpack(const MMA_Traits<Atom>& traits, Tensor<TD, DL>& destination, const Tensor<TA, AL>& a,
               const Tensor<TB, BL>& b, const Tensor<TC, CL>& accumulator) {
        static_assert(is_tmem<TD>::value && is_tmem<TC>::value && is_rmem<TB>::value);
        const auto c = raw_pointer_cast(destination.data());
        const auto scale = static_cast<uint32_t>(traits.accumulate_);
        const auto descriptor =
            static_cast<uint32_t>(UMMA::make_runtime_instr_desc<>(traits.idesc_) >> 32);
        static_cast<void>(accumulator);
        if constexpr (is_same_v<Atom, MegaPrefillQkAtom>) {
            static_assert(is_tmem<TA>::value);
            Atom::fma({raw_pointer_cast(a.data()), b[0], c, scale, descriptor});
        } else {
            static_assert(is_rmem<TA>::value);
            Atom::fma({a[0], b[0], c, scale, descriptor});
        }
    }
};

}

template <>
struct MMA_Traits<MegaPrefillQkAtom>
    : MegaPrefillMmaTraits<MegaPrefillQkAtom, 128, UMMA::Major::K> {
    using FrgTypeA = UMMA::MegaPrefillTmem<cutlass::bfloat16_t, 1>;
};

template <>
struct MMA_Traits<MegaPrefillSvAtom>
    : MegaPrefillMmaTraits<MegaPrefillSvAtom, 256, UMMA::Major::MN> {
    using FrgTypeA = UMMA::smem_desc<UMMA::Major::K>;
};

}

namespace ku {
namespace {

template <typename TiledMma, typename TensorA, typename TensorB, typename TensorC>
__device__ __forceinline__ void utcmma_ss(TiledMma& tiled, TensorA a, TensorB b, TensorC c,
                                          bool clear_accumulator) {
    using namespace cute;
    tiled.accumulate_ = clear_accumulator ? UMMA::ScaleOut::Zero : UMMA::ScaleOut::One;
    auto thread = tiled.get_slice(_0{});
    auto a_fragment = thread.partition_fragment_A(a);
    auto b_fragment = thread.partition_fragment_B(b);
    static_assert(size<2>(a_fragment) == size<2>(b_fragment));
    static_assert(size<1>(a_fragment) == size<1>(c));
    static_assert(size<1>(b_fragment) == size<2>(c));
#pragma unroll
    for (int k = 0; k < size<2>(a_fragment); ++k) {
        cute::gemm(tiled, a_fragment(_, _, k), b_fragment(_, _, k), c);
        tiled.accumulate_ = UMMA::ScaleOut::One;
    }
}

template <typename TiledMma, typename TensorA, typename TensorB, typename TensorC>
__device__ __forceinline__ void utcmma_ts(TiledMma& tiled, TensorA a, TensorB b, TensorC c,
                                          bool clear_accumulator) {
    using namespace cute;
    tiled.accumulate_ = clear_accumulator ? UMMA::ScaleOut::Zero : UMMA::ScaleOut::One;
    auto b_fragment = tiled.get_slice(_0{}).partition_fragment_B(b);
    static_assert(size<2>(a) == size<2>(b_fragment));
#pragma unroll
    for (int k = 0; k < size<2>(a); ++k) {
        cute::gemm(tiled, a(_, _, k), b_fragment(_, _, k), c);
        tiled.accumulate_ = UMMA::ScaleOut::One;
    }
}

template <int MN, int K, int Swizzle> constexpr auto make_umma_canonical_k_major_layout() {
    using namespace cute;
    using Bf16 = cutlass::bfloat16_t;
    static_assert((MN == 64 && K == 64 && Swizzle == 0) ||
                  (MN == 128 && K == 256 && Swizzle == 128));
    using Atom = conditional_t<Swizzle == 0, UMMA::Layout_K_INTER_Atom<Bf16>,
                               UMMA::Layout_K_SW128_Atom<Bf16>>;
    auto layout = tile_to_shape(Atom{}, Shape<Int<MN>, Int<K>>{}, Step<_1, _2>{});
    return coalesce(layout, Shape<_1, _1>{});
}

template <int MN, int K, int Swizzle> constexpr auto make_umma_canonical_mn_major_layout() {
    using namespace cute;
    using Atom = UMMA::Layout_MN_SW128_Atom<cutlass::bfloat16_t>;
    static_assert(MN == 512 && K == 64 && Swizzle == 128);
    auto layout = tile_to_shape(Atom{}, Shape<Int<MN>, Int<K>>{}, Step<_2, _1>{});
    return coalesce(layout, Shape<_1, _1>{});
}

}
}

namespace sglang::deepseek_v41 {
namespace {

using namespace cute;
using cutlass::arch::ClusterTransactionBarrier;
using cutlass::arch::fence_barrier_init;
using cutlass::arch::fence_view_async_shared;
using cutlass::arch::NamedBarrier;
using Bf16 = cutlass::bfloat16_t;

constexpr uint32_t heads = 64;
constexpr uint32_t depth = 512;
constexpr uint32_t block_keys = 64;
constexpr uint32_t kv_slots = 3;
constexpr uint32_t index_slots = 4;
constexpr uint32_t score_slots = 2;
constexpr uint32_t score_columns = 64;
constexpr uint32_t tile_size = 32;
constexpr uint32_t rope_size = 64;
constexpr uint32_t group_heads = 8;
constexpr uint32_t scale_words = group_heads * depth / (tile_size * uint32_t{sizeof(uint32_t)});
constexpr uint32_t query_column = 256;
constexpr uint32_t score_column = 384;
constexpr uint32_t working_threads = 294;
constexpr uint32_t output_sync = 0;
constexpr uint32_t paired_score_sync = 2;
constexpr float attention_scale_log2 = 0.04419417382415922F * 1.44269504F;
constexpr float initial_maximum = -1e30F;
constexpr float quantization_floor = 1e-4F;

using QkMma = decltype(make_tiled_mma(MegaPrefillQkAtom{}));
using SvMma = decltype(make_tiled_mma(MegaPrefillSvAtom{}));

struct Params {
    const Bf16* query;
    const int32_t* indices;
    const int32_t* lengths;
    const float* sink;
    const int64_t* positions;
    const float* rotary;
    uint8_t* output;
    uint32_t* scales;
    float* maximum;
    float* lse;
    uint32_t kv_rows;
    uint32_t top_k;
    uint32_t scale_stride;
};

struct Shared {
    alignas(1024) Bf16 kv[kv_slots][block_keys * depth];
    alignas(1024) Bf16 probability[heads * block_keys];
    alignas(1024) float scores[4][32 * block_keys / 2];
    alignas(1024) uint32_t valid[index_slots][2];
    alignas(16) float row_maximum[128];
    float row_offset[heads];
    float row_sum[128];
    ClusterTransactionBarrier kv_full[kv_slots];
    ClusterTransactionBarrier kv_empty[kv_slots];
    ClusterTransactionBarrier indices_full[index_slots];
    ClusterTransactionBarrier indices_empty[index_slots];
    ClusterTransactionBarrier query_empty;
    ClusterTransactionBarrier query_full;
    ClusterTransactionBarrier output_empty;
    ClusterTransactionBarrier output_full;
    ClusterTransactionBarrier score_full[score_slots];
    ClusterTransactionBarrier probability_full;
    ClusterTransactionBarrier probability_empty;
    ClusterTransactionBarrier scheduler_full;
    ClusterTransactionBarrier scheduler_empty;
    ClusterTransactionBarrier statistics_full;
    ClusterTransactionBarrier statistics_empty;
    ku::CLCResponseObj scheduler_response;
    array_aligned<uint32_t, 1> tensor_memory;
};

static_assert(sizeof(Shared) <= size_t{227} * 1024);

struct Job {
    bool valid;
    uint32_t row;
    uint32_t phase;
    uint32_t length;
    uint32_t blocks;
};

struct Slot {
    uint32_t index;
    uint32_t phase;
};

struct Rotary {
    float cosine;
    float sine;
};

struct OutputTile {
    uint32_t atom;
    uint32_t tile;
    uint32_t warp;
    uint32_t thread;
};

template <uint32_t Count> __device__ __forceinline__ Slot slot(uint32_t block) {
    return {block % Count, (block / Count) & 1U};
}

__device__ __forceinline__ void setup(Shared& shared, const CUtensorMap& map, uint32_t warp) {
    if (warp == 0 && elect_one_sync() != 0) {
        prefetch_tma_descriptor(reinterpret_cast<const TmaDescriptor*>(&map));
    } else if (warp == 1 && elect_one_sync() != 0) {
#pragma unroll
        for (uint32_t i = 0; i < kv_slots; ++i) {
            shared.kv_full[i].init(1);
            shared.kv_empty[i].init(1);
        }
#pragma unroll
        for (uint32_t i = 0; i < index_slots; ++i) {
            shared.indices_full[i].init(32);
            shared.indices_empty[i].init(128);
        }
#pragma unroll
        for (auto& barrier : shared.score_full) {
            barrier.init(1);
        }
        shared.scheduler_full.init(1);
        shared.scheduler_empty.init(working_threads);
        shared.query_full.init(128);
        shared.query_empty.init(129);
        shared.output_full.init(1);
        shared.output_empty.init(128);
        shared.probability_full.init(128);
        shared.probability_empty.init(1);
        shared.statistics_full.init(128);
        shared.statistics_empty.init(128);
        fence_barrier_init();
    } else if (warp == 3) {
        TMEM::Allocator1Sm allocator;
        allocator.allocate(512, shared.tensor_memory.data());
        allocator.release_allocation_lock();
        if (shared.tensor_memory[0] != 0) {
            asm("trap;");
        }
    }
    __syncthreads();
}

__device__ __forceinline__ Job make_job(const Params& params, uint32_t row, uint32_t phase) {
    uint32_t length = params.lengths != nullptr ? __ldg(params.lengths + row) : params.top_k;
    return {true, row, phase, length, max((length + block_keys - 1) / block_keys, 1U)};
}

__device__ __forceinline__ Job next_job(const Params& params, Shared& shared, const Job& job) {
    shared.scheduler_full.wait(job.phase);
    auto next = ku::get_clc_query_response(shared.scheduler_response);
    shared.scheduler_empty.arrive();
    return next.is_valid != 0 ? make_job(params, next.x, job.phase ^ 1U) : Job{};
}

__device__ __forceinline__ void schedule_jobs(Shared& shared) {
    uint32_t phase = 0;
    for (;;) {
        shared.scheduler_empty.wait(phase ^ 1);
        ku::issue_clc_query_multicast_cluster_all(shared.scheduler_full, shared.scheduler_response);
        shared.scheduler_full.arrive_and_expect_tx(sizeof(shared.scheduler_response));
        shared.scheduler_full.wait(phase);
        auto next = ku::get_clc_query_response(shared.scheduler_response);
        shared.scheduler_empty.arrive();
        if (next.is_valid == 0) {
            break;
        }
        phase ^= 1U;
    }
}

__device__ __forceinline__ float2 rotate(float2 x, float cosine, float sine) {
    return ku::float2_fma({x.x, x.x}, {cosine, sine}, {-x.y * sine, x.y * cosine});
}

template <bool Direct>
__device__ __forceinline__ void load_query(const Params& params, Shared& shared, const Job& job,
                                           uint32_t thread, Rotary& rotary) {
    constexpr uint32_t tile_elements = 64;
    constexpr uint32_t vector_elements = 16;
    alignas(32) Bf16 query[depth / 2];
    const uint32_t lane = thread % 32;
    const uint32_t rail = thread / 64;
    const int64_t position = __ldg(params.positions + job.row);
    const float* trig = params.rotary + (position * rope_size);
    rotary.cosine = __ldg(trig + lane);
    rotary.sine = __ldg(trig + (rope_size / 2) + lane);
    const uint64_t token_offset = static_cast<uint64_t>(job.row) * heads * depth;
    const Bf16* token = params.query + token_offset;
    const uint32_t head = thread % heads;
    uint32_t load_dependency = 0;
    const uint32_t runtime_zero = job.length >> 31;
#pragma unroll
    for (uint32_t local = 3; local != UINT32_MAX; --local) {
        const uint32_t tile = (local * 2) + rail;
        Bf16* cached_tile = query + (static_cast<size_t>(local) * tile_elements);
#pragma unroll
        for (uint32_t i = 0; i < tile_elements / vector_elements; ++i) {
            uint32_t column = (tile * tile_elements) + (i * vector_elements);
            const uint32_t query_offset =
                Direct ? (head * depth) + column : (head * vector_elements) + (column * heads);
            const uint32_t global_offset = query_offset + load_dependency;
            const Bf16* source = token + global_offset;
            auto block = ku::ld_global_256(source);
            auto* target = cached_tile + (static_cast<size_t>(i) * vector_elements);
            *reinterpret_cast<ku::Words256*>(target) = block;
        }
        uint32_t words = 0;
#pragma unroll
        for (uint32_t i = 0; i < tile_elements / vector_elements; ++i) {
            uint32_t last_element = ((i + 1) * vector_elements) - 2;
            const auto* last = cached_tile + last_element;
            words ^= *reinterpret_cast<const uint32_t*>(last);
        }
        load_dependency = words & runtime_zero;
        if (local == 3 && tile == (depth / tile_elements) - 1) {
#pragma unroll
            for (uint32_t j = 0; j < tile_elements; j += 2) {
                auto& pair = *reinterpret_cast<__nv_bfloat162*>(cached_tile + j);
                const int source_lane = static_cast<int>(j / 2);
                float cosine = __shfl_sync(0xFFFFFFFF, rotary.cosine, source_lane);
                float sine = __shfl_sync(0xFFFFFFFF, rotary.sine, source_lane);
                pair = __float22bfloat162_rn(rotate(__bfloat1622float2(pair), cosine, sine));
            }
        }
    }
    shared.query_empty.wait(job.phase ^ 1U);
    ku::tcgen05_after_thread_sync();
    ku::tmem_st_32dp32b64x(query_column, query);
    ku::tmem_st_32dp32b64x(query_column + 64, query + 128);
    cutlass::arch::fence_view_async_tmem_store();
    ku::tcgen05_before_thread_sync();
    shared.query_full.arrive();
}

template <int Count, bool Abs = false>
__device__ __forceinline__ float tile_max(const float* values) {
    float a = -CUDART_INF_F;
    float b = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < Count / 2; ++i) {
        a = max(a, Abs ? fabsf(values[i]) : values[i]);
    }
#pragma unroll
    for (int i = Count / 2; i < Count; ++i) {
        b = max(b, Abs ? fabsf(values[i]) : values[i]);
    }
    return max(a, b);
}

template <bool Direct>
__device__ __forceinline__ void cast_output_tile(const Params& params, const Job& job,
                                                 const OutputTile& tile, const Rotary& rotary,
                                                 float scale, float (&values)[tile_size]) {
    if (tile.atom == 1 && tile.tile >= 2 && tile.warp >= 2) {
#pragma unroll
        for (uint32_t j = 0; j < tile_size; j += 2) {
            auto& pair = *reinterpret_cast<float2*>(values + j);
            int lane = static_cast<int>((j / 2) + (tile.tile == 3 ? tile_size / 2 : 0));
            float cosine = __shfl_sync(0xFFFFFFFF, rotary.cosine, lane);
            float sine = __shfl_sync(0xFFFFFFFF, rotary.sine, lane);
            pair = rotate(pair, cosine, sine);
        }
    }
    float absolute_maximum = max(quantization_floor, tile_max<tile_size, true>(values) * scale);
    float quant_scale = absolute_maximum / 448.0F;
    int exponent = static_cast<int>((__float_as_uint(quant_scale) - 1U) >> 23) - 126;
    float multiplier = scale * __uint_as_float(static_cast<uint32_t>(127 - exponent) << 23);
    ku::Words256 packed{};
    auto* pairs = reinterpret_cast<__nv_fp8x2_storage_t*>(&packed);
#pragma unroll
    for (uint32_t j = 0; j < tile_size / 2; ++j) {
        float2 value = *reinterpret_cast<float2*>(values + (size_t{j} * 2));
        value = ku::float2_mul(value, {multiplier, multiplier});
        pairs[j] = __nv_cvt_float2_to_fp8x2(value, __NV_SATFINITE, __NV_E4M3);
    }
    uint32_t head = tile.thread % heads;
    uint32_t group = head / group_heads;
    uint32_t group_head = head % group_heads;
    uint32_t dimension = (tile.atom * 256) + ((tile.warp / 2) * 128) + (tile.tile * tile_size);
    uint32_t scale_block = group_head + ((dimension / tile_size) * group_heads);
    size_t scale_offset = (size_t{group} * scale_words) + (scale_block / 4);
    constexpr uint32_t row_scale_words = heads * depth / tile_size / sizeof(uint32_t);
    const auto row_scale_offset = job.row * row_scale_words;
    auto* scales = Direct ? params.scales + row_scale_offset + scale_offset
                          : params.scales + job.row + (scale_offset * params.scale_stride);
    auto* byte = reinterpret_cast<uint8_t*>(scales);
    byte[scale_block % 4] = static_cast<uint8_t>(exponent + 127);
    uint64_t row_offset = static_cast<uint64_t>(job.row) * heads * depth;
    uint32_t output_offset =
        (group * group_heads * depth) + (group_head * tile_size) + (dimension * group_heads);
    ku::st_global_256(params.output + (row_offset + output_offset), packed);
}

__device__ __forceinline__ float output_scale(const Params& params, Shared& shared, const Job& job,
                                              uint32_t thread) {
    shared.statistics_full.wait(job.phase);
    float offset = shared.row_offset[thread % heads];
    float sum = shared.row_sum[thread] + shared.row_sum[thread ^ 64];
    shared.statistics_empty.arrive();
    if (params.lse != nullptr && thread < heads) {
        float lse = fmaf(offset, CUDART_LN2_F, logf(sum));
        params.lse[(job.row * heads) + thread] = lse == -CUDART_INF_F ? CUDART_INF_F : lse;
    }
    float sink = params.sink != nullptr ? __ldg(params.sink + (thread % heads)) * CUDART_L2E_F
                                        : -CUDART_INF_F;
    return sum == 0.0F ? 0.0F : __fdividef(1.0F, sum + exp2f(sink - offset));
}

template <bool Direct>
__device__ __forceinline__ void store_output(const Params& params, Shared& shared, const Job& job,
                                             uint32_t warp, uint32_t thread, const Rotary& rotary,
                                             bool last) {
    constexpr uint32_t tiles_per_atom = 4;
    constexpr uint32_t tiles = 8;
    constexpr uint32_t load_ahead = 6;
    float scale = output_scale(params, shared, job, thread);
    shared.output_full.wait(job.phase);
    ku::tcgen05_after_thread_sync();
    alignas(16) float values[tiles][tile_size];
    auto issue = [&](uint32_t tile) { ku::tmem_ld_32dp32b32x(tile * tile_size, values[tile]); };
    cute::for_each(cute::make_int_sequence<load_ahead>{}, [&](auto tile) { issue(tile); });
    cute::for_each(cute::make_int_sequence<tiles>{}, [&](auto current) {
        constexpr uint32_t t = decltype(current)::value;
        cutlass::arch::fence_view_async_tmem_load();
        if constexpr (t + load_ahead < tiles) {
            issue(t + load_ahead);
        }
        if constexpr (t + load_ahead == tiles) {
            ku::tcgen05_before_thread_sync();
            if (!last) {
                shared.output_empty.arrive();
            }
        }
        cast_output_tile<Direct>(params, job,
                                 {t / tiles_per_atom, t % tiles_per_atom, warp, thread}, rotary,
                                 scale, values[t]);
    });
}

template <bool Direct>
__device__ __forceinline__ void query_and_output(const Params& params, Shared& shared,
                                                 uint32_t warp, uint32_t thread) {
    cutlass::arch::warpgroup_reg_alloc<256>();
    Rotary rotary{};
    Job job = make_job(params, blockIdx.x, 0);
    load_query<Direct>(params, shared, job, thread, rotary);
    while (job.valid) {
        Job next = next_job(params, shared, job);
        Rotary conjugate = {rotary.cosine, -rotary.sine};
        if (next.valid) {
            load_query<Direct>(params, shared, next, thread, rotary);
        }
        store_output<Direct>(params, shared, job, warp, thread, conjugate, !next.valid);
        job = next;
    }
    NamedBarrier::arrive_and_wait(128, output_sync);
    if (warp == 0) {
        TMEM::Allocator1Sm().free(0, 512);
    }
}

__device__ __forceinline__ void reduce_scores(Shared& shared, Slot score, Slot indices,
                                              uint32_t thread, float* values) {
    constexpr uint32_t count = block_keys / 2;
    const uint32_t warp = thread / 32;
    const uint32_t lane = thread % 32;
    alignas(16) float peer[count];
    uint32_t column = score_column + (score.index * score_columns);
    if (warp < 2) {
        ku::tmem_ld_32dp32b32x(column, values);
        ku::tmem_ld_32dp32b32x(column + count, peer);
    } else {
        ku::tmem_ld_32dp32b32x(column, peer);
        ku::tmem_ld_32dp32b32x(column + count, values);
    }
    cutlass::arch::fence_view_async_tmem_load();
    ku::tcgen05_before_thread_sync();
    uint32_t mask = shared.valid[indices.index][warp / 2];
#pragma unroll
    for (uint32_t i = 0; i < count; ++i) {
        if (((mask >> i) & 1U) == 0) {
            values[i] = -CUDART_INF_F;
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < count / 4; ++i) {
        size_t destination = (size_t{i} * 128) + (size_t{lane} * 4);
        ku::st_shared(shared.scores[warp ^ 2] + destination,
                      *reinterpret_cast<float4*>(peer + (size_t{i} * 4)));
    }
    NamedBarrier::arrive_and_wait(64, paired_score_sync + (warp & 1));
#pragma unroll
    for (uint32_t i = 0; i < count / 4; ++i) {
        size_t source = (size_t{i} * 128) + (size_t{lane} * 4);
        alignas(16) float2 remote[2];
        *reinterpret_cast<float4*>(remote) =
            *reinterpret_cast<float4*>(shared.scores[warp] + source);
        auto* local = reinterpret_cast<float2*>(values + (size_t{i} * 4));
        local[0] = ku::float2_add(local[0], remote[0]);
        local[1] = ku::float2_add(local[1], remote[1]);
    }
}

__device__ __forceinline__ float probabilities(__nv_bfloat162* output, const float* values,
                                               float maximum) {
    constexpr uint32_t count = block_keys / 2;
    const float2 score_scale = {attention_scale_log2, attention_scale_log2};
    const float2 offset = {-maximum, -maximum};
    float2 sum = {0.0F, 0.0F};
#pragma unroll
    for (uint32_t i = 0; i < count / 2; ++i) {
        const size_t pair = size_t{i} * 2;
        const float2 input = {values[pair], values[pair + 1]};
        float2 value = ku::float2_fma(input, score_scale, offset);
        value.x = exp2f(value.x);
        value.y = exp2f(value.y);
        sum = ku::float2_add(sum, value);
        output[i] = __float22bfloat162_rn(value);
    }
    return sum.x + sum.y;
}

__device__ __forceinline__ void store_probabilities(Bf16* destination, __nv_bfloat162* output) {
    constexpr uint32_t count = block_keys / 2;
#pragma unroll
    for (uint32_t i = 0; i < count / 8; ++i) {
        auto packed = *reinterpret_cast<__int128_t*>(output + (size_t{i} * 4));
        ku::st_shared(destination + (size_t{i} * 8 * heads), packed);
    }
}

__device__ __forceinline__ void rescale_output(float scale) {
    float2 factor = {scale, scale};
    alignas(16) float2 output[tile_size / 2];
#pragma unroll
    for (uint32_t column = 0; column < depth / 2; column += tile_size) {
        ku::tmem_ld_32dp32b32x(column, output);
        cutlass::arch::fence_view_async_tmem_load();
#pragma unroll
        for (auto& value : output) {
            value = ku::float2_mul(value, factor);
        }
        ku::tmem_st_32dp32b32x(column, output);
        cutlass::arch::fence_view_async_tmem_store();
    }
}

__device__ __forceinline__ void online_softmax(const Params& params, Shared& shared, uint32_t warp,
                                               uint32_t thread) {
    cutlass::arch::warpgroup_reg_alloc<128>();
    constexpr uint32_t count = block_keys / 2;
    const uint32_t probability_offset = ((warp / 2) * heads * count) + ((thread % heads) * 8);
    Job job = make_job(params, blockIdx.x, 0);
    uint32_t block = 0;
    while (job.valid) {
        float offset = initial_maximum;
        float sum = 0.0F;
        float actual_max = -CUDART_INF_F;
        shared.query_empty.arrive();
#pragma unroll 1
        for (uint32_t k = 0; k < job.blocks; ++k, ++block) {
            Slot indices = slot<index_slots>(block);
            Slot scores = slot<score_slots>(block);
            shared.score_full[scores.index].wait(scores.phase);
            shared.indices_full[indices.index].wait(indices.phase);
            ku::tcgen05_after_thread_sync();
            alignas(16) float values[count];
            reduce_scores(shared, scores, indices, thread, values);
            float maximum = tile_max<count>(values) * attention_scale_log2;
            shared.row_maximum[thread] = maximum;
            NamedBarrier::arrive_and_wait(64, paired_score_sync + (warp & 1));
            shared.indices_empty[indices.index].arrive();
            maximum = max(maximum, shared.row_maximum[thread ^ heads]);
            actual_max = max(actual_max, maximum);
            int exceeds_threshold = static_cast<int>(maximum - offset > 6.0F);
            bool rescale = __any_sync(0xFFFFFFFF, exceeds_threshold) != 0;
            float next_offset = rescale ? max(maximum, offset) : offset;
            float factor = rescale ? exp2f(offset - next_offset) : 1.0F;
            offset = next_offset;
            alignas(16) __nv_bfloat162 probabilities_for_block[count / 2];
            float block_sum = probabilities(probabilities_for_block, values, offset);
            sum = fmaf(sum, factor, block_sum);
            shared.probability_empty.wait(slot<1>(block).phase ^ 1);
            store_probabilities(shared.probability + probability_offset, probabilities_for_block);
            if (k != 0 && rescale) {
                ku::tcgen05_after_thread_sync();
                rescale_output(factor);
                ku::tcgen05_before_thread_sync();
            }
            fence_view_async_shared();
            ku::tcgen05_before_thread_sync();
            shared.probability_full.arrive();
        }
        if (actual_max == -CUDART_INF_F) {
            sum = 0.0F;
            offset = -CUDART_INF_F;
        }
        shared.statistics_empty.wait(job.phase ^ 1U);
        if (thread < heads) {
            if (params.maximum != nullptr) {
                params.maximum[(job.row * heads) + thread] = actual_max * CUDART_LN2_F;
            }
            shared.row_offset[thread] = offset;
        }
        shared.row_sum[thread] = sum;
        shared.statistics_full.arrive();
        job = next_job(params, shared, job);
    }
}

__device__ __forceinline__ void matrix_products(const Params& params, Shared& shared) {
    QkMma qk;
    SvMma sv;
    Tensor q =
        decltype(qk.get_slice(_0{}))::make_fragment_A(partition_shape_A(qk, Shape<_64, _256>{}));
    Tensor p = partition_fragment_C(qk, Shape<_64, _128>{});
    Tensor s = make_tensor(make_smem_ptr(shared.probability),
                           ku::make_umma_canonical_k_major_layout<64, 64, 0>());
    Tensor o = partition_fragment_C(sv, Shape<_64, _512>{});
    q.data().get() = query_column;
    o.data().get() = 0;
    uint32_t qk_block = 0;
    uint32_t sv_block = 0;
    auto issue_qk = [&](const Job& job, uint32_t k) {
        if (k == 0) {
            shared.query_full.wait(job.phase);
        }
        Slot kv = slot<kv_slots>(qk_block);
        constexpr uint32_t kv_bytes = block_keys * depth * uint32_t{sizeof(Bf16)};
        shared.kv_full[kv.index].arrive_and_expect_tx(kv_bytes);
        shared.kv_full[kv.index].wait(kv.phase);
        Tensor keys = make_tensor(make_smem_ptr(shared.kv[kv.index]),
                                  ku::make_umma_canonical_k_major_layout<128, 256, 128>());
        uint32_t index = qk_block % score_slots;
        p.data().get() = score_column + (index * score_columns);
        ku::tcgen05_after_thread_sync();
        ku::utcmma_ts(qk, q, keys, p, true);
        ku::umma_arrive_noelect(shared.score_full[index]);
        if (k + 1 == job.blocks) {
            ku::umma_arrive_noelect(shared.query_empty);
        }
        ++qk_block;
    };
    auto issue_sv = [&](const Job& job, uint32_t k) {
        if (k == 0) {
            shared.output_empty.wait(job.phase ^ 1U);
        }
        shared.probability_full.wait(slot<1>(sv_block).phase);
        uint32_t index = sv_block % kv_slots;
        Tensor values = make_tensor(make_smem_ptr(shared.kv[index]),
                                    ku::make_umma_canonical_mn_major_layout<512, 64, 128>());
        ku::tcgen05_after_thread_sync();
        ku::utcmma_ss(sv, s, values, o, k == 0);
        ku::umma_arrive_noelect(shared.kv_empty[index]);
        ku::umma_arrive_noelect(shared.probability_empty);
        if (k + 1 == job.blocks) {
            ku::umma_arrive_noelect(shared.output_full);
        }
        ++sv_block;
    };
    Job job = make_job(params, blockIdx.x, 0);
    issue_qk(job, 0);
    while (job.valid) {
#pragma unroll 1
        for (uint32_t k = 1; k < job.blocks; ++k) {
            issue_qk(job, k);
            issue_sv(job, k - 1);
        }
        Job next = next_job(params, shared, job);
        if (next.valid) {
            issue_qk(next, 0);
        }
        issue_sv(job, job.blocks - 1);
        job = next;
    }
}

template <bool CheckLength>
__device__ __forceinline__ void write_index_masks(const Params& params, Shared& shared,
                                                  const Job& job, uint32_t lane,
                                                  uint32_t& block_start) {
#pragma unroll 1
    for (uint32_t block = 0; block < job.blocks; ++block, ++block_start) {
        Slot indices = slot<index_slots>(block_start);
        shared.indices_empty[indices.index].wait(indices.phase ^ 1);
#pragma unroll
        for (uint32_t i = 0; i < block_keys / 32; ++i) {
            uint32_t position = (block * block_keys) + (i * 32) + lane;
            const auto* row = params.indices + (static_cast<uint64_t>(job.row) * params.top_k);
            int32_t key = !CheckLength || position < job.length ? __ldg(row + position) : -1;
            uint32_t mask = __ballot_sync(0xFFFFFFFF, static_cast<uint32_t>(key) < params.kv_rows);
            if (lane == 0) {
                shared.valid[indices.index][i] = mask;
            }
        }
        shared.indices_full[indices.index].arrive();
    }
}

__device__ __forceinline__ void index_masks(const Params& params, Shared& shared, uint32_t lane) {
    Job job = make_job(params, blockIdx.x, 0);
    uint32_t block = 0;
    while (job.valid) {
        if (job.length != 0 && job.length % block_keys == 0) {
            write_index_masks<false>(params, shared, job, lane, block);
        } else {
            write_index_masks<true>(params, shared, job, lane, block);
        }
        job = next_job(params, shared, job);
    }
}

__device__ __forceinline__ void gather_keys(const Params& params, Shared& shared,
                                            const CUtensorMap& map, uint32_t warp) {
    constexpr uint32_t rows_per_warp = block_keys / 4;
    Job job = make_job(params, blockIdx.x, 0);
    uint32_t block = 0;
    while (job.valid) {
        for (uint32_t k = 0; k < job.blocks; ++k, ++block) {
            int4 indices[rows_per_warp / 4];
            const int32_t* row = params.indices + (static_cast<uint64_t>(job.row) * params.top_k);
#pragma unroll
            for (uint32_t i = 0; i < rows_per_warp / 4; ++i) {
                uint32_t position = (k * block_keys) + (i * 16) + (warp * 4);
                indices[i] = position < job.length
                                 ? __ldg(reinterpret_cast<const int4*>(row + position))
                                 : int4{-1, -1, -1, -1};
            }
            Slot kv = slot<kv_slots>(block);
            shared.kv_empty[kv.index].wait(kv.phase ^ 1);
#pragma unroll
            for (uint32_t i = 0; i < rows_per_warp / 4; ++i) {
                uint32_t local_row = (i * 16) + (warp * 4);
#pragma unroll
                for (uint32_t tile = 0; tile < depth / 64; ++tile) {
                    uint32_t offset = ((tile * block_keys) + local_row) * 64;
                    auto* destination = shared.kv[kv.index] + offset;
                    int column = static_cast<int>(tile * 64);
                    ku::tma_gather4(&map, shared.kv_full[kv.index], destination, column, indices[i],
                                    static_cast<int64_t>(TMA::CacheHintSm90::EVICT_LAST));
                }
            }
        }
        job = next_job(params, shared, job);
    }
}

template <bool Direct>
__global__ __launch_bounds__(512, 1) void mega_prefill(__grid_constant__ const Params params,
                                                       __grid_constant__ const CUtensorMap map) {
    extern __shared__ char memory[];
    auto& shared = *reinterpret_cast<Shared*>(memory);
    uint32_t warp = cutlass::canonical_warp_idx_sync();
    uint32_t warpgroup = __shfl_sync(0xFFFFFFFF, threadIdx.x / 128, 0);
    uint32_t thread = threadIdx.x % 128;
    setup(shared, map, warp);
    if (warpgroup == 0) {
        query_and_output<Direct>(params, shared, warp, thread);
    } else if (warpgroup == 3) {
        online_softmax(params, shared, warp - 12, thread);
    } else if (warpgroup == 2) {
        cutlass::arch::warpgroup_reg_dealloc<72>();
        if (warp == 8 && elect_one_sync() != 0) {
            matrix_products(params, shared);
        } else if (warp == 9 && elect_one_sync() != 0) {
            schedule_jobs(shared);
        } else if (warp == 10) {
            index_masks(params, shared, thread % 32);
        }
    } else {
        cutlass::arch::warpgroup_reg_dealloc<56>();
        if (elect_one_sync() != 0) {
            gather_keys(params, shared, map, warp - 4);
        }
    }
}

cudaError_t encode_key_map(const MegaPrefill& launch, CUtensorMap& map) {
    const uint64_t size[] = {depth, static_cast<uint64_t>(launch.kv_rows)};
    const uint64_t stride[] = {depth * sizeof(Bf16)};
    const uint32_t tile[] = {64, 1};
    const uint32_t step[] = {1, 1};
    const auto address = reinterpret_cast<CUdeviceptr>(launch.kv);
    CUresult result = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(address), size, stride,
        tile, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return result == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

}

cudaError_t launch_mega_prefill(const MegaPrefill& launch) noexcept {
    if (launch.rows <= 0 || launch.kv_rows <= 0 || launch.top_k <= 0 || launch.top_k % 8 != 0 ||
        launch.scale_stride < launch.rows || launch.scale_stride % 4 != 0) {
        return cudaErrorInvalidValue;
    }
    CUtensorMap map{};
    auto status = encode_key_map(launch, map);
    if (status != cudaSuccess) {
        return status;
    }
    const auto kernel =
        launch.layout == MegaPrefillLayout::direct ? mega_prefill<true> : mega_prefill<false>;
    status =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Shared));
    if (status != cudaSuccess) {
        return status;
    }
    const Params params{
        static_cast<const Bf16*>(launch.query),
        launch.indices,
        launch.lengths,
        launch.sink,
        launch.positions,
        launch.rotary,
        launch.output,
        launch.scales,
        launch.maximum,
        launch.lse,
        static_cast<uint32_t>(launch.kv_rows),
        static_cast<uint32_t>(launch.top_k),
        static_cast<uint32_t>(launch.scale_stride),
    };
    cudaLaunchAttribute cluster{};
    cluster.id = cudaLaunchAttributeClusterDimension;
    cluster.val.clusterDim = {1, 1, 1};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(launch.rows);
    config.blockDim = dim3(512);
    config.dynamicSmemBytes = sizeof(Shared);
    config.stream = launch.stream;
    config.attrs = &cluster;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, params, map);
}

}
