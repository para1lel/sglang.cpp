#include "sglang/ops/detail/retained_sparse/work.cuh"
#include "sglang/ops/detail/retained_sparse/layout.cuh"
#include <cutlass/arch/reg_reconfig.h>
#include <math_constants.h>

namespace cute {

namespace UMMA {
namespace {

template <class ValueType, class StorageType, int FOLD_DEGREE>
struct tmem_frg_elastic : tmem_frg_base {
    static_assert(sizeof_bits_v<ValueType> <= sizeof_bits_v<StorageType>,
                  "TMEM MMA allocations require StorageType big enough for ValueType.");

    template <class TmemShape>
    __host__ __device__ constexpr static auto make(TmemShape const& tmem_shape) {
        CUTE_STATIC_ASSERT_V(
            size(tmem_shape) * Int<int(sizeof_bits_v<StorageType>)>{} <=
                Int<TMEM::Sm100TmemCapacityRows * TMEM::Sm100TmemCapacityColumns * 32>{},
            "Requesting more TMEM than is available.");
        CUTE_STATIC_ASSERT_V(rank<0>(tmem_shape) == Int<2>{},
                             "Expected post-partitioned shape ((M_MMA,N_MMA),...).");
        constexpr int R = decltype(rank(tmem_shape))::value;
        constexpr int M_MMA = decltype(size<0, 0>(tmem_shape))::value;
        constexpr int N_MMA = decltype(size<0, 1>(tmem_shape))::value;

        using COL_ADDR = C<sizeof_bits<StorageType>::value / sizeof_bits<ValueType>::value>;
        Layout tmem_restride = Layout<Shape<_128, _16384>, Stride<TMEM::DP<ValueType>, COL_ADDR>>{};
        Layout tmem_atom =
            Layout<Shape<Int<M_MMA>, Shape<Int<N_MMA / FOLD_DEGREE>, Int<FOLD_DEGREE>>>,
                   Stride<_1, Stride<_128, Int<128 / FOLD_DEGREE>>>>{};
        constexpr int tile_stride = (128 / M_MMA) / FOLD_DEGREE;
        Layout tmem_logical_layout = tiled_product(
            tmem_atom, make_layout(take<1, R>(tmem_shape),
                                   compact_col_major(take<1, R>(tmem_shape), Int<tile_stride>{})));

        return make_tensor(make_tmem_ptr<ValueType>(),
                           composition(tmem_restride, tmem_logical_layout));
    }
};

}

}

template <class ValueType, class StorageType, int FOLD_DEGREE>
struct MakeTensor<UMMA::tmem_frg_elastic<ValueType, StorageType, FOLD_DEGREE>> {
    template <class Shape> __host__ __device__ constexpr auto operator()(Shape const& tmem_shape) {
        return UMMA::tmem_frg_elastic<ValueType, StorageType, FOLD_DEGREE>::make(shape(tmem_shape));
    }
};

template <class ValueType, int FOLD_DEGREE>
struct MakeTensor<UMMA::tmem_frg_elastic<ValueType, uint32_t, FOLD_DEGREE>> {
    template <class Shape> __host__ __device__ constexpr auto operator()(Shape const& tmem_shape) {
        return UMMA::tmem_frg_elastic<ValueType, uint32_t, FOLD_DEGREE>::make(shape(tmem_shape));
    }
};

namespace {

template <class a_type, class b_type, class c_type, int M, int N, UMMA::Major a_major,
          UMMA::Major b_major, int FOLD_DEGREE_A = 1, UMMA::ScaleIn a_neg = UMMA::ScaleIn::One,
          UMMA::ScaleIn b_neg = UMMA::ScaleIn::One>
struct SM100_MMA_F16BF16_WS_TS_NOELECT {
    static_assert(M == 32 || M == 64 || M == 128, "SM100_MMA_F16BF16_WS_TS_NOELECT M-mode size "
                                                  "should be 32, 64 or 128 for 1 CTA cluster MMA.");
    static_assert(N == 64 || N == 128 || N == 256,
                  "SM100_MMA_F16BF16_WS_TS_NOELECT N-mode size should be 64, 128 or 256");

    using DRegisters = void;
    using ARegisters = uint64_t[1];
    using BRegisters = uint64_t[1];
    using CRegisters = uint32_t[1];
};

}

template <class a_type, class b_type, class c_type, int M, int N, UMMA::Major a_major,
          UMMA::Major b_major, int FOLD_DEGREE_A, UMMA::ScaleIn a_neg, UMMA::ScaleIn b_neg>
struct MMA_Traits<SM100_MMA_F16BF16_WS_TS_NOELECT<a_type, b_type, c_type, M, N, a_major, b_major,
                                                  FOLD_DEGREE_A, a_neg, b_neg>> {
    using ValTypeD = c_type;
    using ValTypeA = a_type;
    using ValTypeB = b_type;
    using ValTypeC = c_type;
    static_assert(cute::sizeof_bits_v<a_type> == cute::sizeof_bits_v<b_type> &&
                      cute::sizeof_bits_v<b_type> == 16,
                  "SM100_MMA_F16BF16_WS_TS_NOELECT supports 16bit types");

    using FrgTypeA = UMMA::tmem_frg_elastic<a_type, a_type, FOLD_DEGREE_A>;
    using FrgTypeB = UMMA::smem_desc<b_major>;
    using FrgTypeC = UMMA::tmem_frg_elastic<c_type, uint32_t, 128 / M>;

    static constexpr int K = 256 / cute::sizeof_bits<ValTypeA>::value;

    using Shape_MNK = Shape<Int<M>, Int<N>, Int<K>>;
    using ThrID = Layout<_1>;
    using ALayout = Layout<Shape<_1, Shape<Int<M>, Int<K>>>, Stride<_0, Stride<_1, Int<M>>>>;
    using BLayout = Layout<Shape<_1, Shape<Int<N>, Int<K>>>, Stride<_0, Stride<_1, Int<N>>>>;
    using CLayout = Layout<Shape<_1, Shape<Int<M>, Int<N>>>, Stride<_0, Stride<_1, Int<M>>>>;

    UMMA::ScaleOut accumulate_ = UMMA::ScaleOut::One;

    UMMA::InstrDescriptor idesc_ =
        UMMA::make_instr_desc<a_type, b_type, c_type, M, N, a_major, b_major, a_neg, b_neg>();

    template <class TD, class DLayout, class TA, class ALayout, class TB, class BLayout, class TC,
              class CLayout>
    friend __host__ __device__ __forceinline__ constexpr void
    mma_unpack(MMA_Traits const& traits, Tensor<TD, DLayout>& D, Tensor<TA, ALayout> const& A,
               Tensor<TB, BLayout> const& B, Tensor<TC, CLayout> const& accumulator) {
        static_cast<void>(accumulator);
        static_assert(is_tmem<TD>::value, "Expected tmem in MMA_Atom::call");
        static_assert(is_tmem<TA>::value, "Expected tmem in MMA_Atom::call");
        static_assert(is_rmem<TB>::value, "Expected desc registers in MMA_Atom::call");
        static_assert(is_tmem<TC>::value, "Expected tmem in MMA_Atom::call");

        uint32_t tmem_a = raw_pointer_cast(A.data());
        uint64_t desc_b = B[0];
        uint32_t tmem_c = raw_pointer_cast(D.data());
        uint64_t idesc = UMMA::make_runtime_instr_desc<>(traits.idesc_);

        asm volatile("{\n\t"
                     ".reg .pred p;\n\t"
                     "setp.ne.b32 p, %4, 0;\n\t"
                     "tcgen05.mma.ws.cta_group::1.kind::f16 [%0], [%1], %2, %3, p, 0; \n\t"
                     "}\n"
                     :
                     : "r"(tmem_c), "r"(tmem_a), "l"(desc_b),
                       "r"(static_cast<uint32_t>(idesc >> 32)),
                       "r"(static_cast<uint32_t>(traits.accumulate_)));
    }
};

namespace {

template <class a_type, class b_type, class c_type, int M, int N, UMMA::Major a_major,
          UMMA::Major b_major, UMMA::ScaleIn a_neg = UMMA::ScaleIn::One,
          UMMA::ScaleIn b_neg = UMMA::ScaleIn::One>
struct SM100_MMA_F16BF16_WS_SS_NOELECT {
    static_assert(M == 32 || M == 64 || M == 128, "SM100_MMA_F16BF16_WS_SS_NOELECT M-mode size "
                                                  "should be 32, 64 or 128 for 1 CTA cluster MMA.");
    static_assert(N == 64 || N == 128 || N == 256,
                  "SM100_MMA_F16BF16_WS_SS_NOELECT N-mode size should be 64, 128 or 256");

    using DRegisters = void;
    using ARegisters = uint64_t[1];
    using BRegisters = uint64_t[1];
    using CRegisters = uint32_t[1];
};

}

template <class a_type, class b_type, class c_type, int M, int N, UMMA::Major a_major,
          UMMA::Major b_major, UMMA::ScaleIn a_neg, UMMA::ScaleIn b_neg>
struct MMA_Traits<
    SM100_MMA_F16BF16_WS_SS_NOELECT<a_type, b_type, c_type, M, N, a_major, b_major, a_neg, b_neg>> {
    using ValTypeD = c_type;
    using ValTypeA = a_type;
    using ValTypeB = b_type;
    using ValTypeC = c_type;

    static_assert(cute::sizeof_bits_v<a_type> == cute::sizeof_bits_v<b_type> &&
                      cute::sizeof_bits_v<b_type> == 16,
                  "SM100_MMA_F16BF16_WS_SS_NOELECT supports 16bit types");

    using FrgTypeA = UMMA::smem_desc<a_major>;
    using FrgTypeB = UMMA::smem_desc<b_major>;
    using FrgTypeC = UMMA::tmem_frg_elastic<c_type, uint32_t, 128 / M>;

    static constexpr int K = 256 / cute::sizeof_bits<ValTypeA>::value;

    using Shape_MNK = Shape<Int<M>, Int<N>, Int<K>>;
    using ThrID = Layout<_1>;
    using ALayout = Layout<Shape<_1, Shape<Int<M>, Int<K>>>, Stride<_0, Stride<_1, Int<M>>>>;
    using BLayout = Layout<Shape<_1, Shape<Int<N>, Int<K>>>, Stride<_0, Stride<_1, Int<N>>>>;
    using CLayout = Layout<Shape<_1, Shape<Int<M>, Int<N>>>, Stride<_0, Stride<_1, Int<M>>>>;

    UMMA::InstrDescriptor idesc_ =
        UMMA::make_instr_desc<a_type, b_type, c_type, M, N, a_major, b_major, a_neg, b_neg>();

    UMMA::ScaleOut accumulate_ = UMMA::ScaleOut::One;

    template <class TD, class DLayout, class TA, class ALayout, class TB, class BLayout, class TC,
              class CLayout>
    friend __host__ __device__ __forceinline__ constexpr void
    mma_unpack(MMA_Traits const& traits, Tensor<TD, DLayout>& D, Tensor<TA, ALayout> const& A,
               Tensor<TB, BLayout> const& B, Tensor<TC, CLayout> const& accumulator) {
        static_cast<void>(accumulator);
        static_assert(is_tmem<TD>::value, "Expected tmem in MMA_Atom::call");
        static_assert(is_rmem<TA>::value, "Expected desc registers in MMA_Atom::call");
        static_assert(is_rmem<TB>::value, "Expected desc registers in MMA_Atom::call");
        static_assert(is_tmem<TC>::value, "Expected tmem in MMA_Atom::call");

        uint64_t desc_a = A[0];
        uint64_t desc_b = B[0];
        uint32_t tmem_c = raw_pointer_cast(D.data());
        uint64_t idesc = UMMA::make_runtime_instr_desc<>(traits.idesc_);

        asm volatile("{\n\t"
                     ".reg .pred p;\n\t"
                     "setp.ne.b32 p, %4, 0;\n\t"
                     "tcgen05.mma.ws.cta_group::1.kind::f16 [%0], %1, %2, %3, p, 0; \n\t"
                     "}\n"
                     :
                     : "r"(tmem_c), "l"(desc_a), "l"(desc_b),
                       "r"(static_cast<uint32_t>(idesc >> 32)),
                       "r"(static_cast<uint32_t>(traits.accumulate_)));
    }
};

}

namespace sglang::deepseek_v41::retained_sparse::core {

using namespace cute;

template <typename TiledMMA, typename TensorA, typename TensorB, typename TensorFragC>
static __device__ __forceinline__ void utcmma_ss(TiledMMA& tiled_mma, TensorA sA, TensorB sB,
                                                 TensorFragC tC_frag, bool clear_accum) {
    using namespace cute;
    tiled_mma.accumulate_ = clear_accum ? UMMA::ScaleOut::Zero : UMMA::ScaleOut::One;
    ThrMMA thr_mma = tiled_mma.get_slice(_0{});
    auto sA_frag = thr_mma.partition_fragment_A(sA);
    auto sB_frag = thr_mma.partition_fragment_B(sB);
    static_assert(size<2>(sA_frag) == size<2>(sB_frag));
    static_assert(size<1>(sA_frag) == size<1>(tC_frag));
    static_assert(size<1>(sB_frag) == size<2>(tC_frag));
#pragma unroll
    for (int k = 0; k < size<2>(sA_frag); ++k) {
        cute::gemm(tiled_mma, sA_frag(_, _, k), sB_frag(_, _, k), tC_frag);
        tiled_mma.accumulate_ = UMMA::ScaleOut::One;
    }
}

template <typename TiledMMA, typename TensorA, typename TensorB, typename TensorFragC>
static __device__ __forceinline__ void utcmma_ts(TiledMMA& tiled_mma, TensorA tA_frag, TensorB sB,
                                                 TensorFragC tC_frag, bool clear_accum) {
    using namespace cute;
    tiled_mma.accumulate_ = clear_accum ? UMMA::ScaleOut::Zero : UMMA::ScaleOut::One;
    ThrMMA thr_mma = tiled_mma.get_slice(_0{});
    auto sB_frag = thr_mma.partition_fragment_B(sB);
    static_assert(size<2>(tA_frag) == size<2>(sB_frag));
#pragma unroll
    for (int k = 0; k < size<2>(tA_frag); ++k) {
        cute::gemm(tiled_mma, tA_frag(_, _, k), sB_frag(_, _, k), tC_frag);
        tiled_mma.accumulate_ = UMMA::ScaleOut::One;
    }
}

namespace {

struct WarpLane {
    uint32_t warp;
    uint32_t lane;
};

}

template <int H_Q, int NUM_ELEMS_PER_THREAD, int BARRIER_WARP02_SYNC_ID, int BARRIER_WARP13_SYNC_ID>
static __device__ __forceinline__ void
retrieve_mask_and_reduce_p(uint32_t p_tmem_col_start, const uint8_t* k_validness_base,
                           WarpLane thread, float p_exchange_buf[4][32 * NUM_ELEMS_PER_THREAD],
                           float p[NUM_ELEMS_PER_THREAD]) {
    const auto [local_warp_idx, lane_idx] = thread;
    using namespace cute;
    using cutlass::arch::NamedBarrier;
    static_assert(BARRIER_WARP13_SYNC_ID == BARRIER_WARP02_SYNC_ID + 1);
    static_assert(H_Q == 64);

    float p_peer[NUM_ELEMS_PER_THREAD];
    if (local_warp_idx < 2) {
        ku::tmem_ld_32dp32b32x(p_tmem_col_start, p);
        ku::tmem_ld_32dp32b32x(p_tmem_col_start + NUM_ELEMS_PER_THREAD, p_peer);
    } else {
        ku::tmem_ld_32dp32b32x(p_tmem_col_start, p_peer);
        ku::tmem_ld_32dp32b32x(p_tmem_col_start + NUM_ELEMS_PER_THREAD, p);
    }
    cutlass::arch::fence_view_async_tmem_load();
    ku::tcgen05_before_thread_sync();

    static_assert(NUM_ELEMS_PER_THREAD == 48 || NUM_ELEMS_PER_THREAD == 32);
    int k_validness_offset = local_warp_idx >= 2 ? NUM_ELEMS_PER_THREAD / 8 : 0;
    uint8_t is_k_valid_masks[NUM_ELEMS_PER_THREAD / 8];
    if constexpr (NUM_ELEMS_PER_THREAD == 32) {
        *reinterpret_cast<uint32_t*>(is_k_valid_masks) =
            *reinterpret_cast<const uint32_t*>(k_validness_base + k_validness_offset);
    } else if constexpr (NUM_ELEMS_PER_THREAD == 48) {
        *reinterpret_cast<uint16_t*>(is_k_valid_masks + 0) =
            *reinterpret_cast<const uint16_t*>(k_validness_base + k_validness_offset + 0);
        *reinterpret_cast<uint16_t*>(is_k_valid_masks + 2) =
            *reinterpret_cast<const uint16_t*>(k_validness_base + k_validness_offset + 2);
        *reinterpret_cast<uint16_t*>(is_k_valid_masks + 4) =
            *reinterpret_cast<const uint16_t*>(k_validness_base + k_validness_offset + 4);
    }
#pragma unroll
    for (int i = 0; i < NUM_ELEMS_PER_THREAD; i += 1) {
        if (((static_cast<uint32_t>(is_k_valid_masks[i / 8]) >> static_cast<uint32_t>(i % 8)) &
             1U) == 0)
            p[i] = -CUDART_INF_F;
    }

    {
        const size_t lane_offset = size_t{lane_idx} * 4;
#pragma unroll
        for (size_t i = 0; i < NUM_ELEMS_PER_THREAD / 4; ++i) {
            ku::st_shared(&p_exchange_buf[local_warp_idx ^ 2U][(i * 32 * 4) + lane_offset],
                          *reinterpret_cast<const float4*>(p_peer + (i * 4)));
        }
        NamedBarrier::arrive_and_wait(64, BARRIER_WARP02_SYNC_ID + (local_warp_idx & 1U));
#pragma unroll
        for (size_t i = 0; i < NUM_ELEMS_PER_THREAD / 4; ++i) {
            float2 t[2];
            *reinterpret_cast<float4*>(t) = *reinterpret_cast<const float4*>(
                &p_exchange_buf[local_warp_idx][(i * 32 * 4) + lane_offset]);
            auto* cur_p = reinterpret_cast<float2*>(p + (i * 4));
            cur_p[0] = ku::float2_add(cur_p[0], t[0]);
            cur_p[1] = ku::float2_add(cur_p[1], t[1]);
        }
    }
}

template <int NUM_COLS, int CHUNK_SIZE, int TMEM_COL_START>
static __device__ __forceinline__ void rescale_O(float scale_factor) {
    float2 scale_factor_float2 = {scale_factor, scale_factor};
    float2 o[CHUNK_SIZE / 2];
#pragma unroll
    for (int chunk_idx = 0; chunk_idx < NUM_COLS / CHUNK_SIZE; ++chunk_idx) {

        ku::tmem_ld_32dp32b32x(TMEM_COL_START + (chunk_idx * CHUNK_SIZE), o);
        cutlass::arch::fence_view_async_tmem_load();

        for (int i = 0; i < CHUNK_SIZE / 2; ++i) {
            o[i] = ku::float2_mul(o[i], scale_factor_float2);
        }

        ku::tmem_st_32dp32b32x(TMEM_COL_START + (chunk_idx * CHUNK_SIZE), o);
        cutlass::arch::fence_view_async_tmem_store();
    }
}

template <int NUM_ELEMS_PER_THREAD, bool DO_ABS = false>
static __device__ __forceinline__ float get_max(const float p[NUM_ELEMS_PER_THREAD]) {

    float local_max0 = -CUDART_INF_F;
    float local_max1 = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < NUM_ELEMS_PER_THREAD / 2; ++i) {
        float t = p[i];
        if constexpr (DO_ABS)
            t = fabsf(t);
        local_max0 = max(local_max0, t);
    }
#pragma unroll
    for (int i = 0; i < NUM_ELEMS_PER_THREAD - (NUM_ELEMS_PER_THREAD / 2); ++i) {
        float t = p[i + (NUM_ELEMS_PER_THREAD / 2)];
        if constexpr (DO_ABS)
            t = fabsf(t);
        local_max1 = max(local_max1, t);
    }
    return max(local_max0, local_max1);
}

template <int NUM_ELEMS_PER_THREAD>
static __device__ __forceinline__ float get_s_from_p(nv_bfloat162 s[NUM_ELEMS_PER_THREAD / 2],
                                                     const float p[NUM_ELEMS_PER_THREAD],
                                                     float2 scale_and_max) {
    auto cur_sum = float2{0.0F, 0.0F};
    auto neg_new_max_float2 = float2{-scale_and_max.y, -scale_and_max.y};
    auto scale_float2 = float2{scale_and_max.x, scale_and_max.x};
#pragma unroll
    for (size_t i = 0; i < NUM_ELEMS_PER_THREAD / 2; ++i) {
        float2 d =
            ku::float2_fma(float2{p[i * 2], p[(i * 2) + 1]}, scale_float2, neg_new_max_float2);
        d.x = exp2f(d.x);
        d.y = exp2f(d.y);
        cur_sum = ku::float2_add(cur_sum, d);
        s[i] = __float22bfloat162_rn(d);
    }
    return cur_sum.x + cur_sum.y;
}

constexpr uint32_t window_blocks = 2;
constexpr uint32_t compressed_keys = 512;
constexpr uint32_t num_kv_blocks = window_blocks + (compressed_keys / Kernel::B_TOPK);

using ScoreAtom =
    SM100_MMA_F16BF16_WS_TS_NOELECT<bf16, bf16, float, 64, 128, UMMA::Major::K, UMMA::Major::K>;
using ValueAtom =
    SM100_MMA_F16BF16_WS_SS_NOELECT<bf16, bf16, float, 64, 256, UMMA::Major::K, UMMA::Major::MN>;
using TiledMMA_QK = decltype(make_tiled_mma(ScoreAtom{}));
using TiledMMA_SV = decltype(make_tiled_mma(ValueAtom{}));

static __device__ __forceinline__ void arrive_barrier(transac_bar_t& bar) {
    bar.arrive();
}
static __device__ __forceinline__ void umma_barrier(transac_bar_t& bar) {
    ku::umma_arrive_noelect(bar);
}

static constexpr float MAX_INIT_VAL = -1e30;

template <typename Qk, typename Sv, typename Ready>
__device__ __forceinline__ void
RetainedWork::issue_tiles(RingBufferState& rs_qk, RingBufferState& rs_sv, Qk issue_qk, Sv issue_sv,
                          Ready arrive_kv_slot_full) const {
    OuterloopArgs qk_job = get_first_job();
    uint32_t qk_block_idx = 0;
    uint32_t sv_block_idx = 0;
    uint32_t num_qk_issued = 0;
    uint32_t num_sv_issued = 0;
    uint32_t qk_job_idx = 0;
    uint32_t sv_job_idx = 0;
    uint32_t sv_job_phase = qk_job.job_idx_mod_2;
    bool qk_all_done = false;
    bool kv_slot_full_arrived = false;
    while (!qk_all_done || num_sv_issued < num_qk_issued) {
        if (num_sv_issued < num_qk_issued && smem->bar_SO_full.test_wait(rs_sv.get(1).second) &&
            (sv_block_idx > 0 || smem->bar_tO_empty.test_wait(sv_job_phase ^ 1U))) {
            issue_sv(sv_block_idx);
            ++num_sv_issued;
            if (++sv_block_idx == num_kv_blocks) {

                sv_block_idx = 0;
                ++sv_job_idx;
                sv_job_phase = qk_job.job_idx_mod_2;
            }
            continue;
        }

        if (qk_all_done || num_qk_issued > num_sv_issued + 1 ||
            (qk_block_idx == 0 && sv_job_idx != qk_job_idx))
            continue;

        auto [kv_slot_idx, kv_bar_phase] = rs_qk.get(NUM_KV_SLOTS);
        if (!kv_slot_full_arrived) {
            kv_slot_full_arrived = true;
            arrive_kv_slot_full(kv_slot_idx);
        }
        if (!smem->bar_kv_slot_full[kv_slot_idx].test_wait(kv_bar_phase) ||
            (qk_block_idx == 0 && !smem->bar_tQ_full.test_wait(qk_job.job_idx_mod_2)))
            continue;

        issue_qk(qk_block_idx);
        kv_slot_full_arrived = false;
        ++num_qk_issued;
        if (++qk_block_idx == num_kv_blocks) {
            qk_block_idx = 0;
            ++qk_job_idx;
            qk_job = get_next_job(qk_job);
            qk_all_done = !qk_job.is_valid;
        }
    }
}

__device__ void RetainedWork::normalize_job(const OuterloopArgs& cur_job, uint32_t local_warp_idx,
                                            bf16* sS_base, RingBufferState& rs) const {
    static constexpr uint32_t NUM_ELEMS_PER_THREAD = B_TOPK * H_Q_PER_CTA / 128;
    float mi = MAX_INIT_VAL;
    float li = 0.0F;
    float real_mi = -CUDART_INF_F;

    const float score_multiplier = params->sm_scale_div_log2;

    smem->bar_tQ_empty.arrive();
#pragma unroll 1
    for (uint32_t kv_block_idx = 0; kv_block_idx < num_kv_blocks; ++kv_block_idx) {
        auto [indices_buf_idx, indices_bar_phase] = rs.get(NUM_INDICES_BUFS);
        auto [p_buf_idx, p_bar_phase] = rs.get(NUM_P_BUFS);
        smem->bar_tP_full[p_buf_idx].wait(static_cast<uint32_t>(p_bar_phase));
        smem->bar_indices_full[indices_buf_idx].wait(static_cast<uint32_t>(indices_bar_phase));
        ku::tcgen05_after_thread_sync();

        float p[NUM_ELEMS_PER_THREAD];
        retrieve_mask_and_reduce_p<H_Q_PER_CTA, NUM_ELEMS_PER_THREAD, barrier_ids::WG3_WARP02_SYNC,
                                   barrier_ids::WG3_WARP13_SYNC>(
            tmem_cols::get_p(p_buf_idx), smem->is_k_valid[indices_buf_idx],
            {local_warp_idx, lane_idx}, smem->p_exchange_buf, p);

        float cur_pi_max = get_max<NUM_ELEMS_PER_THREAD>(p);
        cur_pi_max *= score_multiplier;

        smem->rowwise_max_buf[idx_in_warpgroup] = cur_pi_max;
        NamedBarrier::arrive_and_wait(32 * FOLD_FACTOR,
                                      barrier_ids::WG3_WARP02_SYNC + (local_warp_idx & 1));
        smem->bar_indices_empty[indices_buf_idx].arrive();
#pragma unroll
        for (uint32_t g = 1; g < FOLD_FACTOR; ++g) {
            cur_pi_max =
                max(cur_pi_max, smem->rowwise_max_buf[idx_in_warpgroup ^ (g * H_Q_PER_CTA)]);
        }
        real_mi = max(real_mi, cur_pi_max);
        bool should_scale_o = __any_sync(0xffffffff, static_cast<int>(cur_pi_max - mi > 6.0F)) != 0;

        const float new_max = should_scale_o ? max(cur_pi_max, mi) : mi;
        const float scale_for_old = should_scale_o ? exp2f(mi - new_max) : 1.0F;
        mi = new_max;

        nv_bfloat16 s[NUM_ELEMS_PER_THREAD];
        float cur_sum = get_s_from_p<NUM_ELEMS_PER_THREAD>(reinterpret_cast<nv_bfloat162*>(s), p,
                                                           {score_multiplier, new_max});
        li = fmaf(li, scale_for_old, cur_sum);

        smem->bar_SO_empty.wait(static_cast<uint32_t>(rs.get(1).second) ^ 1U);
#pragma unroll
        for (size_t i = 0; i < NUM_ELEMS_PER_THREAD / 8; ++i) {
            ku::st_shared(sS_base + (i * 8 * H_Q_PER_CTA),
                          *reinterpret_cast<__int128_t*>(s + (i * 8)));
        }

        if (kv_block_idx > 0 && should_scale_o) {
            ku::tcgen05_after_thread_sync();
            rescale_O<D_VO / FOLD_FACTOR, 32, tmem_cols::O>(scale_for_old);
            ku::tcgen05_before_thread_sync();
        }

        fence_view_async_shared();
        ku::tcgen05_before_thread_sync();
        arrive_barrier(smem->bar_SO_full);
        rs.update();
    }

    if (real_mi == -CUDART_INF_F) {

        li = 0.0F;
        mi = -CUDART_INF_F;
    }

    smem->bar_li_mi_empty.wait(cur_job.job_idx_mod_2 ^ 1);
    static_assert(H_Q_PER_CTA % 32 == 0);
    if (local_warp_idx < H_Q_PER_CTA / 32) {

        smem->rowwise_mi_buf[idx_in_warpgroup] = mi;
    }
    smem->rowwise_li_buf[idx_in_warpgroup] = li;
    smem->bar_li_mi_full.arrive();
}

__device__ void RetainedWork::normalize() const {
    cutlass::arch::warpgroup_reg_alloc<WG3_REGS>();

    OuterloopArgs cur_job = get_first_job();
    uint32_t local_warp_idx = warp_idx - 12;

    static_assert(FOLD_FACTOR == 2);
    const uint32_t token_slice = local_warp_idx >= 2 ? 1U : 0U;
    bf16* sS_base = smem->s + (size_t{token_slice} * H_Q_PER_CTA * (B_TOPK / FOLD_FACTOR)) +
                    (size_t{idx_in_warpgroup % H_Q_PER_CTA} * 8);
    RingBufferState rs;
    while (cur_job.is_valid) {
        normalize_job(cur_job, local_warp_idx, sS_base, rs);
        cur_job = get_next_job(cur_job);
    }
}

__device__ void RetainedWork::mma() const {
    auto tiled_mma_qk = TiledMMA_QK{};
    auto tiled_mma_sv = TiledMMA_SV{};
    Tensor tQ = TiledMMA_QK::make_fragment_A(
        partition_shape_A(tiled_mma_qk, Shape<Int<H_Q_PER_CTA>, Int<D_QK / NUM_MRGEMM_RAILS>>{}));
    Tensor tP = partition_fragment_C(tiled_mma_qk,
                                     Shape<Int<H_Q_PER_CTA>, Int<B_TOPK * NUM_MRGEMM_RAILS>>{});
    Tensor sS = make_tensor(make_smem_ptr(smem->s), QueryScoreLayout{});
    Tensor tO = partition_fragment_C(tiled_mma_sv, Shape<Int<H_Q_PER_CTA>, Int<D_VO>>{});
    tQ.data().get() = tmem_cols::Q;
    tO.data().get() = tmem_cols::O;

    RingBufferState rs_qk;
    RingBufferState rs_sv;

    auto issue_qk = [&](uint32_t kv_block_idx) {
        auto kv_slot_idx = rs_qk.get(NUM_KV_SLOTS).first;
        Tensor sK = make_tensor(make_smem_ptr(smem->kv_slots[kv_slot_idx]), KeyLayout{});
        auto p_buf_idx = rs_qk.get(NUM_P_BUFS).first;
        tP.data().get() = tmem_cols::get_p(p_buf_idx);

        ku::tcgen05_after_thread_sync();
        utcmma_ts(tiled_mma_qk, tQ, sK, tP, true);
        umma_barrier(smem->bar_tP_full[p_buf_idx]);

        if (kv_block_idx == num_kv_blocks - 1) {
            umma_barrier(smem->bar_tQ_empty);
        }
        rs_qk.update();
    };

    auto arrive_kv_slot_full = [&](uint32_t kv_slot_idx) {
        {
            smem->bar_kv_slot_full[kv_slot_idx].arrive();
        }
    };

    auto issue_sv = [&](uint32_t kv_block_idx) {
        auto kv_slot_idx = rs_sv.get(NUM_KV_SLOTS).first;
        Tensor sV = make_tensor(make_smem_ptr(smem->kv_slots[kv_slot_idx]), ValueLayout{});
        ku::tcgen05_after_thread_sync();
        utcmma_ss(tiled_mma_sv, sS, sV, tO, kv_block_idx == 0);
        umma_barrier(smem->bar_kv_slot_empty[kv_slot_idx]);
        umma_barrier(smem->bar_SO_empty);
        if (kv_block_idx == num_kv_blocks - 1) {
            umma_barrier(smem->bar_tO_full);
        }
        rs_sv.update();
    };
    issue_tiles(rs_qk, rs_sv, issue_qk, issue_sv, arrive_kv_slot_full);
}

}
