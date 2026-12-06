#include "sglang/ops/detail/retained_sparse/kernel.cuh"
#include <cutlass/arch/reg_reconfig.h>
#include <math_constants.h>
namespace cute {
namespace UMMA {
namespace {
template <class ValueType, class StorageType, int FOLD_DEGREE>
struct tmem_frg_elastic : tmem_frg_base {
    template <class TmemShape>
    __host__ __device__ constexpr static auto make(TmemShape const& tmem_shape) {
        constexpr int R = decltype(rank(tmem_shape))::value;
        constexpr int M_MMA = decltype(size<0, 0>(tmem_shape))::value;
        constexpr int N_MMA = decltype(size<0, 1>(tmem_shape))::value;
        using COL_ADDR = C<sizeof_bits<StorageType>::value / sizeof_bits<ValueType>::value>;
        Layout tmem_restride = Layout<Shape<_128, _16384>, Stride<TMEM::DP<ValueType>, COL_ADDR>>{};
        Layout tmem_atom =
            Layout<Shape<Int<M_MMA>, Shape<Int<N_MMA / FOLD_DEGREE>, Int<FOLD_DEGREE>>>,
                   Stride<_1, Stride<_128, Int<128 / FOLD_DEGREE>>>>{};
        constexpr int tile_stride = (128 / M_MMA) / FOLD_DEGREE;
        Layout tmem_logical = tiled_product(
            tmem_atom, make_layout(take<1, R>(tmem_shape),
                                   compact_col_major(take<1, R>(tmem_shape), Int<tile_stride>{})));
        return make_tensor(make_tmem_ptr<ValueType>(), composition(tmem_restride, tmem_logical));
    }
};
}
}
template <class ValueType, class StorageType, int FOLD_DEGREE>
struct MakeTensor<UMMA::tmem_frg_elastic<ValueType, StorageType, FOLD_DEGREE>> {
    template <class Shape> __host__ __device__ constexpr auto operator()(Shape const& s) {
        return UMMA::tmem_frg_elastic<ValueType, StorageType, FOLD_DEGREE>::make(shape(s));
    }
};
namespace {
template <bool TmemA, class a_type, class b_type, class c_type, int M, int N, UMMA::Major a_major,
          UMMA::Major b_major>
struct SM100_MMA_F16BF16_WS_NOELECT {
    using DRegisters = void;
    using ARegisters = uint64_t[1];
    using BRegisters = uint64_t[1];
    using CRegisters = uint32_t[1];
};
}
template <bool TmemA, class a_type, class b_type, class c_type, int M, int N, UMMA::Major a_major,
          UMMA::Major b_major>
struct MMA_Traits<
    SM100_MMA_F16BF16_WS_NOELECT<TmemA, a_type, b_type, c_type, M, N, a_major, b_major>> {
    using ValTypeD = c_type;
    using ValTypeA = a_type;
    using ValTypeB = b_type;
    using ValTypeC = c_type;
    using FrgTypeA = std::conditional_t<TmemA, UMMA::tmem_frg_elastic<a_type, a_type, 1>,
                                        UMMA::smem_desc<a_major>>;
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
        UMMA::make_instr_desc<a_type, b_type, c_type, M, N, a_major, b_major, UMMA::ScaleIn::One,
                              UMMA::ScaleIn::One>();
    template <class TD, class DLayout, class TA, class AL, class TB, class BL, class TC, class CL>
    friend __host__ __device__ __forceinline__ constexpr void
    mma_unpack(MMA_Traits const& traits, Tensor<TD, DLayout>& D, Tensor<TA, AL> const& A,
               Tensor<TB, BL> const& B, [[maybe_unused]] Tensor<TC, CL> const& C) {
        uint64_t desc_b = B[0];
        uint32_t tmem_c = raw_pointer_cast(D.data());
        uint64_t idesc = UMMA::make_runtime_instr_desc<>(traits.idesc_);
        if constexpr (TmemA) {
            uint32_t tmem_a = raw_pointer_cast(A.data());
            asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                         "tcgen05.mma.ws.cta_group::1.kind::f16 [%0], [%1], %2, %3, p, 0;\n\t}\n"
                         :
                         : "r"(tmem_c), "r"(tmem_a), "l"(desc_b),
                           "r"(static_cast<uint32_t>(idesc >> 32)),
                           "r"(static_cast<uint32_t>(traits.accumulate_)));
        } else {
            uint64_t desc_a = A[0];
            asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                         "tcgen05.mma.ws.cta_group::1.kind::f16 [%0], %1, %2, %3, p, 0;\n\t}\n"
                         :
                         : "r"(tmem_c), "l"(desc_a), "l"(desc_b),
                           "r"(static_cast<uint32_t>(idesc >> 32)),
                           "r"(static_cast<uint32_t>(traits.accumulate_)));
        }
    }
};
}
namespace sglang::deepseek_v41::retained_sparse::core {
using namespace cute;
namespace {
constexpr uint32_t kElems = Kernel::NUM_P_ELEMS_PER_THREAD;
constexpr float kMaxInit = -1e30F;
using ScoreAtom =
    SM100_MMA_F16BF16_WS_NOELECT<true, bf16, bf16, float, 64, 128, UMMA::Major::K, UMMA::Major::K>;
using ValueAtom = SM100_MMA_F16BF16_WS_NOELECT<false, bf16, bf16, float, 64, 256, UMMA::Major::K,
                                               UMMA::Major::MN>;
using TiledMMA_QK = decltype(make_tiled_mma(ScoreAtom{}));
using TiledMMA_SV = decltype(make_tiled_mma(ValueAtom{}));
template <bool PartitionA, typename TiledMMA, typename TensorA, typename TensorB,
          typename TensorFragC>
__device__ __forceinline__ void utcmma(TiledMMA& tiled_mma, TensorA a, TensorB sB,
                                       TensorFragC tC_frag, bool clear_accum) {
    tiled_mma.accumulate_ = clear_accum ? UMMA::ScaleOut::Zero : UMMA::ScaleOut::One;
    ThrMMA thr_mma = tiled_mma.get_slice(_0{});
    auto sB_frag = thr_mma.partition_fragment_B(sB);
    auto run = [&](auto&& a_frag) {
#pragma unroll
        for (int k = 0; k < size<2>(a_frag); ++k) {
            cute::gemm(tiled_mma, a_frag(_, _, k), sB_frag(_, _, k), tC_frag);
            tiled_mma.accumulate_ = UMMA::ScaleOut::One;
        }
    };
    if constexpr (PartitionA)
        run(thr_mma.partition_fragment_A(a));
    else
        run(a);
}
struct WarpLane {
    uint32_t warp;
    uint32_t lane;
};
__device__ __forceinline__ void retrieve_mask_and_reduce_p(uint32_t p_col, const uint8_t* k_valid,
                                                           WarpLane id,
                                                           float exchange[4][32 * kElems],
                                                           float p[kElems]) {
    const uint32_t local_warp = id.warp;
    const uint32_t lane = id.lane;
    float p_peer[kElems];
    if (local_warp < 2) {
        ku::tmem_ld_32dp32b32x(p_col, p);
        ku::tmem_ld_32dp32b32x(p_col + kElems, p_peer);
    } else {
        ku::tmem_ld_32dp32b32x(p_col, p_peer);
        ku::tmem_ld_32dp32b32x(p_col + kElems, p);
    }
    cutlass::arch::fence_view_async_tmem_load();
    ku::tcgen05_before_thread_sync();
    const uint32_t mask =
        *reinterpret_cast<const uint32_t*>(k_valid + (local_warp >= 2 ? kElems / 8 : 0));
#pragma unroll
    for (uint32_t i = 0; i < kElems; ++i)
        if (((mask >> i) & 1U) == 0U)
            p[i] = -CUDART_INF_F;
    const size_t lane_off = size_t{lane} * 4;
#pragma unroll
    for (size_t i = 0; i < kElems / 4; ++i)
        ku::st_shared(&exchange[local_warp ^ 2U][(i * 128) + lane_off],
                      *reinterpret_cast<const float4*>(p_peer + (i * 4)));
    NamedBarrier::arrive_and_wait(64, Kernel::barrier_ids::WG3_WARP02_SYNC + (local_warp & 1U));
#pragma unroll
    for (size_t i = 0; i < kElems / 4; ++i) {
        float2 t[2];
        *reinterpret_cast<float4*>(t) =
            *reinterpret_cast<const float4*>(&exchange[local_warp][(i * 128) + lane_off]);
        auto* cur = reinterpret_cast<float2*>(p + (i * 4));
        cur[0] = ku::float2_add(cur[0], t[0]);
        cur[1] = ku::float2_add(cur[1], t[1]);
    }
}
__device__ __forceinline__ void rescale_o(float scale_factor) {
    constexpr uint32_t kCols = Kernel::D_VO / Kernel::FOLD_FACTOR;
    const float2 sf{scale_factor, scale_factor};
    float2 o[16];
#pragma unroll
    for (uint32_t c = 0; c < kCols; c += 32) {
        ku::tmem_ld_32dp32b32x(Kernel::tmem_cols::O + c, o);
        cutlass::arch::fence_view_async_tmem_load();
        for (auto& v : o)
            v = ku::float2_mul(v, sf);
        ku::tmem_st_32dp32b32x(Kernel::tmem_cols::O + c, o);
        cutlass::arch::fence_view_async_tmem_store();
    }
}
__device__ __forceinline__ float get_s_from_p(nv_bfloat162 s[kElems / 2], const float p[kElems],
                                              float2 scale_and_max) {
    float2 cur_sum{0.0F, 0.0F};
    const float2 neg_max{-scale_and_max.y, -scale_and_max.y};
    const float2 scale{scale_and_max.x, scale_and_max.x};
#pragma unroll
    for (size_t i = 0; i < kElems / 2; ++i) {
        float2 d = ku::float2_fma({p[i * 2], p[(i * 2) + 1]}, scale, neg_max);
        d.x = exp2f(d.x);
        d.y = exp2f(d.y);
        cur_sum = ku::float2_add(cur_sum, d);
        s[i] = __float22bfloat162_rn(d);
    }
    return cur_sum.x + cur_sum.y;
}
}
__device__ void RetainedWork::normalize_job(const OuterloopArgs& cur_job, uint32_t local_warp_idx,
                                            bf16* sS_base, RingBufferState& rs) const {
    float mi = kMaxInit;
    float li = 0.0F;
    float real_mi = -CUDART_INF_F;
    const float score_mult = params->sm_scale_div_log2;
    smem->bar_tQ_empty.arrive();
#pragma unroll 1
    for (uint32_t block = 0; block < NUM_KV_BLOCKS; ++block) {
        auto [idx_buf, idx_phase] = rs.get(NUM_INDICES_BUFS);
        auto [p_buf, p_phase] = rs.get(NUM_P_BUFS);
        smem->bar_tP_full[p_buf].wait(static_cast<uint32_t>(p_phase));
        smem->bar_indices_full[idx_buf].wait(static_cast<uint32_t>(idx_phase));
        ku::tcgen05_after_thread_sync();
        float p[kElems];
        retrieve_mask_and_reduce_p(tmem_cols::get_p(p_buf), smem->is_k_valid[idx_buf],
                                   {local_warp_idx, lane_idx}, smem->p_exchange_buf, p);
        float cur_max = reduce_max32(p, false) * score_mult;
        smem->rowwise_max_buf[idx_in_warpgroup] = cur_max;
        NamedBarrier::arrive_and_wait(32 * FOLD_FACTOR,
                                      barrier_ids::WG3_WARP02_SYNC + (local_warp_idx & 1U));
        smem->bar_indices_empty[idx_buf].arrive();
#pragma unroll
        for (uint32_t g = 1; g < FOLD_FACTOR; ++g)
            cur_max = max(cur_max, smem->rowwise_max_buf[idx_in_warpgroup ^ (g * H_Q)]);
        real_mi = max(real_mi, cur_max);
        const bool scale_o = __any_sync(0xffffffff, static_cast<int>(cur_max - mi > 6.0F)) != 0;
        const float new_max = scale_o ? max(cur_max, mi) : mi;
        const float old_scale = scale_o ? exp2f(mi - new_max) : 1.0F;
        mi = new_max;
        nv_bfloat16 s[kElems];
        li = fmaf(li, old_scale,
                  get_s_from_p(reinterpret_cast<nv_bfloat162*>(s), p, {score_mult, new_max}));
        smem->bar_SO_empty.wait(static_cast<uint32_t>(rs.get(1).second) ^ 1U);
#pragma unroll
        for (size_t i = 0; i < kElems / 8; ++i)
            ku::st_shared(sS_base + (i * 8 * H_Q), *reinterpret_cast<__int128_t*>(s + (i * 8)));
        if (block > 0 && scale_o) {
            ku::tcgen05_after_thread_sync();
            rescale_o(old_scale);
            ku::tcgen05_before_thread_sync();
        }
        fence_view_async_shared();
        ku::tcgen05_before_thread_sync();
        smem->bar_SO_full.arrive();
        rs.update();
    }
    if (real_mi == -CUDART_INF_F) {
        li = 0.0F;
        mi = -CUDART_INF_F;
    }
    smem->bar_li_mi_empty.wait(cur_job.job_idx_mod_2 ^ 1);
    if (local_warp_idx < H_Q / 32)
        smem->rowwise_mi_buf[idx_in_warpgroup] = mi;
    smem->rowwise_li_buf[idx_in_warpgroup] = li;
    smem->bar_li_mi_full.arrive();
}
__device__ void RetainedWork::normalize() const {
    cutlass::arch::warpgroup_reg_alloc<WG3_REGS>();
    OuterloopArgs cur_job = get_first_job();
    const uint32_t local_warp_idx = warp_idx - 12;
    const uint32_t token_slice = local_warp_idx >= 2 ? 1U : 0U;
    bf16* sS_base = smem->s + (size_t{token_slice} * H_Q * (B_TOPK / FOLD_FACTOR)) +
                    (size_t{idx_in_warpgroup % H_Q} * 8);
    RingBufferState rs;
    while (cur_job.is_valid) {
        normalize_job(cur_job, local_warp_idx, sS_base, rs);
        cur_job = get_next_job(cur_job);
    }
}
namespace {
struct SvProgress {
    RingBufferState rs;
    uint32_t block = 0;
    uint32_t count = 0;
    uint32_t job_idx = 0;
    uint32_t job_phase = 0;
};
template <typename TiledMmaSv, typename TensorS, typename TensorO>
__device__ void run_sv_step(Kernel::SharedMemoryPlan* smem, TiledMmaSv& tiled_mma_sv,
                            const TensorS& sS, TensorO& tO, SvProgress& sv, uint32_t qk_job_phase) {
    const auto slot = sv.rs.get(Kernel::NUM_KV_SLOTS).first;
    Tensor sV = make_tensor(make_smem_ptr(smem->kv_slots[slot]), ValueLayout{});
    ku::tcgen05_after_thread_sync();
    utcmma<true>(tiled_mma_sv, sS, sV, tO, sv.block == 0);
    ku::umma_arrive_noelect(smem->bar_kv_slot_empty[slot]);
    ku::umma_arrive_noelect(smem->bar_SO_empty);
    if (sv.block == Kernel::NUM_KV_BLOCKS - 1)
        ku::umma_arrive_noelect(smem->bar_tO_full);
    sv.rs.update();
    ++sv.count;
    if (++sv.block == Kernel::NUM_KV_BLOCKS) {
        sv.block = 0;
        ++sv.job_idx;
        sv.job_phase = qk_job_phase;
    }
}
}
__device__ void RetainedWork::mma() const {
    auto tiled_mma_qk = TiledMMA_QK{};
    auto tiled_mma_sv = TiledMMA_SV{};
    Tensor tQ = TiledMMA_QK::make_fragment_A(
        partition_shape_A(tiled_mma_qk, Shape<Int<H_Q>, Int<D_QK / NUM_MRGEMM_RAILS>>{}));
    Tensor tP =
        partition_fragment_C(tiled_mma_qk, Shape<Int<H_Q>, Int<B_TOPK * NUM_MRGEMM_RAILS>>{});
    Tensor sS = make_tensor(make_smem_ptr(smem->s), QueryScoreLayout{});
    Tensor tO = partition_fragment_C(tiled_mma_sv, Shape<Int<H_Q>, Int<D_VO>>{});
    tQ.data().get() = tmem_cols::Q;
    tO.data().get() = tmem_cols::O;
    RingBufferState rs_qk;
    OuterloopArgs qk_job = get_first_job();
    SvProgress sv{};
    sv.job_phase = qk_job.job_idx_mod_2;
    uint32_t qk_block = 0;
    uint32_t num_qk = 0;
    uint32_t qk_job_idx = 0;
    bool qk_done = false;
    bool kv_arrived = false;
    while (!qk_done || sv.count < num_qk) {
        if (sv.count < num_qk &&
            smem->bar_SO_full.test_wait(static_cast<uint32_t>(sv.rs.get(1).second)) &&
            (sv.block > 0 || smem->bar_tO_empty.test_wait(sv.job_phase ^ 1U))) {
            run_sv_step(smem, tiled_mma_sv, sS, tO, sv, qk_job.job_idx_mod_2);
            continue;
        }
        if (qk_done || num_qk > sv.count + 1 || (qk_block == 0 && sv.job_idx != qk_job_idx))
            continue;
        auto [slot, kv_phase] = rs_qk.get(NUM_KV_SLOTS);
        if (!kv_arrived) {
            kv_arrived = true;
            smem->bar_kv_slot_full[slot].arrive();
        }
        if (!smem->bar_kv_slot_full[slot].test_wait(static_cast<uint32_t>(kv_phase)) ||
            (qk_block == 0 && !smem->bar_tQ_full.test_wait(qk_job.job_idx_mod_2)))
            continue;
        Tensor sK = make_tensor(make_smem_ptr(smem->kv_slots[slot]), KeyLayout{});
        const auto p_buf = rs_qk.get(NUM_P_BUFS).first;
        tP.data().get() = tmem_cols::get_p(p_buf);
        ku::tcgen05_after_thread_sync();
        utcmma<false>(tiled_mma_qk, tQ, sK, tP, true);
        ku::umma_arrive_noelect(smem->bar_tP_full[p_buf]);
        if (qk_block == NUM_KV_BLOCKS - 1)
            ku::umma_arrive_noelect(smem->bar_tQ_empty);
        rs_qk.update();
        kv_arrived = false;
        ++num_qk;
        if (++qk_block == NUM_KV_BLOCKS) {
            qk_block = 0;
            ++qk_job_idx;
            qk_job = get_next_job(qk_job);
            qk_done = !qk_job.is_valid;
        }
    }
}
}
