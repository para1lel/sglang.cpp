#pragma once

#include "sglang/ops/detail/retained_sparse/kernel.cuh"

namespace sglang::deepseek_v41::retained_sparse::core {

struct RetainedWork {

    using Base = Kernel;
    using SharedMemoryPlan = Base::SharedMemoryPlan;
    using tmem_cols = Base::tmem_cols;
    using barrier_ids = Base::barrier_ids;
    using OrigKVFormat = Base::OrigKVFormat;
    using ExtraKVFormat = Base::ExtraKVFormat;

    const Params* params;
    const TMAParams* tma_params;
    const AuxParams* aux_params;
    SharedMemoryPlan* smem;
    uint32_t warp_idx;
    uint32_t idx_in_warpgroup;
    uint32_t lane_idx;
    static constexpr auto B_TOPK = Base::B_TOPK;
    static constexpr auto CLUSTER_SIZE = Base::CLUSTER_SIZE;
    static constexpr auto COMPACT_PER_JOB_CODE = Base::COMPACT_PER_JOB_CODE;
    static constexpr auto D_QK = Base::D_QK;
    static constexpr auto D_ROPE = Base::D_ROPE;
    static constexpr auto D_VO = Base::D_VO;
    static constexpr auto FOLD_FACTOR = Base::FOLD_FACTOR;
    static constexpr auto GROUP_Q_LOADS = Base::GROUP_Q_LOADS;
    static constexpr auto HAS_FP4_KV = Base::HAS_FP4_KV;
    static constexpr auto H_Q = Base::H_Q;
    static constexpr auto H_Q_PER_CTA = Base::H_Q_PER_CTA;
    static constexpr auto IS_2CTA = Base::IS_2CTA;
    static constexpr auto IS_DECODE = Base::IS_DECODE;
    static constexpr auto NUM_INDICES_BUFS = Base::NUM_INDICES_BUFS;
    static constexpr auto NUM_KV_SLOTS = Base::NUM_KV_SLOTS;
    static constexpr auto NUM_MRGEMM_RAILS = Base::NUM_MRGEMM_RAILS;
    static constexpr auto NUM_P_BUFS = Base::NUM_P_BUFS;
    static constexpr auto NUM_RAW_BARS = Base::NUM_RAW_BARS;
    static constexpr auto NUM_WORKING_THREADS = Base::NUM_WORKING_THREADS;
    static constexpr auto O_QUANT_TILE_SIZE = Base::O_QUANT_TILE_SIZE;
    static constexpr auto RAW_KV_GROUP_BYTES = Base::RAW_KV_GROUP_BYTES;
    static constexpr auto WG0_REGS = Base::WG0_REGS;
    static constexpr auto WG1_REGS = Base::WG1_REGS;
    static constexpr auto WG2_REGS = Base::WG2_REGS;
    static constexpr auto WG3_REGS = Base::WG3_REGS;
    static constexpr auto WV_GROUP_SIZE = Base::WV_GROUP_SIZE;

    struct OuterloopArgs {
        bool is_valid;
        uint32_t s_q_idx;
        uint32_t job_idx_mod_2;
    };

    struct Rotary {
        float cos;
        float sin;
    };

    __device__ static OuterloopArgs get_first_job();
    __device__ OuterloopArgs get_next_job(const OuterloopArgs& cur_args) const;
    __device__ void initialize() const;
    __device__ Rotary load_query(const OuterloopArgs& cur_job, uint32_t rail) const;
    __device__ void pack_tile(const OuterloopArgs& cur_job, uint32_t mma_atom_idx,
                              uint32_t epilogue_tile_idx_in_atom, float* output, float output_scale,
                              float reduced, Rotary rotary) const;
    __device__ void store_output(const OuterloopArgs& cur_job, bool is_last_job,
                                 Rotary rotary) const;
    __device__ void query_and_output() const;
    __device__ void normalize_job(const OuterloopArgs& cur_job, uint32_t local_warp_idx,
                                  bf16* sS_base, RingBufferState& rs) const;
    __device__ void normalize() const;
    __device__ void mma() const;
    template <typename Qk, typename Sv, typename Ready>
    __device__ __forceinline__ void issue_tiles(RingBufferState& rs_qk, RingBufferState& rs_sv,
                                                Qk issue_qk, Sv issue_sv,
                                                Ready arrive_kv_slot_full) const;
    __device__ void schedule() const;
    __device__ void metadata() const;
    __device__ void gather() const;
    __device__ void dequantize() const;
};

}
