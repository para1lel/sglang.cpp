#include "sglang/ops/detail/retained_sparse/kernel.cuh"
#include <cutlass/arch/reg_reconfig.h>
namespace sglang::deepseek_v41::retained_sparse::core {
using namespace cute;
namespace {
__device__ __forceinline__ ku::nvbf16x2 fp8x2_to_bf16x2_scaled(ku::nve4m3x2 data,
                                                               __nv_fp8_e8m0 scale) {
    uint32_t out = 0;
    uint32_t s = 0;
    const uint16_t sp = static_cast<uint16_t>(*reinterpret_cast<uint8_t*>(&scale)) * 0x0101;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(*reinterpret_cast<uint16_t*>(&data)));
    asm("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(s) : "h"(sp));
    return __hmul2(*reinterpret_cast<ku::nvbf16x2*>(&out), *reinterpret_cast<ku::nvbf16x2*>(&s));
}
__device__ __forceinline__ void fp4x8_to_bf16x2x4(uint32_t packed, ku::nvbf16x2* out) {
    uint32_t o[4] = {};
    asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\ncvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\ncvt.rn.bf16x2.e2m1x2 %3, b3;\n}\n"
        : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3])
        : "r"(packed));
#pragma unroll
    for (int i = 0; i < 4; ++i)
        out[i] = *reinterpret_cast<ku::nvbf16x2*>(&o[i]);
}
__device__ __forceinline__ void fp8x4_to_bf16x2x2(uint32_t packed, ku::nvbf16x2* out) {
    uint32_t o0 = 0;
    uint32_t o1 = 0;
    asm("{\n.reg .b16 h0, h1;\nmov.b32 {h0, h1}, %2;\n"
        "cvt.rn.bf16x2.e4m3x2 %0, h0;\ncvt.rn.bf16x2.e4m3x2 %1, h1;\n}\n"
        : "=r"(o0), "=r"(o1)
        : "r"(packed));
    out[0] = *reinterpret_cast<ku::nvbf16x2*>(&o0);
    out[1] = *reinterpret_cast<ku::nvbf16x2*>(&o1);
}
struct CacheSlot {
    uint32_t kv;
    uint32_t indices;
};
struct DequantRows {
    using K = Kernel;
    using OrigFormat = K::OrigKVFormat;
    using ExtraFormat = K::ExtraKVFormat;
    static constexpr uint32_t kRowsPerWave = 8;
    static constexpr uint32_t kTokensPerThread = K::B_TOPK / (4 * kRowsPerWave);
    static constexpr uint32_t kRowsPerWarp = kTokensPerThread * kRowsPerWave;
    static constexpr uint32_t kMaxChunks =
        std::max(OrigFormat::NUM_QUANT_CHUNKS_PER_LANE, ExtraFormat::NUM_QUANT_CHUNKS_PER_LANE);
    static constexpr uint32_t kAtomColStride = K::B_TOPK * 128;
    static constexpr uint32_t kTokenStride = kRowsPerWave * 128;
    K::SharedMemoryPlan* smem;
    uint32_t local_warp;
    uint32_t row_in_wave;
    uint32_t idx_in_row;
    uint32_t chunk_rot;
    uint32_t sts_offsets[8];
    __device__ __forceinline__ DequantRows(K::SharedMemoryPlan* shared, uint32_t thread)
        : smem(shared), local_warp(thread / 32), row_in_wave(thread % kRowsPerWave),
          idx_in_row((thread % 32) / kRowsPerWave), chunk_rot(((thread % kRowsPerWave) / 4) * 4) {
        Tensor sKV = make_tensor(make_smem_ptr(smem->kv_slots[0]), DecodeLayout{});
        const uint32_t row = row_idx(0);
        const uint32_t swiz = row % 8;
        const uint32_t start =
            static_cast<uint32_t>((&sKV(row, 0) - smem->kv_slots[0]) * sizeof(bf16)) - (swiz * 16);
#pragma unroll
        for (uint32_t p = 0; p < 8; ++p)
            sts_offsets[p] = start + (((p % 8) ^ swiz) * 16) + ((p / 8) * kAtomColStride);
    }
    __device__ __forceinline__ uint32_t row_idx(uint32_t token) const {
        return (local_warp * kRowsPerWarp) + (token * kRowsPerWave) + row_in_wave;
    }
    template <typename F> __device__ __forceinline__ uint32_t chunk_base(uint32_t half) const {
        if constexpr (F::NUM_QUANT_CHUNKS_PER_LANE <= 4)
            return (idx_in_row * F::NUM_QUANT_CHUNKS_PER_LANE + chunk_rot) %
                   F::NUM_QUANT_CHUNKS_PER_ROW;
        else
            return idx_in_row * F::NUM_QUANT_CHUNKS_PER_LANE + ((half * 4) ^ chunk_rot);
    }
    template <typename F>
    __device__ __forceinline__ uint32_t quant_sts_offset(uint32_t g, uint32_t j) const {
        constexpr uint32_t kChunksPerAtom = 128 / (F::CHUNK_ELEMS * 2);
        constexpr uint32_t kStsPerChunk = F::CHUNK_ELEMS * 2 / 16;
        const uint32_t col = (chunk_base<F>(g / 4) / kChunksPerAtom) + ((g % 4) / kChunksPerAtom);
        return sts_offsets[((g % kChunksPerAtom) * kStsPerChunk) + j] + (col * kAtomColStride);
    }
    template <typename F>
    __device__ __forceinline__ void load_scales(const uint8_t* slot, uint32_t token,
                                                uint32_t (&scales)[2]) const {
        const size_t row = row_idx(token);
        const auto* src = slot + ((row / 4) * K::RAW_KV_GROUP_BYTES) +
                          ((row % 4) * F::RAW_TOKEN_SMEM_STRIDE) + F::SCALE_OFFSET;
        if constexpr (F::IS_FP4) {
            *reinterpret_cast<uint64_t*>(scales) =
                *reinterpret_cast<const uint64_t*>(src + (chunk_base<F>(0) * 2));
        } else {
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(src + (idx_in_row * 4));
            scales[0] = chunk_rot != 0 ? __byte_perm(packed, packed, 0x1032) : packed;
        }
    }
    template <typename F>
    __device__ __forceinline__ void store_token(uint8_t* base, const uint32_t* scales,
                                                const uint32_t (&input)[kMaxChunks][4]) const {
        constexpr uint32_t kStores = F::CHUNK_ELEMS * 2 / 16;
        constexpr uint32_t kChunksPerTile = F::QUANT_TILE_SIZE / F::CHUNK_ELEMS;
        ku::nvbf16x2 fp4_scales[2];
#pragma unroll
        for (uint32_t c = 0; c < F::NUM_QUANT_CHUNKS_PER_LANE; ++c) {
            if constexpr (F::IS_FP4)
                if (c % 2 == 0)
                    fp8x4_to_bf16x2x2(scales[c / 2], fp4_scales);
#pragma unroll
            for (uint32_t j = 0; j < kStores; ++j) {
                alignas(16) ku::nvbf16x2 quad[4];
                if constexpr (F::IS_FP4) {
                    fp4x8_to_bf16x2x4(input[c][j], quad);
                    const auto pair = fp4_scales[c % 2];
                    const auto sc = (j * 4) < (F::QUANT_TILE_SIZE / 2) ? __low2bfloat162(pair)
                                                                       : __high2bfloat162(pair);
#pragma unroll
                    for (auto& w : quad)
                        w = __hmul2(w, sc);
                } else {
                    const auto sc =
                        reinterpret_cast<const __nv_fp8_e8m0*>(scales)[c / kChunksPerTile];
                    const auto* vec = reinterpret_cast<const ku::nve4m3x2*>(input[c]);
#pragma unroll
                    for (uint32_t k = 0; k < 4; ++k)
                        quad[k] = fp8x2_to_bf16x2_scaled(vec[(j * 4) + k], sc);
                }
                *reinterpret_cast<uint4*>(base + quant_sts_offset<F>(c, j)) =
                    *reinterpret_cast<const uint4*>(quad);
            }
        }
    }
    template <typename F> __device__ __forceinline__ void body(CacheSlot slot) const {
        auto* slot_base = reinterpret_cast<uint8_t*>(smem->kv_slots[slot.kv]);
        alignas(8) uint32_t scales[kTokensPerThread][2];
#pragma unroll
        for (uint32_t t = 0; t < kTokensPerThread; ++t)
            load_scales<F>(slot_base, t, scales[t]);
        smem->bar_indices_empty[slot.indices].arrive();
        alignas(16) uint32_t input[kTokensPerThread][kMaxChunks][4];
#pragma unroll
        for (uint32_t t = 0; t < kTokensPerThread; ++t) {
            const size_t row = row_idx(t);
            auto* rbase = slot_base + ((row / 4) * K::RAW_KV_GROUP_BYTES) +
                          ((row % 4) * F::RAW_TOKEN_SMEM_STRIDE);
#pragma unroll
            for (uint32_t c = 0; c < F::NUM_QUANT_CHUNKS_PER_LANE; ++c)
                *reinterpret_cast<__int128_t*>(input[t][c]) =
                    ku::ld_shared(rbase + ((chunk_base<F>(c / 4) + (c % 4)) * 16));
        }
        NamedBarrier::arrive_and_wait(128, K::barrier_ids::WG1_DEQUANT_SYNC);
#pragma unroll
        for (uint32_t t = 0; t < kTokensPerThread; ++t)
            store_token<F>(slot_base + (size_t{t} * kTokenStride), scales[t], input[t]);
        fence_view_async_shared();
        smem->bar_kv_slot_full[slot.kv].arrive();
    }
};
constexpr uint32_t kIdxPerThread = Kernel::B_TOPK / 32;
__device__ __forceinline__ void load_indices(uint32_t block, uint32_t lane, const int* window,
                                             const int* compressed, int (&dst)[kIdxPerThread]) {
    constexpr uint32_t kWinKeys = Kernel::WINDOW_BLOCKS * Kernel::B_TOPK;
#pragma unroll
    for (uint32_t i = 0; i < kIdxPerThread; ++i) {
        const uint32_t pos = (block * Kernel::B_TOPK) + (i * 32) + lane;
        const bool extra = pos >= kWinKeys;
        const uint32_t local = extra ? pos - kWinKeys : pos;
        const uint32_t valid = extra ? Kernel::COMPRESSED_KEYS : kWinKeys;
        dst[i] = local < valid ? __ldg((extra ? compressed : window) + local) : -1;
    }
}
struct CacheRow {
    int stride;
    int token;
};
__device__ __forceinline__ int cache_coord(CacheRow row, const cutlass::FastDivmod& divmod) {
    if (row.token < 0)
        return -1;
    int block = 0;
    int off = 0;
    divmod.fast_divmod(block, off, row.token);
    return (row.stride * block) + off;
}
}
__device__ void RetainedWork::metadata() const {
    OuterloopArgs cur_job = get_first_job();
    RingBufferState rs;
    while (cur_job.is_valid) {
        const int* win =
            params->indices + (static_cast<int64_t>(cur_job.s_q_idx) * params->stride_indices_s_q);
        const int* ext = params->extra_indices +
                         (static_cast<int64_t>(cur_job.s_q_idx) * params->stride_extra_indices_s_q);
        int prefetched[kIdxPerThread];
        load_indices(0, lane_idx, win, ext, prefetched);
#pragma unroll 1
        for (uint32_t block = 0; block < NUM_KV_BLOCKS; ++block) {
            auto [idx_buf, idx_phase] = rs.get(NUM_INDICES_BUFS);
            smem->bar_indices_empty[idx_buf].wait(static_cast<uint32_t>(idx_phase) ^ 1U);
            int cur[kIdxPerThread];
#pragma unroll
            for (uint32_t i = 0; i < kIdxPerThread; ++i)
                cur[i] = prefetched[i];
            if (block + 1 < NUM_KV_BLOCKS)
                load_indices(block + 1, lane_idx, win, ext, prefetched);
            const bool extra = block >= WINDOW_BLOCKS;
            const auto& dm = extra ? aux_params->fast_divmod_extra_page_block_size
                                   : aux_params->fast_divmod_page_block_size;
            const int stride =
                extra ? params->stride_extra_kv_block /
                            static_cast<int>(ExtraKVFormat::BYTES_PER_TOKEN)
                      : params->stride_kv_block / static_cast<int>(OrigKVFormat::BYTES_PER_TOKEN);
#pragma unroll
            for (uint32_t row = lane_idx; row < B_TOPK; row += 32) {
                const uint32_t i = row / 32;
                const int tok = cur[i];
                smem->decode_tma_coords[idx_buf][row] = cache_coord({stride, tok}, dm);
                const uint32_t mask = __ballot_sync(0xFFFFFFFF, static_cast<int>(tok >= 0));
                if (lane_idx == 0)
                    *(reinterpret_cast<uint32_t*>(smem->is_k_valid[idx_buf]) + i) = mask;
            }
            smem->bar_indices_full[idx_buf].arrive();
            rs.update();
        }
        cur_job = get_next_job(cur_job);
    }
}
namespace {
__device__ void issue_gather_block(Kernel::SharedMemoryPlan* smem, const TMAParams* tma_params,
                                   RingBufferState& rs, uint32_t block) {
    const uint32_t raw_buf = rs.get(Kernel::NUM_RAW_BARS).first;
    auto [slot, kv_phase] = rs.get(Kernel::NUM_KV_SLOTS);
    smem->bar_kv_slot_empty[slot].wait(static_cast<uint32_t>(kv_phase) ^ 1U);
    auto [idx_buf, idx_phase] = rs.get(Kernel::NUM_INDICES_BUFS);
    smem->bar_indices_full[idx_buf].wait(static_cast<uint32_t>(idx_phase));
    auto* slot_base = reinterpret_cast<uint8_t*>(smem->kv_slots[slot]);
    if (elect_one_sync() != 0U) {
        const bool window = block < Kernel::WINDOW_BLOCKS;
        const auto& map = window ? tma_params->window : tma_params->compressed;
        const auto* coords = reinterpret_cast<const int4*>(smem->decode_tma_coords[idx_buf]);
        auto& barrier = smem->bar_raw_kv_full[raw_buf];
#pragma unroll 1
        for (uint32_t burst = 0; burst < (Kernel::B_TOPK / 4) / 8; ++burst) {
            int4 c[8];
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i)
                c[i] = coords[(burst * 8) + i];
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i)
                ku::tma_gather4(&map, barrier,
                                slot_base + (size_t{(burst * 8) + i} * Kernel::RAW_KV_GROUP_BYTES),
                                0, c[i], static_cast<int64_t>(TMA::CacheHintSm90::EVICT_FIRST));
        }
        barrier.arrive_and_expect_tx(Kernel::B_TOPK *
                                     (window ? Kernel::OrigKVFormat::RAW_TOKEN_SMEM_STRIDE
                                             : Kernel::ExtraKVFormat::RAW_TOKEN_SMEM_STRIDE));
    }
    smem->bar_indices_empty[idx_buf].arrive();
    rs.update();
}
}
__device__ void RetainedWork::gather() const {
    RingBufferState rs;
    OuterloopArgs cur_job = get_first_job();
    issue_gather_block(smem, tma_params, rs, 0);
    uint32_t issued = 0;
    while (cur_job.is_valid) {
        OuterloopArgs next_job{};
#pragma unroll 1
        for (uint32_t block = 0; block < NUM_KV_BLOCKS; ++block) {
            if (issued + 1 >= NUM_RAW_BARS) {
                auto [past, phase] = RingBufferState{issued + 1 - NUM_RAW_BARS}.get(NUM_RAW_BARS);
                smem->bar_wg1_past_raw[past].wait(static_cast<uint32_t>(phase));
            }
            bool has_next = true;
            if (block + 1 == NUM_KV_BLOCKS) {
                next_job = get_next_job(cur_job);
                has_next = next_job.is_valid;
            }
            if (has_next)
                issue_gather_block(smem, tma_params, rs, block + 1 < NUM_KV_BLOCKS ? block + 1 : 0);
            ++issued;
        }
        cur_job = next_job;
    }
}
__device__ void RetainedWork::dequantize() const {
    cutlass::arch::warpgroup_reg_alloc<WG1_REGS>();
    DequantRows dq(smem, idx_in_warpgroup);
    RingBufferState rs;
    OuterloopArgs cur_job = get_first_job();
    while (cur_job.is_valid) {
        OuterloopArgs next_job{};
#pragma unroll 1
        for (uint32_t block = 0; block < NUM_KV_BLOCKS; ++block) {
            auto [raw_buf, raw_phase] = rs.get(NUM_RAW_BARS);
            smem->bar_raw_kv_full[raw_buf].wait(static_cast<uint32_t>(raw_phase));
            if (elect_one_sync() != 0U)
                smem->bar_wg1_past_raw[raw_buf].arrive();
            if (block + 1 == NUM_KV_BLOCKS)
                next_job = get_next_job(cur_job);
            const CacheSlot slot{rs.get(NUM_KV_SLOTS).first, rs.get(NUM_INDICES_BUFS).first};
            if (block < WINDOW_BLOCKS)
                dq.body<OrigKVFormat>(slot);
            else
                dq.body<ExtraKVFormat>(slot);
            rs.update();
        }
        cur_job = next_job;
    }
}
}
