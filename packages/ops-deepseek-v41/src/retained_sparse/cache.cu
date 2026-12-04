#include "sglang/ops/detail/retained_sparse/work.cuh"
#include "sglang/ops/detail/retained_sparse/layout.cuh"
#include <cutlass/arch/reg_reconfig.h>

namespace sglang::deepseek_v41::retained_sparse::core {

using namespace cute;

namespace {

__device__ __forceinline__ ku::nvbf16x2 fp8x2_to_bf16x2(ku::nve4m3x2 data) {
    uint32_t out = 0;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(*reinterpret_cast<uint16_t*>(&data)));

    return *reinterpret_cast<ku::nvbf16x2*>(&out);
}

__device__ __forceinline__ ku::nvbf16x2 ue8m0_to_bf16x2(__nv_fp8_e8m0 scale_e8m0) {
    uint16_t packed = static_cast<uint16_t>(*reinterpret_cast<uint8_t*>(&scale_e8m0)) * 0x0101;
    uint32_t out = 0;
    asm("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(out) : "h"(packed));
    return *reinterpret_cast<ku::nvbf16x2*>(&out);
}

__device__ __forceinline__ ku::nvbf16x2 fp8x2_to_bf16x2_with_scale(ku::nve4m3x2 data,
                                                                   __nv_fp8_e8m0 scale_e8m0) {
    return __hmul2(fp8x2_to_bf16x2(data), ue8m0_to_bf16x2(scale_e8m0));
}

__device__ __forceinline__ void fp4x8_to_bf16x2x4(uint32_t packed, ku::nvbf16x2* out) {
    uint32_t o0 = 0;
    uint32_t o1 = 0;
    uint32_t o2 = 0;
    uint32_t o3 = 0;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
        : "r"(packed));
    out[0] = *reinterpret_cast<ku::nvbf16x2*>(&o0);
    out[1] = *reinterpret_cast<ku::nvbf16x2*>(&o1);
    out[2] = *reinterpret_cast<ku::nvbf16x2*>(&o2);
    out[3] = *reinterpret_cast<ku::nvbf16x2*>(&o3);
}

__device__ __forceinline__ void fp8x4_to_bf16x2x2(uint32_t packed, ku::nvbf16x2* out) {
    uint32_t o0 = 0;
    uint32_t o1 = 0;
    asm("{\n"
        ".reg .b16 h0, h1;\n"
        "mov.b32 {h0, h1}, %2;\n"
        "cvt.rn.bf16x2.e4m3x2 %0, h0;\n"
        "cvt.rn.bf16x2.e4m3x2 %1, h1;\n"
        "}\n"
        : "=r"(o0), "=r"(o1)
        : "r"(packed));
    out[0] = *reinterpret_cast<ku::nvbf16x2*>(&o0);
    out[1] = *reinterpret_cast<ku::nvbf16x2*>(&o1);
}

constexpr uint32_t window_blocks = 2;
constexpr uint32_t compressed_keys = 512;
constexpr uint32_t num_kv_blocks = window_blocks + (compressed_keys / Kernel::B_TOPK);

__device__ __forceinline__ void arrive_barrier(transac_bar_t& bar) {
    bar.arrive();
}
__device__ __forceinline__ void umma_barrier(transac_bar_t& bar) {
    ku::umma_arrive_noelect(bar);
}

struct CacheSlot {
    uint32_t kv;
    uint32_t indices;
};

struct DequantRows {
    using K = Kernel;
    using OrigFormat = K::OrigKVFormat;
    using ExtraFormat = K::ExtraKVFormat;
    static constexpr uint32_t B_TOPK = K::B_TOPK;
    static constexpr uint32_t NUM_DEQUANT_WARPS = 4;
    static constexpr uint32_t NUM_LANES_PER_ROW = 4;
    static constexpr uint32_t NUM_ROWS_PER_WAVEFRONT = 32 / NUM_LANES_PER_ROW;
    static constexpr uint32_t NUM_TOKENS_PER_THREAD =
        B_TOPK / (NUM_DEQUANT_WARPS * NUM_ROWS_PER_WAVEFRONT);
    static_assert(B_TOPK % (NUM_DEQUANT_WARPS * NUM_ROWS_PER_WAVEFRONT) == 0);
    static constexpr uint32_t NUM_ROWS_PER_WARP = NUM_TOKENS_PER_THREAD * NUM_ROWS_PER_WAVEFRONT;
    static constexpr uint32_t MAX_QUANT_CHUNKS_PER_LANE =
        std::max(OrigFormat::NUM_QUANT_CHUNKS_PER_LANE, ExtraFormat::NUM_QUANT_CHUNKS_PER_LANE);

    static_assert(OrigFormat::QUANT_DIMS == ExtraFormat::QUANT_DIMS);
    static constexpr uint32_t QUANT_DIMS = OrigFormat::QUANT_DIMS;
    static_assert(MAX_QUANT_CHUNKS_PER_LANE <= 8);

    template <typename F> static constexpr uint32_t chunks_per_tile() {
        return F::QUANT_TILE_SIZE / F::CHUNK_ELEMS;
    }
    static constexpr uint32_t SCALE_WORDS_PER_LANE = 2;

    template <typename F> static constexpr uint32_t chunks_per_atom_row() {
        return 128 / (F::CHUNK_ELEMS * 2);
    }
    template <typename F> static constexpr uint32_t num_sts_per_chunk() {
        return F::CHUNK_ELEMS * 2 / 16;
    }
    static_assert(QUANT_DIMS % 256 == 0);
    static constexpr uint32_t NUM_STS_OFFSETS = 8;
    static constexpr uint32_t STS_ATOM_COL_STRIDE_BYTES = B_TOPK * 128;
    static constexpr uint32_t STS_TOKEN_STRIDE_BYTES = NUM_ROWS_PER_WAVEFRONT * 128;

    K::SharedMemoryPlan* smem;
    uint32_t local_warp_idx;
    uint32_t row_in_wavefront;
    uint32_t idx_in_row;
    uint32_t chunk_rotation;
    uint32_t sts_offsets[NUM_STS_OFFSETS];

    __device__ __forceinline__ DequantRows(K::SharedMemoryPlan* shared, uint32_t thread)
        : smem(shared), local_warp_idx(thread / 32),
          row_in_wavefront(thread % NUM_ROWS_PER_WAVEFRONT),
          idx_in_row((thread % 32) / NUM_ROWS_PER_WAVEFRONT),
          chunk_rotation(((thread % NUM_ROWS_PER_WAVEFRONT) / 4) * 4) {
        using namespace cute;
        Tensor sKV = make_tensor(make_smem_ptr(smem->kv_slots[0]), DecodeLayout{});
        const uint32_t row = get_row_idx(0);

        const uint32_t row_swizzle = row % 8;
        const uint32_t row_start =
            static_cast<uint32_t>((&sKV(row, 0) - smem->kv_slots[0]) * sizeof(bf16)) -
            (row_swizzle * 16);

        auto part_offset = [&](uint32_t part_idx) {
            return row_start + (((part_idx % 8) ^ row_swizzle) * 16) +
                   (part_idx / 8 * STS_ATOM_COL_STRIDE_BYTES);
        };
#pragma unroll
        for (uint32_t p = 0; p < 8; ++p) {
            sts_offsets[p] = part_offset(p);
        }
    }

    __device__ __forceinline__ uint32_t get_row_idx(uint32_t token_idx) const {
        return (local_warp_idx * NUM_ROWS_PER_WARP) + (token_idx * NUM_ROWS_PER_WAVEFRONT) +
               row_in_wavefront;
    }

    template <typename F> __device__ __forceinline__ uint32_t get_chunk_base(uint32_t half) const {
        if constexpr (F::NUM_QUANT_CHUNKS_PER_LANE <= 4) {
            return (idx_in_row * F::NUM_QUANT_CHUNKS_PER_LANE + chunk_rotation) %
                   F::NUM_QUANT_CHUNKS_PER_ROW;
        } else {
            return idx_in_row * F::NUM_QUANT_CHUNKS_PER_LANE + ((half * 4) ^ chunk_rotation);
        }
    }

    template <typename F>
    __device__ __forceinline__ uint32_t quant_sts_offset(uint32_t g, uint32_t j) const {

        static constexpr uint32_t CHUNKS_PER_ATOM_ROW = chunks_per_atom_row<F>();
        uint32_t atom_col =
            get_chunk_base<F>(g / 4) / CHUNKS_PER_ATOM_ROW + g % 4 / CHUNKS_PER_ATOM_ROW;
        return sts_offsets[g % CHUNKS_PER_ATOM_ROW * num_sts_per_chunk<F>() + j] +
               atom_col * STS_ATOM_COL_STRIDE_BYTES;
    }

    template <typename Format>
    __device__ __forceinline__ void load_scales(const uint8_t* slot, uint32_t token,
                                                uint32_t (&scales)[SCALE_WORDS_PER_LANE]) const {
        const size_t row = get_row_idx(token);
        const auto* source = slot + ((row / 4) * K::RAW_KV_GROUP_BYTES) +
                             ((row % 4) * Format::RAW_TOKEN_SMEM_STRIDE) + Format::SCALE_OFFSET;
        if constexpr (Format::IS_FP4) {
            source += get_chunk_base<Format>(0) * 2;
            *reinterpret_cast<uint64_t*>(scales) = *reinterpret_cast<const uint64_t*>(source);
        } else {
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(source + (idx_in_row * 4));
            scales[0] = chunk_rotation != 0 ? __byte_perm(packed, packed, 0x1032) : packed;
        }
    }

    template <typename Format>
    __device__ __forceinline__ void
    store_token(uint8_t* token_base, const uint32_t* scales,
                const uint32_t (&input)[MAX_QUANT_CHUNKS_PER_LANE][4]) const {
        constexpr uint32_t stores = num_sts_per_chunk<Format>();
        ku::nvbf16x2 fp4_scales[2];
#pragma unroll
        for (uint32_t chunk = 0; chunk < Format::NUM_QUANT_CHUNKS_PER_LANE; ++chunk) {
            if constexpr (Format::IS_FP4) {
                if (chunk % 2 == 0)
                    fp8x4_to_bf16x2x2(scales[chunk / 2], fp4_scales);
            }
#pragma unroll
            for (uint32_t j = 0; j < stores; ++j) {
                alignas(16) ku::nvbf16x2 quad[4];
                if constexpr (Format::IS_FP4) {
                    fp4x8_to_bf16x2x4(input[chunk][j], quad);
                    const auto pair = fp4_scales[chunk % 2];
                    const auto scale = (j * 4) < (Format::QUANT_TILE_SIZE / 2)
                                           ? __low2bfloat162(pair)
                                           : __high2bfloat162(pair);
#pragma unroll
                    for (auto& words : quad)
                        words = __hmul2(words, scale);
                } else {
                    const auto scale = reinterpret_cast<const __nv_fp8_e8m0*>(
                        scales)[chunk / chunks_per_tile<Format>()];
                    const auto* vec = reinterpret_cast<const ku::nve4m3x2*>(input[chunk]);
#pragma unroll
                    for (uint32_t k = 0; k < 4; ++k)
                        quad[k] = fp8x2_to_bf16x2_with_scale(vec[(j * 4) + k], scale);
                }
                *reinterpret_cast<uint4*>(token_base + quant_sts_offset<Format>(chunk, j)) =
                    *reinterpret_cast<const uint4*>(quad);
            }
        }
    }

    template <typename Format> __device__ __forceinline__ void body(CacheSlot slot) const {
        auto* slot_base = reinterpret_cast<uint8_t*>(smem->kv_slots[slot.kv]);
        alignas(8) uint32_t cached_scales[NUM_TOKENS_PER_THREAD][SCALE_WORDS_PER_LANE];
#pragma unroll
        for (uint32_t token = 0; token < NUM_TOKENS_PER_THREAD; ++token)
            load_scales<Format>(slot_base, token, cached_scales[token]);
        smem->bar_indices_empty[slot.indices].arrive();

        alignas(16) uint32_t cached_input[NUM_TOKENS_PER_THREAD][MAX_QUANT_CHUNKS_PER_LANE][4];
#pragma unroll
        for (uint32_t token = 0; token < NUM_TOKENS_PER_THREAD; ++token) {
            const size_t row = get_row_idx(token);
            auto* row_base = slot_base + ((row / 4) * K::RAW_KV_GROUP_BYTES) +
                             ((row % 4) * Format::RAW_TOKEN_SMEM_STRIDE);
#pragma unroll
            for (uint32_t chunk = 0; chunk < Format::NUM_QUANT_CHUNKS_PER_LANE; ++chunk) {
                *reinterpret_cast<__int128_t*>(cached_input[token][chunk]) = ku::ld_shared(
                    row_base + ((get_chunk_base<Format>(chunk / 4) + (chunk % 4)) * 16));
            }
        }
        cutlass::arch::NamedBarrier::arrive_and_wait(128, K::barrier_ids::WG1_DEQUANT_SYNC);
#pragma unroll
        for (uint32_t token = 0; token < NUM_TOKENS_PER_THREAD; ++token)
            store_token<Format>(slot_base + (size_t{token} * STS_TOKEN_STRIDE_BYTES),
                                cached_scales[token], cached_input[token]);
        cutlass::arch::fence_view_async_shared();
        arrive_barrier(smem->bar_kv_slot_full[slot.kv]);
    }

    __device__ __forceinline__ void run_block(bool window, CacheSlot slot) const {
        if (window)
            body<OrigFormat>(slot);
        else
            body<ExtraFormat>(slot);
    }
};

__device__ __forceinline__ void issue_raw_gathers(const int4* coords, const CUtensorMap& map,
                                                  transac_bar_t& barrier, uint8_t* slot) {
    constexpr uint32_t groups = Kernel::B_TOPK / 4;
    static_assert(groups % 8 == 0);
#pragma unroll 1
    for (uint32_t burst = 0; burst < groups / 8; ++burst) {
        int4 burst_coords[8];
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            burst_coords[i] = coords[(burst * 8) + i];
        }
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t group = (burst * 8) + i;
            ku::tma_gather4(&map, barrier, slot + (size_t{group} * Kernel::RAW_KV_GROUP_BYTES), 0,
                            burst_coords[i], static_cast<int64_t>(TMA::CacheHintSm90::EVICT_FIRST));
        }
    }
}

constexpr uint32_t indices_per_thread = Kernel::B_TOPK / 32;

__device__ __forceinline__ void load_indices(uint32_t block, uint32_t lane, const int* window,
                                             const int* compressed,
                                             int (&dst)[indices_per_thread]) {
    constexpr uint32_t window_keys = window_blocks * Kernel::B_TOPK;
#pragma unroll
    for (uint32_t i = 0; i < indices_per_thread; ++i) {
        const uint32_t position = (block * Kernel::B_TOPK) + (i * 32) + lane;
        const bool in_extra = position >= window_keys;
        const uint32_t local_position = in_extra ? position - window_keys : position;
        const uint32_t valid_length = in_extra ? compressed_keys : window_keys;
        dst[i] = local_position < valid_length
                     ? __ldg((in_extra ? compressed : window) + local_position)
                     : -1;
    }
}

struct CacheCoordinates {
    const cutlass::FastDivmod* divmod;
    int blocks_per_stride;
};

__device__ __forceinline__ int cache_coordinate(CacheCoordinates cache, int token) {
    if (token < 0)
        return -1;
    int block = 0;
    int offset = 0;
    cache.divmod->fast_divmod(block, offset, token);
    return (cache.blocks_per_stride * block) + offset;
}

}

__device__ void RetainedWork::metadata() const {
    OuterloopArgs cur_job = get_first_job();
    RingBufferState rs;
    static_assert(B_TOPK % 32 == 0);

    while (cur_job.is_valid) {
        {
            const int* indices_base = params->indices + (static_cast<int64_t>(cur_job.s_q_idx) *
                                                         params->stride_indices_s_q);
            const int* extra_indices_base =
                params->extra_indices +
                (static_cast<int64_t>(cur_job.s_q_idx) * params->stride_extra_indices_s_q);

            int prefetched[indices_per_thread];
            load_indices(0, lane_idx, indices_base, extra_indices_base, prefetched);
            auto metadata_block = [&](uint32_t kv_block_idx) {
                auto [indices_buf_idx, indices_bar_phase] = rs.get(NUM_INDICES_BUFS);
                smem->bar_indices_empty[indices_buf_idx].wait(indices_bar_phase ^ 1);
                int cur_indices[indices_per_thread];
#pragma unroll
                for (uint32_t i = 0; i < indices_per_thread; ++i)
                    cur_indices[i] = prefetched[i];
                if (kv_block_idx + 1 < num_kv_blocks) {
                    load_indices(kv_block_idx + 1, lane_idx, indices_base, extra_indices_base,
                                 prefetched);
                }

                const bool in_extra = kv_block_idx >= window_blocks;
                const auto& divmod = in_extra ? aux_params->fast_divmod_extra_page_block_size
                                              : aux_params->fast_divmod_page_block_size;
                const int blocks_per_stride =
                    in_extra
                        ? params->stride_extra_kv_block /
                              static_cast<int>(ExtraKVFormat::BYTES_PER_TOKEN)
                        : params->stride_kv_block / static_cast<int>(OrigKVFormat::BYTES_PER_TOKEN);
#pragma unroll
                for (uint32_t row = lane_idx; row < B_TOPK; row += 32) {
                    const uint32_t i = row / 32;
                    const int token = cur_indices[i];
                    const bool is_index_valid = token >= 0;
                    const int coordinate = cache_coordinate({&divmod, blocks_per_stride}, token);
                    smem->decode_tma_coords[indices_buf_idx][row] = coordinate;

                    uint32_t mask = __ballot_sync(0xFFFFFFFF, is_index_valid);
                    if (lane_idx == 0) {
                        *(reinterpret_cast<uint32_t*>(smem->is_k_valid[indices_buf_idx]) + i) =
                            mask;
                    }
                }

                smem->bar_indices_full[indices_buf_idx].arrive();
                rs.update();
            };
#pragma unroll 1
            for (uint32_t block = 0; block < num_kv_blocks; ++block)
                metadata_block(block);
        }
        cur_job = get_next_job(cur_job);
    }
}

__device__ void RetainedWork::gather() const {
    RingBufferState rs;
    auto issue_front = [&](uint32_t kv_block_idx) {
        uint32_t raw_buf = rs.get(NUM_RAW_BARS).first;
        auto [kv_slot_idx, kv_bar_phase] = rs.get(NUM_KV_SLOTS);
        smem->bar_kv_slot_empty[kv_slot_idx].wait(kv_bar_phase ^ 1);
        auto [indices_buf_idx, indices_bar_phase] = rs.get(NUM_INDICES_BUFS);
        smem->bar_indices_full[indices_buf_idx].wait(indices_bar_phase);
        auto* slot_base = reinterpret_cast<uint8_t*>(smem->kv_slots[kv_slot_idx]);

        if (elect_one_sync() != 0U) {
            const bool window = kv_block_idx < window_blocks;
            const auto& map = window ? tma_params->window : tma_params->compressed;
            const auto* coords =
                reinterpret_cast<const int4*>(smem->decode_tma_coords[indices_buf_idx]);
            auto& barrier = smem->bar_raw_kv_full[raw_buf];
            issue_raw_gathers(coords, map, barrier, slot_base);
            constexpr uint32_t window_bytes = B_TOPK * OrigKVFormat::RAW_TOKEN_SMEM_STRIDE;
            constexpr uint32_t compressed_bytes = B_TOPK * ExtraKVFormat::RAW_TOKEN_SMEM_STRIDE;
            barrier.arrive_and_expect_tx(window ? window_bytes : compressed_bytes);
        }

        smem->bar_indices_empty[indices_buf_idx].arrive();
        rs.update();
    };

    OuterloopArgs cur_job = get_first_job();
    issue_front(0);
    uint32_t issued_block_idx = 0;
    while (cur_job.is_valid) {
        OuterloopArgs next_job{};
#pragma unroll 1
        for (uint32_t kv_block_idx = 0; kv_block_idx < num_kv_blocks; ++kv_block_idx) {

            if (issued_block_idx + 1 >= NUM_RAW_BARS) {
                auto [past_raw_buf, past_raw_phase] =
                    RingBufferState{issued_block_idx + 1 - NUM_RAW_BARS}.get(NUM_RAW_BARS);
                smem->bar_wg1_past_raw[past_raw_buf].wait(static_cast<uint32_t>(past_raw_phase));
            }
            bool has_next = true;
            if (kv_block_idx + 1 == num_kv_blocks) {
                next_job = get_next_job(cur_job);
                has_next = next_job.is_valid;
            }
            uint32_t next_block_idx = kv_block_idx + 1 < num_kv_blocks ? kv_block_idx + 1 : 0;
            if (has_next) {
                issue_front(next_block_idx);
            }
            ++issued_block_idx;
        }
        cur_job = next_job;
    }
}

__device__ void RetainedWork::dequantize() const {
    cutlass::arch::warpgroup_reg_alloc<WG1_REGS>();
    DequantRows dq_rows(smem, idx_in_warpgroup);
    RingBufferState rs_back;
    OuterloopArgs cur_job = get_first_job();
    while (cur_job.is_valid) {
        OuterloopArgs next_job{};
#pragma unroll 1
        for (uint32_t kv_block_idx = 0; kv_block_idx < num_kv_blocks; ++kv_block_idx) {
            auto [raw_buf, raw_bar_phase] = rs_back.get(NUM_RAW_BARS);
            smem->bar_raw_kv_full[raw_buf].wait(static_cast<uint32_t>(raw_bar_phase));
            if (elect_one_sync() != 0U) {
                smem->bar_wg1_past_raw[raw_buf].arrive();
            }
            if (kv_block_idx + 1 == num_kv_blocks) {
                next_job = get_next_job(cur_job);
            }

            auto [indices_buf_idx, indices_bar_phase] = rs_back.get(NUM_INDICES_BUFS);
            auto [kv_slot_idx, kv_bar_phase] = rs_back.get(NUM_KV_SLOTS);
            dq_rows.run_block(kv_block_idx < window_blocks, {kv_slot_idx, indices_buf_idx});
            rs_back.update();
        }
        cur_job = next_job;
    }
}

}
