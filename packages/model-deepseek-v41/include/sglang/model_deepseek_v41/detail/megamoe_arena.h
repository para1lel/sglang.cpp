#pragma once
#include "sglang/model_deepseek_v41/megamoe_gemm.h"
#include <cstddef>
#include <cstdint>
namespace sglang::deepseek_v41::megamoe_detail {
inline constexpr int target_experts = 384, target_top_k = 6, draft_experts = 128, draft_top_k = 3,
                     scale_width = 32, scale_rows = 128, default_capacity = 4096;
struct ArenaGeom {
    int max_local_experts;
    int max_slots;
    int max_routed_inter;
    int max_shared_inter;
    int round_cap;
    int combine_slots;
    size_t unique_tok_cap;
};
struct PackedWeights {
    uint8_t* up;
    uint8_t* up_scales;
    uint8_t* down;
    uint8_t* down_scales;
};
size_t padded_scale_rows(size_t rows) noexcept;
ArenaGeom arena_geom(ParallelConfig par) noexcept;
RankArena layout_arena(void* base_ptr, ArenaGeom g, size_t cutlass_ws_bytes);
PackedWeights packed_weights(const DeviceBuffer& storage, int count, int bits, int inter);
}
