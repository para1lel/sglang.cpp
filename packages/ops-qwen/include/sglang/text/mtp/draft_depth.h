#pragma once
#include "sglang/decoder_cuda.cuh"
#include "sglang/text/decode_proj.h"
namespace sglang::decoder {
inline constexpr int draft_depth_winner_rows = 16, draft_depth_winner_tile_rows = 128;
inline constexpr std::size_t draft_depth_winner_bytes =
    static_cast<std::size_t>(draft_depth_winner_rows) *
    (sm100_vocabulary_rows / draft_depth_winner_tile_rows) * sizeof(unsigned);
struct DraftDepthRows {
    DraftInt8Projection row[sm100_draft_batch_lanes];
};
struct DraftDepthScratch {
    CUtensorMap weights{}, activation16{}, activation32{};
    std::uint8_t* activation = nullptr;
    float* maxima = nullptr;
    bool ready = false, fused_winner = false;
};
OptErr prepare_draft_depth(DraftDepthScratch& sc, const std::uint8_t* w, bool tp, CuSt s,
                           int vr = sm100_vocabulary_rows);
CuErr project_draft_depth(const DraftDepthScratch& sc, const float* m, const DraftDepthRows& r,
                          int cnt, CuSt s, int vr = sm100_vocabulary_rows);
CuErr score_draft_depth16(const DraftDepthScratch& sc, const float* m, const DraftDepthRows& r,
                          TextLogitCandidate* const* w, CuSt s);
CuErr score_draft_depth_fused(const DraftDepthScratch& sc, const float* m, const DraftDepthRows& r,
                              int cnt, TextLogitCandidate* const* w, CuSt s,
                              int vr = sm100_vocabulary_rows);
}
