#pragma once

#include "sglang/decoder_cuda.cuh"
#include "sglang/ops/sm100/draft_records.h"
#include "sglang/text/decode_proj.h"
#include <optional>

namespace sglang::decoder {

inline constexpr int draft_depth_winner_rows = 16;
inline constexpr int draft_depth_winner_tile_rows = 128;
inline constexpr std::size_t draft_depth_winner_bytes =
    static_cast<std::size_t>(draft_depth_winner_rows) *
    (sm100_vocabulary_rows / draft_depth_winner_tile_rows) * sizeof(unsigned);

static_assert(sm100_draft_batch_lanes == SGLANG_OPS_SM100_DRAFT_DEPTH_ROWS);
using DraftDepthRows = SglangOpsSm100DraftDepthRowsV1;

struct DraftDepthScratch {
    CUtensorMap weights{};
    CUtensorMap activation16{};
    CUtensorMap activation32{};
    std::uint8_t* activation = nullptr;
    float* maxima = nullptr;
    bool ready = false;
    bool fused_winner = false;
};

std::optional<cudaError_t> prepare_draft_depth(DraftDepthScratch& scratch,
                                               const std::uint8_t* weights, bool tensor_parallel,
                                               cudaStream_t stream,
                                               int vocabulary_rows = sm100_vocabulary_rows);
cudaError_t project_draft_depth(const DraftDepthScratch& scratch, const float* maxima,
                                const DraftDepthRows& rows, int count, cudaStream_t stream,
                                int vocabulary_rows = sm100_vocabulary_rows);
cudaError_t score_draft_depth16(const DraftDepthScratch& scratch, const float* maxima,
                                const DraftDepthRows& rows, TextLogitCandidate* const* winners,
                                cudaStream_t stream);
std::optional<cudaError_t> try_seed_fc_sm100(const __nv_bfloat16* weight,
                                             const __nv_bfloat16* input, int height, int width,
                                             __nv_bfloat16* output, cudaStream_t stream);

namespace draft_depth {
std::optional<cudaError_t> prepare(SglangOpsSm100DraftDepthScratchV1& scratch,
                                   const std::uint8_t* weights, bool tensor_parallel,
                                   cudaStream_t stream, int vocabulary_rows);
cudaError_t project(const SglangOpsSm100DraftDepthViewV1& scratch, const float* maxima,
                    const DraftDepthRows& rows, int count, cudaStream_t stream,
                    int vocabulary_rows);
cudaError_t score16(const SglangOpsSm100DraftDepthViewV1& scratch, const float* maxima,
                    const DraftDepthRows& rows, TextLogitCandidate* const* winners,
                    cudaStream_t stream);
}
}
