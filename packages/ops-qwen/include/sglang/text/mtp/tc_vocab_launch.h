#pragma once
#include "sglang/ops/verify_launch.h"
#include "sglang/text/decode_proj_sm100.cuh"
namespace sglang::decoder::tc_vocab {
inline constexpr int vocabulary = 248320, width = 5120, rows = tc_vocab_wide_rows, tile = 1024,
                     tiles = (vocabulary + tile - 1) / tile, refine_items = 64, refine_tiles = 256,
                     slots = refine_items * refine_tiles, short_rows = tc_vocab_short_rows,
                     short_columns = decode_proj::bf16_small_columns,
                     short_tiles = vocabulary / decode_proj::tile_rows, score_columns = 32,
                     wide_columns = 64, narrow_columns = 16, paired_columns = 2 * rows;
static_assert(width * 128LL * 128 < (1LL << 31) && short_rows > 8 && short_rows <= 16);
struct Stats {
    float scale, approx_norm, error_norm, value_norm;
};
struct Winner {
    float score;
    int32_t token;
};
struct Inputs {
    const Bf16* rows[tc_vocab::rows];
};
struct Outputs {
    TextLogitCandidate* rows[tc_vocab::rows];
};
struct ShortCandidates {
    int32_t tile_count, row_count[short_rows], tiles[short_tiles];
};
CuErr configure_packet_scores(int count);
CuErr configure_paired_scores();
CuErr configure_short_screen();
CuErr configure_short_seeds();
CuErr configure_short_replay();
CuErr launch_pack_inputs(int count, const Inputs& in, Bf16* o, CuSt s);
CuErr launch_shared_stats(int count, const Bf16* orig, const std::uint8_t* q, const float* mx,
                          Stats* o, CuSt s);
CuErr launch_vocabulary_scores(const CUtensorMap& w, const CUtensorMap& in, int* sc, int count,
                               CuSt s);
CuErr launch_paired_scores(const CUtensorMap& w, const CUtensorMap& in, int* sc, CuSt s);
CuErr launch_lower_bounds(int count, int* sc, const Stats* w, const Stats* in, Winner* seeds,
                          CuSt s);
CuErr launch_thresholds(int count, const Winner* seeds, const Bf16* w, const Inputs& in, float* th,
                        CuSt s);
CuErr launch_candidates(int count, const int* b, const float* th, int* c, int* id, CuSt s);
CuErr launch_refine(int count, const Bf16* w, const Inputs& in, const int* c, const int* id,
                    Winner* p, CuSt s);
CuErr launch_finish(int count, const Winner* p, const Outputs& o, CuSt s);
CuErr launch_screen_short(const CUtensorMap& w, const CUtensorMap& in, const Stats* ws,
                          const Stats* is, int* up, float* lo, CuSt s);
CuErr launch_select_short(const float* lo, float* th, int* seeds, CuSt s);
CuErr launch_improve_short(const CUtensorMap& w, const CUtensorMap& in, const int* seeds, float* th,
                           CuSt s);
CuErr launch_collect_short(const int* up, const float* th, ShortCandidates* c, CuSt s);
CuErr launch_replay_short(const CUtensorMap& w, const CUtensorMap& in, const int* up,
                          const float* th, const ShortCandidates* c, Winner* p, CuSt s);
CuErr launch_finish_short(const ShortCandidates* c, const Winner* p, const Outputs& o, CuSt s);
}
