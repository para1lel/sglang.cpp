#pragma once
#include "sglang/decoder_cuda.cuh"
#include "sglang/text/gdn_local.h"
namespace sglang::gdn_prefill {
struct Checkpoints {
    int count;
    TextGdnPrefillCheckpoint values[text_gdn_max_prefill_checkpoints];
};
struct SegmentExtent {
    int count, max_rows;
};
struct SegmentCheckpoints {
    Checkpoints values[decoder::max_gdn_prefill_segments];
};
}
namespace sglang::gdn_chunk {
using Bf16 = CuBf16;
constexpr int tile = 16, rows = 32, min_count = 128;
struct alignas(32) Matrices {
    Bf16 inverse[rows * rows], scores[rows * rows];
    float initial[rows], tail[rows], beta[rows];
};
struct Segment {
    int count;
    const Bf16* convolved;
    const float2* gates;
    Matrices* matrices;
    float* recurrent;
    Bf16* observable;
};
struct Segments {
    Segment values[decoder::max_gdn_prefill_segments];
};
using gdn_prefill::SegmentCheckpoints;
struct Launch {
    const void *prepare, *recurrent;
    int shared_heads, value_tiles, threads, shared_bytes;
};
template <typename S = GdnFull> bool eligible(int count, const void* sc, std::size_t b);
template <typename S> CuErr configure(Launch& l, bool grouped, bool stage_v, bool cp);
template <typename S>
CuErr launch(Segments& segs, gdn_prefill::SegmentExtent e, const Launch& k, CuSt s,
             SegmentCheckpoints* cp);
}
