#pragma once

#include "sglang/text/gdn_local.h"
#include "sglang/text/gdn/gdn_prefill_kernels.cuh"

namespace sglang::gdn_chunk {

using Bf16 = __nv_bfloat16;
constexpr int tile = 16;
constexpr int rows = 32;
constexpr int min_count = 128;
struct alignas(32) Matrices {
    Bf16 inverse[rows * rows];
    Bf16 scores[rows * rows];
    float initial[rows];
    float tail[rows];
    float beta[rows];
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
    const void* prepare;
    const void* recurrent;
    int shared_heads;
    int value_tiles;
    int threads;
    int shared_bytes;
};

template <typename S = GdnFull>
bool eligible(int count, const void* scratch, std::size_t bytes);

template <typename S>
cudaError_t configure(Launch& launch, bool grouped, bool stage_values, bool checkpoints);

template <typename S>
cudaError_t launch(Segments& segments, gdn_prefill::SegmentExtent extent, const Launch& kernels,
                   cudaStream_t stream, SegmentCheckpoints* checkpoints);
}
