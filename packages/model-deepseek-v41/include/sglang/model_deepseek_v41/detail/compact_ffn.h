#pragma once

#include "sglang/model_deepseek_v41/ffn/forward.h"

namespace sglang::deepseek_v41 {

class CompactFfn;

struct CompactFfnDeleter {
    void operator()(CompactFfn* state) const noexcept;
};

using CompactFfnOwner = std::unique_ptr<CompactFfn, CompactFfnDeleter>;

CompactFfnOwner create_compact_ffn(const std::array<int, dep_ranks>& devices,
                                   const std::array<cudaStream_t, dep_ranks>& streams);
size_t compact_ffn_bytes(const CompactFfn* state) noexcept;

struct FfnRoutes {
    int32_t* ids;
    float* weights;
};

struct PackedFfnRows {
    uint8_t* values;
    uint8_t* scales;
};

struct RoutedFfnBatch {
    ExpertFp8Input input;
    const float* weights;
    void* output;
    const ExpertTile* jobs;
    int rows;
    int max_jobs;
    const int32_t* active_rows;
    const int32_t* active_jobs;
};

void pack_ffn_input(const FfnRank& rank, PackedFfnRows packed);
void launch_ffn_gate(const FfnRank& rank, FfnRoutes routes);
void run_shared_ffn(const FfnRank& rank, ExpertFp8Input input);
void run_routed_ffn(const FfnRank& rank, const RoutedFfnBatch& batch);
bool try_compact_ffn(CompactFfn* state, const std::array<FfnRank, dep_ranks>& ranks);

}
