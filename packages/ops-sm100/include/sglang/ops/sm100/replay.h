#pragma once

#include "sglang/ops/sm100/replay_records.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100ReplayV1 SglangOpsSm100ReplayV1;
#endif

struct SglangOpsSm100ReplayV1 {
    uint32_t struct_size;
    int32_t (*launch_lane)(const SglangOpsSm100ContextV1* context, int32_t rank_local,
                           const SglangOpsSm100GdnReplayLaneV1* lane,
                           const SglangOpsSm100TextGdnWeightsV1* weights, void* stream,
                           const SglangOpsSm100GdnReplayStateV1* device_state);
    int32_t (*launch_inline_batch)(const SglangOpsSm100ContextV1* context, int32_t rank_local,
                                   const SglangOpsSm100GdnReplayLanesV1* lanes, int32_t lane_count,
                                   int32_t max_rows, const SglangOpsSm100TextGdnWeightsV1* weights,
                                   void* stream);
    int32_t (*launch_batch)(const SglangOpsSm100ContextV1* context, int32_t rank_local,
                            const SglangOpsSm100GdnReplayLaneV1* device_lanes, int32_t lane_count,
                            int32_t max_rows, const SglangOpsSm100TextGdnWeightsV1* weights,
                            void* stream);
    int32_t (*commit_cursor)(const SglangOpsSm100ContextV1* context,
                             SglangOpsSm100GdnReplayCursorV1* cursors, int32_t layers,
                             int32_t accepted, void* stream);
    int32_t (*commit_batch)(const SglangOpsSm100ContextV1* context,
                            const SglangOpsSm100GdnReplayLaneV1* device_lanes,
                            const int32_t* device_accepted, int32_t lane_count, void* stream);
    int32_t (*materialize)(const SglangOpsSm100ContextV1* context, int32_t rank_local,
                           const SglangOpsSm100GdnReplayStateV1* state,
                           const SglangOpsSm100TextGdnStateV1* destination, void* stream,
                           int32_t boundary);
};
