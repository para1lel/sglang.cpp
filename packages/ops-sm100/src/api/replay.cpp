#include "sglang/ops_sm100/detail/api/tables.h"

#include "sglang/text/gdn/replay_ssm.h"

namespace sglang::gdn_replay_ssm {
namespace {

int32_t submit_launch_lane([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                           int32_t rank_local, const SglangOpsSm100GdnReplayLaneV1* lane,
                           const SglangOpsSm100TextGdnWeightsV1* weights, void* stream,
                           const SglangOpsSm100GdnReplayStateV1* device_state) {
    return launch(rank_local != 0, *lane, *weights, static_cast<cudaStream_t>(stream),
                  device_state);
}

int32_t submit_launch_inline_batch([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   int32_t rank_local, const SglangOpsSm100GdnReplayLanesV1* lanes,
                                   int32_t lane_count, int32_t max_rows,
                                   const SglangOpsSm100TextGdnWeightsV1* weights, void* stream) {
    return launch(rank_local != 0, *lanes, lane_count, max_rows, *weights,
                  static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_batch([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                            int32_t rank_local, const SglangOpsSm100GdnReplayLaneV1* device_lanes,
                            int32_t lane_count, int32_t max_rows,
                            const SglangOpsSm100TextGdnWeightsV1* weights, void* stream) {
    return launch(rank_local != 0, device_lanes, lane_count, max_rows, *weights,
                  static_cast<cudaStream_t>(stream));
}

int32_t submit_commit_cursor([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                             SglangOpsSm100GdnReplayCursorV1* cursors, int32_t layers,
                             int32_t accepted, void* stream) {
    return commit(cursors, layers, accepted, static_cast<cudaStream_t>(stream));
}

int32_t submit_commit_batch([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                            const SglangOpsSm100GdnReplayLaneV1* device_lanes,
                            const int32_t* device_accepted, int32_t lane_count, void* stream) {
    return commit(device_lanes, device_accepted, lane_count, static_cast<cudaStream_t>(stream));
}

int32_t submit_materialize([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                           int32_t rank_local, const SglangOpsSm100GdnReplayStateV1* state,
                           const SglangOpsSm100TextGdnStateV1* destination, void* stream,
                           int32_t boundary) {
    return materialize(rank_local != 0, *state, *destination, static_cast<cudaStream_t>(stream),
                       boundary);
}

}
}

namespace sglang::ops_sm100 {

constinit const SglangOpsSm100ReplayV1 replay_table{
    .struct_size = sizeof(SglangOpsSm100ReplayV1),
    .launch_lane = sglang::gdn_replay_ssm::submit_launch_lane,
    .launch_inline_batch = sglang::gdn_replay_ssm::submit_launch_inline_batch,
    .launch_batch = sglang::gdn_replay_ssm::submit_launch_batch,
    .commit_cursor = sglang::gdn_replay_ssm::submit_commit_cursor,
    .commit_batch = sglang::gdn_replay_ssm::submit_commit_batch,
    .materialize = sglang::gdn_replay_ssm::submit_materialize,
};

}
