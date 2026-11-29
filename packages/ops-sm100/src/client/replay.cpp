#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/text/gdn/replay_ssm.h"

#include <exception>

namespace sglang::gdn_replay_ssm {

cudaError_t launch(bool rank_local, Lane lane, TextGdnWeights weights, cudaStream_t stream,
                   const State* device_state) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->replay->launch_lane(ops_sm100::context(), static_cast<int32_t>(rank_local), &lane,
                                 &weights, stream, device_state));
}

cudaError_t launch(bool rank_local, const Lanes& lanes, int lane_count, int max_rows,
                   TextGdnWeights weights, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->replay->launch_inline_batch(ops_sm100::context(), static_cast<int32_t>(rank_local),
                                         &lanes, lane_count, max_rows, &weights, stream));
}

cudaError_t launch(bool rank_local, const Lane* device_lanes, int lane_count, int max_rows,
                   TextGdnWeights weights, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->replay->launch_batch(ops_sm100::context(), static_cast<int32_t>(rank_local),
                                  device_lanes, lane_count, max_rows, &weights, stream));
}

cudaError_t commit(Cursor* cursors, int layers, int accepted, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->replay->commit_cursor(ops_sm100::context(), cursors, layers, accepted, stream));
}

cudaError_t commit(const Lane* device_lanes, const int* device_accepted, int lane_count,
                   cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->replay->commit_batch(ops_sm100::context(), device_lanes,
                                                              device_accepted, lane_count, stream));
}

cudaError_t materialize(bool rank_local, State state, TextGdnState destination, cudaStream_t stream,
                        int boundary) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->replay->materialize(ops_sm100::context(), static_cast<int32_t>(rank_local), &state,
                                 &destination, stream, boundary));
}

}

namespace sglang::ops_sm100 {

bool valid_replay(const SglangOpsSm100ReplayV1* table) {
    return table != nullptr && table->struct_size >= sizeof(*table) &&
           table->launch_lane != nullptr && table->launch_inline_batch != nullptr &&
           table->launch_batch != nullptr && table->commit_cursor != nullptr &&
           table->commit_batch != nullptr && table->materialize != nullptr;
}

}
