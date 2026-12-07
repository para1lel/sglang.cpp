#pragma once
#include "sglang/ops/sm100/replay_records.h"
#include "sglang/text_attention.h"
namespace sglang::gdn_replay_ssm {
inline constexpr int window = 16;
inline constexpr int capacity = window + (2 * text_gdn_max_verify_rows) - 1;
inline constexpr int max_device_lanes = 32;
inline constexpr int max_packed_lanes = SGLANG_OPS_QWEN_GDN_REPLAY_MAX_PACKED_LANES;
using Cursor = SglangOpsSm100GdnReplayCursorV1;
using State = SglangOpsSm100GdnReplayStateV1;
using Lane = SglangOpsSm100GdnReplayLaneV1;
using Lanes = SglangOpsSm100GdnReplayLanesV1;
cudaError_t launch(bool loc, Lane lane, TextGdnWeights weights, cudaStream_t stream,
                   const State* device_state = nullptr);
cudaError_t launch(bool loc, const Lanes& lanes, int cnt, int mr, TextGdnWeights weights,
                   cudaStream_t stream);
cudaError_t launch(bool loc, const Lane* device_lanes, int cnt, int mr, TextGdnWeights weights,
                   cudaStream_t stream);
cudaError_t commit(Cursor* cursors, int layers, int accepted, cudaStream_t stream);
cudaError_t commit(const Lane* device_lanes, const int* acc, int cnt, cudaStream_t stream);
cudaError_t materialize(bool loc, State state, TextGdnState dst, cudaStream_t stream, int bnd = -1);
}
