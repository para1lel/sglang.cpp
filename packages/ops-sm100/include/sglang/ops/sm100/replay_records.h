#pragma once

#include "sglang/ops/sm100/gdn_records.h"

inline constexpr int32_t SGLANG_OPS_SM100_GDN_REPLAY_MAX_PACKED_LANES = 16;

struct SglangOpsSm100GdnReplayCursorV1 {
    int32_t first;
    int32_t committed;
    int32_t pending;
};

struct SglangOpsSm100GdnReplayStateV1 {
    SglangOpsSm100TextGdnStateV1 checkpoint;
    float* keys;
    float* updates;
    float* decay;
    SglangOpsSm100Bf16* raw;
    SglangOpsSm100GdnReplayCursorV1* cursor;
};

struct SglangOpsSm100GdnReplayLaneV1 {
    SglangOpsSm100GdnReplayStateV1 state{};
    SglangOpsSm100TextGdnReplayRowsV1 inputs{};
    const SglangOpsSm100Bf16* z = nullptr;
    SglangOpsSm100Bf16* observable = nullptr;
    SglangOpsSm100Bf16* output = nullptr;
    int32_t rows = 0;
    bool commit_all = false;
};

struct SglangOpsSm100GdnReplayLanesV1 {
    SglangOpsSm100GdnReplayLaneV1 lanes[SGLANG_OPS_SM100_GDN_REPLAY_MAX_PACKED_LANES];
};
