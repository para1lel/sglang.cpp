#pragma once
#include "sglang/text_attention.h"
#include "sglang/text_ops.h"
namespace sglang::gdn_replay_ssm {
inline constexpr int window = 5, capacity = window + (2 * text_gdn_max_verify_rows) - 1,
                     max_device_lanes = 32, max_packed_lanes = 16;
struct Cursor {
    int32_t first, committed, pending;
};
struct State {
    TextGdnState checkpoint;
    float *keys, *updates, *decay;
    SglangOpsSm100Bf16* raw;
    Cursor* cursor;
};
struct Lane {
    State state{};
    TextGdnReplayRows inputs{};
    const SglangOpsSm100Bf16* z = nullptr;
    SglangOpsSm100Bf16 *observable = nullptr, *output = nullptr;
    int32_t rows = 0;
    bool commit_all = false;
    TextFp8Activation fp8[text_gdn_max_verify_rows]{};
};
struct Lanes {
    Lane lanes[max_packed_lanes];
};
CuErr launch(bool loc, Lane l, TextGdnWeights w, CuSt s, const State* dev = nullptr);
CuErr launch(bool loc, const Lanes& l, int cnt, int mr, TextGdnWeights w, CuSt s);
CuErr launch(bool loc, const Lane* lanes, int cnt, int mr, TextGdnWeights w, CuSt s);
CuErr commit(Cursor* cursors, int layers, int acc, CuSt s);
CuErr commit(const Lane* lanes, const int* acc, int cnt, CuSt s);
CuErr materialize(bool loc, State st, TextGdnState dst, CuSt s, int bnd = -1);
}
