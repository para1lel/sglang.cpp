#pragma once
#include "sglang/text_ops.h"
namespace sglang {
inline constexpr int text_target_fp8_max_rows = 24, text_target_fp8_single_tile_rows = 8,
                     text_target_fp8_m10_rows = 10, text_target_fp8_m40_rows = 40,
                     text_target_fp8_m80_rows = 80, text_target_fp8_m160_rows = 160;
struct TargetFp8GateActivations {
    const TextFp8Activation *input, *quantized;
};
bool target_fp8_wide_rows(int n);
OptErr try_target_fp8_tc(const TextFp8DecodeTarget* t, int nt, int iw, const TextFp8Projection* r,
                         int n, CuBf16* sc, CuSt s);
OptErr try_target_fp8_gate_up(const TextFp8DecodeTarget (&t)[2], int iw, TargetFp8GateActivations a,
                              int count, CuSt s);
}
