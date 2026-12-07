#pragma once
#include "sglang/ops/text_types.h"
#include <cuda_runtime.h>
namespace sglang {
struct Bf16HeadRow {
    const CuBf16* input;
    CuBf16* output;
};
inline constexpr int bf16_head_wide_rows = 80;
OptErr project_bf16_head_wide(const CuBf16* w, int ow, int iw, const Bf16HeadRow* r, int n,
                              CuBf16* packed, CuSt s);
OptErr project_bf16_head(const CuBf16* w, int ow, int iw, const Bf16HeadRow* r, int n,
                         CuBf16* packed, CuBf16* logits, CuSt s);
}
