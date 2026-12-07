#pragma once
#include "sglang/text_ops.h"
#include <initializer_list>
namespace sglang {
inline constexpr int serial_prefill_max_rows = 2048, grouped_prefill_max_rows = 4096;
struct PrefillScaledShape {
    int32_t rows, out_width, in_width;
};
struct PrefillFp8Projection {
    const uint8_t* weight;
    const CuBf16* scales;
    CuBf16* output;
    int32_t width;
};
OptErr try_text_fp8_gemm_sm100(const std::uint8_t* w, const CuBf16* ws, TextFp8ActivationView in,
                               int r, int out_w, int in_w, CuBf16* o, CuSt s);
OptErr try_text_fp8_gemm_sm100(const std::uint8_t* w, const CuBf16* ws, TextFp8ActivationView in,
                               int r, int out_w, int in_w, CuBf16* o, CuSt s, bool large,
                               bool grp = false);
OptErr try_prefill_scaled_sm100(TextFp8ActivationView in, const std::uint8_t* w, const CuBf16* ws,
                                PrefillScaledShape sh, CuBf16* o, CuBf16* gs, CuBf16* us, CuSt s);
OptErr try_prefill_fp8_packed_sm100(TextFp8ActivationView in, int r, int in_w,
                                    std::initializer_list<PrefillFp8Projection> p, CuSt s,
                                    bool grp = false);
OptErr try_prefill_fp8_packed_sm100(TextFp8ActivationView in, int r, int in_w,
                                    const PrefillFp8Projection* p, std::size_t cnt, CuSt s,
                                    bool grp);
}
